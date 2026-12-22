"""
extractor.py — World-class PDF text extraction engine.

Features:
  - Smart font statistics: auto-detect body font, relative heading levels
  - PDF bookmark/TOC extraction
  - Table detection via PyMuPDF find_tables()
  - Hyphenated word rejoining across lines and pages
  - Footnote detection: superscript refs + page-bottom text
  - Multi-column detection via X-coordinate clustering
  - Better cover extraction (original image or adaptive render)
  - Header/footer/page-number removal
  - Inline bold/italic preservation
  - Image extraction with correct vertical positioning
"""

import re
import unicodedata
import fitz  # PyMuPDF
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from statistics import median


# ═══════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FontStats:
    histogram: dict[float, int] = field(default_factory=dict)  # size -> total chars
    body_size: float = 11.0
    heading_sizes: list[float] = field(default_factory=list)  # sorted desc, largest first

    def heading_level(self, size: float) -> int | None:
        """Return heading level (1-3) for a given font size, or None if body text."""
        if size <= self.body_size * 1.05:
            return None
        for i, hs in enumerate(self.heading_sizes[:3]):
            if abs(size - hs) < 0.5:
                return i + 1
        # Fallback: proportional
        ratio = size / self.body_size
        if ratio >= 1.6:
            return 1
        if ratio >= 1.25:
            return 2
        if ratio >= 1.1:
            return 3
        return None


@dataclass
class Footnote:
    ref_num: str        # "1", "2", etc.
    text: str           # footnote body text
    page_num: int


# ═══════════════════════════════════════════════════════════════════════════
# Unicode sanitization — fix garbled characters from PDF extraction
# ═══════════════════════════════════════════════════════════════════════════

# Common ligature replacements
_LIGATURE_MAP = {
    '\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl',
    '\ufb03': 'ffi', '\ufb04': 'ffl', '\ufb05': 'ft', '\ufb06': 'st',
    '\u0152': 'OE', '\u0153': 'oe',
}

# Characters to strip (zero-width, BOM, soft-hyphen, control chars etc.)
_STRIP_CHARS = {
    '\ufeff',   # BOM
    '\u200b',   # zero-width space
    '\u200c',   # zero-width non-joiner
    '\u200d',   # zero-width joiner
    '\u200e',   # LTR mark
    '\u200f',   # RTL mark
    '\u2060',   # word joiner
    '\ufffe',   # non-character
    '\uffff',   # non-character
    '\x00',     # null
}

# Turkish character preservation set — if garbled, try to reconstruct
_TURKISH_CHARS = set('çÇğĞıİöÖşŞüÜâÂîÎûÛ')


def _sanitize_text(text: str) -> str:
    """
    Clean up text extracted from PDF:
      - Replace ligatures with normal characters
      - Remove zero-width / invisible chars
      - Remove surrogate pairs (broken Unicode)
      - Normalize to NFC (composed form) — crucial for Turkish chars
      - Replace common misencoding patterns
      - Strip C0/C1 control characters (except newline, tab)
    """
    if not text:
        return text

    # 1. Replace ligatures
    for lig, replacement in _LIGATURE_MAP.items():
        if lig in text:
            text = text.replace(lig, replacement)

    # 2. Strip invisible/zero-width characters
    text = ''.join(c for c in text if c not in _STRIP_CHARS)

    # 3. Remove surrogate halves (invalid in Python but can appear via C extensions)
    text = re.sub(r'[\ud800-\udfff]', '', text)

    # 4. Strip C0/C1 control characters except \n \t \r
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)

    # 5. Normalize to NFC (composed form)
    #    This ensures ğ is ğ (single codepoint) not g+combining-breve
    text = unicodedata.normalize('NFC', text)

    # 6. Collapse multiple spaces (but preserve newlines)
    text = re.sub(r'[^\S\n]+', ' ', text)

    return text


# Only attach distinctive suffix fragments. Short standalone words (de, mi,
# ile, şey, ...) and ambiguous single letters must retain their boundaries.
_SUFFIX_GAP = re.compile(
    r"\b([^\W\d_]{3,}[ıiuü])[ \t]+(yor(?:um|sun|uz|sunuz|lar|du|muş|ken)?)\b"
    r"|\b([^\W\d_]{3,})[ \t]+(larla|lerle|lardan|lerden|larımız|lerimiz)\b"
)


def repair_boundaries(text: str) -> str:
    def join(m):
        stem, ending = m.group(1, 2) if m[1] else m.group(3, 4)
        if m[1] and (len(stem) < 5 or stem.lower() in {"kendini", "birini", "onları", "bizleri", "sizleri"}):
            return m[0]
        if m[3]:
            vowels = re.findall("[aeıioöuü]", stem.lower())
            if not vowels or (vowels[-1] in "aıou") != ending.startswith("la"):
                return m[0]
        return stem + ending

    return _SUFFIX_GAP.sub(join, text)


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int


@dataclass
class ExtractionResult:
    chunks: list[Chunk]
    images: dict[str, bytes]         # filename -> image bytes
    total_pages: int
    title_guess: str
    author_guess: str
    cover_image: bytes | None
    font_stats: FontStats
    pdf_toc: list[tuple[int, str, int]]  # [(level, title, page_num), ...]
    footnotes: list[Footnote]
    skipped_pages: list[int] = field(default_factory=list)  # pages with no text (scanned?)


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: Smart Font Analysis
# ═══════════════════════════════════════════════════════════════════════════

def _build_font_stats(doc: fitz.Document) -> FontStats:
    """Analyze font usage across entire document to detect body font and heading sizes."""
    size_chars: Counter = Counter()  # size (rounded to 0.5) -> total characters

    for page in doc:
        data = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        for block in data.get("blocks", []):
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    if not text:
                        continue
                    # Round to nearest 0.5pt for grouping
                    rounded = round(span["size"] * 2) / 2
                    size_chars[rounded] += len(text)

    if not size_chars:
        return FontStats()

    # Body font = the size with most total characters
    body_size = max(size_chars, key=size_chars.get)

    # Heading sizes = sizes significantly larger than body, sorted desc
    # Must have at least some occurrences (not noise)
    min_heading_chars = max(10, sum(size_chars.values()) * 0.0005)  # at least 0.05% or 10 chars
    heading_sizes = sorted(
        [s for s, c in size_chars.items() if s > body_size * 1.1 and c >= min_heading_chars],
        reverse=True,
    )

    # Deduplicate close sizes (within 0.5pt)
    deduped = []
    for s in heading_sizes:
        if not deduped or abs(s - deduped[-1]) > 0.5:
            deduped.append(s)

    return FontStats(
        histogram=dict(size_chars),
        body_size=body_size,
        heading_sizes=deduped[:5],  # max 5 heading levels tracked
    )


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: PDF Bookmark/TOC Extraction
# ═══════════════════════════════════════════════════════════════════════════

def _extract_pdf_toc(doc: fitz.Document) -> list[tuple[int, str, int]]:
    """Extract PDF bookmarks/outline as (level, title, page_number) tuples."""
    try:
        toc = doc.get_toc(simple=True)  # [(level, title, page), ...]
        return [(lvl, title.strip(), page) for lvl, title, page in toc if title.strip()]
    except Exception:
        return []


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3: Table Detection
# ═══════════════════════════════════════════════════════════════════════════

def _extract_tables_from_page(page: fitz.Page) -> list[dict]:
    """
    Detect tables on a page using PyMuPDF find_tables().
    Returns list of {"y": float, "markdown": str} for each table found.
    """
    tables = []
    try:
        tab_finder = page.find_tables()
        for tab in tab_finder.tables:
            # Get table bounding box for vertical positioning
            bbox = tab.bbox  # (x0, y0, x1, y1)
            y_pos = bbox[1]

            # Extract table data
            data = tab.extract()
            if not data or len(data) < 2:
                continue

            # Convert to Markdown pipe table
            md_lines = []
            # Header row
            header = data[0]
            header_cells = [_sanitize_text(str(c).strip()) if c else "" for c in header]
            md_lines.append("| " + " | ".join(header_cells) + " |")
            md_lines.append("| " + " | ".join(["---"] * len(header_cells)) + " |")

            # Data rows
            for row in data[1:]:
                cells = [_sanitize_text(str(c).strip()) if c else "" for c in row]
                # Pad if needed
                while len(cells) < len(header_cells):
                    cells.append("")
                md_lines.append("| " + " | ".join(cells[:len(header_cells)]) + " |")

            tables.append({
                "y": y_pos,
                "markdown": "\n".join(md_lines),
                "bbox": bbox,
            })
    except Exception:
        pass
    return tables


# ═══════════════════════════════════════════════════════════════════════════
# Phase 4: Hyphenated Word Rejoining
# ═══════════════════════════════════════════════════════════════════════════

_HYPHEN_RE = re.compile(r'^(.*\w)([‐‑–-])$')  # line ending with hyphen after a word char


def _rejoin_hyphenated(lines: list[str]) -> list[str]:
    """
    Rejoin words broken by hyphens at line ends.
    E.g.: ["odaklan-", "ma gücü"] -> ["odaklanma gücü"]
    """
    if not lines:
        return lines

    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _HYPHEN_RE.match(line.rstrip())
        if m and i + 1 < len(lines):
            next_line = lines[i + 1].lstrip()
            if next_line and next_line[0].islower():
                # Rejoin: remove hyphen + merge with next line's first word
                rejoined = m.group(1) + next_line
                result.append(rejoined)
                i += 2
                continue
        result.append(line)
        i += 1
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Phase 5: Footnote Detection
# ═══════════════════════════════════════════════════════════════════════════

def _detect_footnotes_on_page(
    elements: list[dict],
    page_height: float,
    body_size: float,
    page_num: int,
) -> tuple[list[dict], list[Footnote]]:
    """
    Detect footnote references (superscript numbers) and footnote text (small font at page bottom).
    Returns (cleaned_elements, footnotes_found).
    """
    footnotes: list[Footnote] = []
    footnote_zone_y = page_height * 0.80  # bottom 20% of page

    # Collect potential footnote texts from bottom zone
    # Supports multi-line footnotes: consecutive small-font lines are merged
    bottom_texts: dict[str, str] = {}  # ref_num -> text
    remaining_elements = []
    last_footnote_ref: str | None = None  # track current footnote for multi-line merge

    # First pass: sort footer-zone small-font elements by Y for proper ordering
    footer_candidates = []
    for el in elements:
        if el["type"] != "text":
            remaining_elements.append(el)
            continue

        is_in_footer_zone = el["y"] > footnote_zone_y
        all_small = all(s["size"] < body_size * 0.85 for s in el["spans"])

        if is_in_footer_zone and all_small:
            footer_candidates.append(el)
        else:
            remaining_elements.append(el)

    # Process footer candidates in Y order for multi-line footnote merging
    footer_candidates.sort(key=lambda e: e["y"])
    for el in footer_candidates:
        raw = "".join(s["text"] for s in el["spans"]).strip()
        if not raw:
            continue
        # Check if starts with a number (new footnote)
        fn_match = re.match(r'^(\d{1,3})\s*[.):]?\s*(.+)', raw)
        if fn_match:
            ref_num = fn_match.group(1)
            fn_text = fn_match.group(2).strip()
            bottom_texts[ref_num] = fn_text
            last_footnote_ref = ref_num
        elif last_footnote_ref and last_footnote_ref in bottom_texts:
            # Continuation of previous footnote
            bottom_texts[last_footnote_ref] += " " + raw
        # else: stray small text in footer zone, skip

        remaining_elements.append(el)

    # Mark superscript refs in remaining elements
    for el in remaining_elements:
        if el["type"] != "text":
            continue
        new_spans = []
        for span in el["spans"]:
            is_superscript = bool(span["flags"] & 1)  # bit 0 = superscript
            is_tiny = span["size"] < body_size * 0.75
            text = span["text"].strip()
            if (is_superscript or is_tiny) and text.isdigit() and text in bottom_texts:
                # This is a footnote reference — mark it
                span = {**span, "text": span["text"], "_footnote_ref": text}
            new_spans.append(span)
        el["spans"] = new_spans

    # Build Footnote objects
    for ref_num, fn_text in bottom_texts.items():
        footnotes.append(Footnote(ref_num=ref_num, text=fn_text, page_num=page_num))

    return remaining_elements, footnotes


# ═══════════════════════════════════════════════════════════════════════════
# Phase 6: Multi-Column Detection
# ═══════════════════════════════════════════════════════════════════════════

def _detect_columns(elements: list[dict], page_width: float) -> list[dict]:
    """
    Detect multi-column layout by analyzing X-coordinate distribution.
    Re-sort elements by (column_index, y) if multiple columns detected.
    """
    text_els = [e for e in elements if e["type"] == "text"]
    if len(text_els) < 6:
        return elements  # too few elements to analyze

    # Collect X-start positions of text blocks
    x_positions = []
    for el in text_els:
        if el["spans"]:
            x_positions.append(el.get("x", 0))

    if not x_positions:
        return elements

    # Simple 2-column detection: check if X positions cluster into 2 groups
    mid_x = page_width / 2
    left_margin = page_width * 0.1
    right_start = page_width * 0.45

    left_count = sum(1 for x in x_positions if x < right_start)
    right_count = sum(1 for x in x_positions if x >= right_start)

    # Need substantial content in both columns (at least 20% each)
    total = len(x_positions)
    if left_count >= total * 0.2 and right_count >= total * 0.2:
        # Multi-column detected — re-sort: left column first (by y), then right column (by y)
        left_els = []
        right_els = []
        for el in elements:
            if el["type"] == "text" and el.get("x", 0) >= right_start:
                right_els.append(el)
            else:
                left_els.append(el)

        left_els.sort(key=lambda e: e["y"])
        right_els.sort(key=lambda e: e["y"])
        return left_els + right_els

    return elements


# ═══════════════════════════════════════════════════════════════════════════
# Header / Footer / Page-number detection
# ═══════════════════════════════════════════════════════════════════════════

def _detect_headers_footers(doc: fitz.Document, sample_pages: int = 30) -> tuple[set[str], set[str]]:
    """Detect repeating first/last lines. Normalizes digits to '#' for pattern matching."""
    total = len(doc)
    sample_count = min(sample_pages, total)
    if total <= sample_pages:
        indices = list(range(total))
    else:
        step = total / sample_count
        indices = [int(i * step) for i in range(sample_count)]

    first_lines: Counter = Counter()
    last_lines: Counter = Counter()

    for idx in indices:
        page = doc[idx]
        data = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        texts = []
        for block in data.get("blocks", []):
            if block["type"] == 0:
                for line in block["lines"]:
                    line_text = "".join(s["text"] for s in line["spans"]).strip()
                    if line_text:
                        texts.append((line_text, line["bbox"]))
        if texts:
            ft, first_box = texts[0]
            lt, last_box = texts[-1]
            if first_box[3] < page.rect.height * .1 and len(ft) < 120:
                first_lines[re.sub(r'\d+', '#', ft)] += 1
            if last_box[1] > page.rect.height * .9 and len(lt) < 120:
                last_lines[re.sub(r'\d+', '#', lt)] += 1

    threshold = max(2, sample_count * 0.3)
    headers = {t for t, c in first_lines.items() if c >= threshold}
    footers = {t for t, c in last_lines.items() if c >= threshold}
    return headers, footers


def _is_header_footer(text: str, headers: set[str], footers: set[str]) -> bool:
    normalized = re.sub(r'\d+', '#', text.strip())
    return normalized in headers or normalized in footers


def _is_page_number(text: str) -> bool:
    stripped = text.strip()
    if stripped.isdigit():
        return True
    if re.match(r'^[\s\-\u2013\u2014|.]*\d{1,4}[\s\-\u2013\u2014|.]*$', stripped):
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# Inline formatting helpers
# ═══════════════════════════════════════════════════════════════════════════

def _format_span_text(span: dict) -> str:
    """Wrap span text with inline bold/italic markers. Handle footnote refs."""
    text = _sanitize_text(span["text"])
    if not text.strip():
        return text

    # Footnote reference → Markdown footnote syntax
    fn_ref = span.get("_footnote_ref")
    if fn_ref:
        return f"[^{fn_ref}]"

    flags = span["flags"]
    is_bold = bool(flags & 16)
    is_italic = bool(flags & 2)
    stripped = text.strip()
    leading = text[:len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()):]
    if is_bold and is_italic:
        stripped = f"***{stripped}***"
    elif is_bold:
        stripped = f"**{stripped}**"
    elif is_italic:
        stripped = f"*{stripped}*"
    return f"{leading}{stripped}{trailing}"


def _dominant_size(spans: list[dict]) -> float:
    """Weighted average font size across spans (by character count)."""
    total_chars = 0
    weighted = 0.0
    for s in spans:
        n = len(s["text"])
        total_chars += n
        weighted += s["size"] * n
    return round(weighted / total_chars, 1) if total_chars else 11.0


def _rebuild_text_from_chars(chars: list[dict], font_size: float) -> str:
    """Rebuild span text from character bounding boxes with adaptive space detection.

    Instead of relying on PyMuPDF's space insertion (which can add false spaces
    in justified/kerned text), this function:
    1. Strips all PyMuPDF-inserted spaces
    2. Measures actual pixel gaps between consecutive non-space characters
    3. Uses gap distribution clustering (biggest-jump method) to find the
       natural boundary between letter-gaps and word-gaps
    4. Inserts spaces only where gaps exceed that adaptive threshold

    Handles both false-space PDFs ("bo şanmış" → "Boşanmış") and
    normal PDFs ("derece iyi" stays "derece iyi") because the threshold
    adapts to each span's actual character spacing.
    """
    if not chars:
        return ""

    # Collect non-whitespace characters with their bounding boxes
    real = [(ch["c"], ch["bbox"]) for ch in chars if ch["c"].strip()]
    if not real:
        return ""
    if len(real) == 1:
        return real[0][0]

    # Measure gap (pts) between consecutive characters: left(i) - right(i-1)
    gaps = []
    for i in range(1, len(real)):
        gaps.append(real[i][1][0] - real[i - 1][1][2])

    # --- Adaptive threshold via biggest-jump clustering ---
    # Sort positive gaps and find the largest jump between consecutive values.
    # That jump separates the "letter-gap cluster" from the "word-gap cluster".
    positive = sorted(g for g in gaps if g > 0.01)

    # Default threshold: 20% of font size (~2.2pt for 11pt)
    # Safe fallback when gaps are uniform or too few to analyze
    default_threshold = font_size * 0.20

    if len(positive) >= 3:
        max_jump = 0.0
        split_idx = 0
        for i in range(1, len(positive)):
            jump = positive[i] - positive[i - 1]
            if jump > max_jump:
                max_jump = jump
                split_idx = i

        # Only trust the jump if it's significant (> 5% of font size)
        if max_jump > font_size * 0.05 and split_idx > 0:
            # Threshold = midpoint between the two clusters
            threshold = (positive[split_idx - 1] + positive[split_idx]) / 2
        else:
            # No clear bimodal distribution → all gaps are similar
            # Use default (treats everything as letter-gaps, no spaces inserted
            # unless gap > 20% of font size)
            threshold = default_threshold
    else:
        threshold = default_threshold

    # Safety bounds: never below 10% or above 50% of font size
    threshold = max(threshold, font_size * 0.10)
    threshold = min(threshold, font_size * 0.50)

    # Build result string
    parts = [real[0][0]]
    for i, gap in enumerate(gaps):
        if gap >= threshold:
            parts.append(" ")
        parts.append(real[i + 1][0])

    return "".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# Page-level extraction (with X-coordinate for column detection)
# ═══════════════════════════════════════════════════════════════════════════

def _extract_page_elements(page: fitz.Page, doc: fitz.Document, page_num: int) -> list[dict]:
    """
    Extract ordered list of text + image elements from a page.
    Includes X-coordinate for column detection.
    Uses dict mode WITHOUT TEXT_PRESERVE_WHITESPACE so PyMuPDF applies
    its font-metric-based word boundary detection (more reliable than raw
    character positions for justified/kerned text).
    """
    elements = []

    data = page.get_text("dict", flags=0)
    for block in data.get("blocks", []):
        if block["type"] == 0:
            for line in block["lines"]:
                spans = []
                for span in line["spans"]:
                    text = _sanitize_text(span["text"])
                    if not text or text.isspace():
                        continue
                    spans.append({
                        "text": text,
                        "size": span["size"],
                        "font": span["font"],
                        "flags": span["flags"],
                    })
                if spans:
                    elements.append({
                        "type": "text",
                        "y": line["bbox"][1],
                        "x": line["bbox"][0],
                        "spans": spans,
                        "block_no": block["number"],
                        "margin": (line["bbox"][3] < page.rect.height * .1 or
                                   line["bbox"][1] > page.rect.height * .9),
                    })

    # Images
    img_list = page.get_images(full=True)
    for img_idx, img_info in enumerate(img_list):
        xref = img_info[0]
        try:
            base_image = doc.extract_image(xref)
            if not base_image or not base_image["image"]:
                continue
            ext = base_image.get("ext", "png")
            img_bytes = base_image["image"]
            filename = f"img_p{page_num:04d}_{img_idx:02d}.{ext}"

            img_rects = page.get_image_rects(img_info)
            img_y = img_rects[0].y0 if img_rects else 9999

            elements.append({
                "type": "image",
                "y": img_y,
                "x": 0,
                "filename": filename,
                "img_bytes": img_bytes,
            })
        except Exception:
            continue

    elements.sort(key=lambda e: e["y"])
    return elements


# ═══════════════════════════════════════════════════════════════════════════
# Annotated text generation
# ═══════════════════════════════════════════════════════════════════════════

def _annotate_page_elements(
    elements: list[dict],
    headers: set[str],
    footers: set[str],
    font_stats: FontStats,
    tables_md: list[dict],
) -> tuple[str, dict[str, bytes]]:
    """
    Convert page elements into annotated text + collected images.
    Uses font_stats for semantic heading tags.
    Inserts table markdown at correct positions.
    Handles footnote ref markers.
    """
    output_lines: list[str] = []
    images: dict[str, bytes] = {}

    # Build sorted table insertion points
    table_queue = sorted(tables_md, key=lambda t: t["y"])
    table_idx = 0

    i = 0
    while i < len(elements):
        el = elements[i]

        # Insert any tables that come before this element (by Y)
        while table_idx < len(table_queue) and table_queue[table_idx]["y"] <= el["y"]:
            output_lines.append(f"\n[TABLE]\n{table_queue[table_idx]['markdown']}\n[/TABLE]\n")
            table_idx += 1

        if el["type"] == "image":
            images[el["filename"]] = el["img_bytes"]
            output_lines.append(f"\n[IMAGE:{el['filename']}]\n")
            i += 1
            continue

        # Text — collect consecutive lines from same block
        block_no = el["block_no"]
        block_lines: list[list[dict]] = [el["spans"]]
        j = i + 1
        while j < len(elements) and elements[j]["type"] == "text" and elements[j]["block_no"] == block_no:
            block_lines.append(elements[j]["spans"])
            j += 1

        combined_raw = " ".join(
            "".join(s["text"] for s in ls) for ls in block_lines
        ).strip()

        if el.get("margin") and (_is_header_footer(combined_raw, headers, footers) or _is_page_number(combined_raw)):
            i = j
            continue

        all_spans_flat = [s for ls in block_lines for s in ls]
        dom_size = _dominant_size(all_spans_flat)

        # Determine semantic tag using font stats
        heading_level = font_stats.heading_level(dom_size)
        if heading_level:
            tag = f"[H{heading_level}:{dom_size}pt]"
        else:
            # Check if bold body — might be H3
            all_bold = all(s["flags"] & 16 for s in all_spans_flat)
            if all_bold and dom_size >= font_stats.body_size * 1.0:
                tag = f"[H3:{dom_size}pt:bold]"
            else:
                tag = f"[BODY:{dom_size}pt]"

        # Build formatted text per line
        para_parts: list[str] = []
        for line_spans in block_lines:
            line_text = "".join(_format_span_text(s) for s in line_spans).rstrip()
            para_parts.append(line_text)

        # Rejoin hyphenated words across lines
        para_parts = _rejoin_hyphenated(para_parts)

        # Merge lines into paragraphs
        merged_parts: list[str] = []
        current = para_parts[0] if para_parts else ""
        for k in range(1, len(para_parts)):
            current_clean = current.rstrip().rstrip("*").rstrip()
            next_clean = para_parts[k].lstrip().lstrip("*").lstrip()
            if (current_clean and current_clean[-1] in '.!?:"\u00bb)\u201d' and
                    next_clean and (next_clean[0].isupper() or next_clean[0] in '"\u00ab(\u2014\u2013-\u2022\u00b7\u201c')):
                merged_parts.append(current)
                current = para_parts[k]
            else:
                current = current.rstrip() + " " + para_parts[k].lstrip()
        merged_parts.append(current)

        for part in merged_parts:
            if part.strip():
                output_lines.append(f"{tag} {part.strip()}")

        i = j

    # Append any remaining tables
    while table_idx < len(table_queue):
        output_lines.append(f"\n[TABLE]\n{table_queue[table_idx]['markdown']}\n[/TABLE]\n")
        table_idx += 1

    return "\n".join(output_lines), images


# ═══════════════════════════════════════════════════════════════════════════
# Phase 9: Better Cover Extraction
# ═══════════════════════════════════════════════════════════════════════════

def _extract_cover(doc: fitz.Document) -> bytes | None:
    """Extract cover: prefer embedded large image on page 1, fallback to page render."""
    try:
        page = doc[0]

        # Try to find a large embedded image on the first page
        img_list = page.get_images(full=True)
        best_img = None
        best_area = 0
        for img_info in img_list:
            xref = img_info[0]
            try:
                rects = page.get_image_rects(img_info)
                if rects:
                    rect = rects[0]
                    area = rect.width * rect.height
                    page_area = page.rect.width * page.rect.height
                    if area > page_area * 0.4 and area > best_area:  # covers >40% of page
                        best_area = area
                        base = doc.extract_image(xref)
                        if base and len(base["image"]) > 5000:
                            best_img = base["image"]
            except Exception:
                continue

        if best_img:
            return best_img

        # Fallback: render page — adaptive DPI for minimum 600px width
        page_width_pt = page.rect.width
        target_px = 600
        dpi = max(150, int(target_px / page_width_pt * 72))
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
# Title guessing
# ═══════════════════════════════════════════════════════════════════════════

def _guess_title(doc: fitz.Document, filename_stem: str) -> str:
    try:
        # Try PDF metadata first
        meta = doc.metadata
        if meta and meta.get("title") and len(meta["title"].strip()) > 3:
            return meta["title"].strip()

        # Fallback: largest text on first page
        page = doc[0]
        data = page.get_text("dict")
        candidates: list[tuple[float, str]] = []
        for block in data.get("blocks", []):
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    if 3 < len(text) < 200:
                        candidates.append((span["size"], text))
        if candidates:
            best = max(candidates, key=lambda x: x[0])
            if best[0] > 14:
                return best[1]
    except Exception:
        pass
    return filename_stem.replace("_", " ")


# ═══════════════════════════════════════════════════════════════════════════
# Main extraction
# ═══════════════════════════════════════════════════════════════════════════

def _join_blocks(match):
    pair = match[1] + " " + match[2]
    fixed = repair_boundaries(pair)
    return fixed if fixed != pair else match[0]


def extract_pdf(pdf_path: str | Path, pages_per_chunk: int = 5) -> ExtractionResult:
    """
    Main entry point — full-featured PDF extraction.

    Pipeline per page:
      1. Extract elements (text + images) with positions
      2. Detect multi-column layout → re-sort
      3. Detect tables → extract as Markdown
      4. Detect footnotes → separate from body
      5. Annotate with semantic font tags + inline formatting
      6. Rejoin hyphenated words
    """
    import jobs
    job = jobs.current.get()
    doc = fitz.open(str(pdf_path))
    if job and job.start:
        if not 1 <= job.start <= len(doc):
            doc.close()
            raise ValueError("Başlangıç sayfası PDF dışında.")
        doc.select(list(range(job.start - 1, min(len(doc), job.start + 4))))
    total_pages = len(doc)

    # Global analysis
    font_stats = _build_font_stats(doc)
    headers, footers = _detect_headers_footers(doc)
    pdf_toc = _extract_pdf_toc(doc)
    cover = _extract_cover(doc)
    title_guess = _guess_title(doc, Path(pdf_path).stem)

    # Extract author from PDF metadata
    author_guess = "Bilinmeyen Yazar"
    try:
        meta = doc.metadata
        if meta and meta.get("author") and len(meta["author"].strip()) > 1:
            author_guess = meta["author"].strip()
    except Exception:
        pass

    all_page_texts: list[str] = []
    page_numbers: list[int] = []
    all_images: dict[str, bytes] = {}
    all_footnotes: list[Footnote] = []
    skipped_pages: list[int] = []  # pages with no extractable text

    # Cross-page hyphenation buffer
    prev_page_last_line: str | None = None

    for page_num in range(total_pages):
        if job:
            jobs.check()
            job.read_total = total_pages
            job.reading = page_num
            job.progress((page_num, total_pages), desc=f"PDF okunuyor · {page_num + 1}/{total_pages}")
        page = doc[page_num]
        page_height = page.rect.height
        page_width = page.rect.width

        # Step 1: Extract elements
        elements = _extract_page_elements(page, doc, page_num)

        # Step 2: Multi-column detection
        elements = _detect_columns(elements, page_width)

        # Step 3: Tables
        tables_md = _extract_tables_from_page(page)

        # Step 4: Footnotes
        elements, page_footnotes = _detect_footnotes_on_page(
            elements, page_height, font_stats.body_size, page_num
        )
        all_footnotes.extend(page_footnotes)

        # Step 5: Annotate
        annotated, page_images = _annotate_page_elements(
            elements, headers, footers, font_stats, tables_md
        )
        all_images.update(page_images)

        # Preserve vector-only illustrations even without embedded image bytes.
        if not annotated.strip() and (page.get_drawings() or page.get_image_info()):
            name = f"page_{page_num + 1:04d}.png"
            all_images[name] = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).tobytes("png")
            annotated = f"[IMAGE:{name}]"

        annotated = re.sub(r"(\w+)\n\[BODY:[^\]]+\][ \t]+(\w+)", _join_blocks, annotated)

        # Step 6: Cross-page hyphenation
        if prev_page_last_line and annotated and all_page_texts:
            lines = annotated.split("\n")
            if lines:
                first_line = lines[0]
                # Strip tag prefix to check actual text
                first_text = re.sub(r'^\[.*?\]\s*', '', first_line).lstrip()
                if (prev_page_last_line.rstrip().endswith('-') and
                        first_text and first_text[0].islower()):
                    # Modify previous page's last line: remove trailing hyphen
                    prev_lines = all_page_texts[-1].split("\n")
                    if prev_lines:
                        last_line = prev_lines[-1]
                        # Remove the trailing hyphen (various hyphen chars)
                        last_line_fixed = re.sub(r'[‐‑–-]$', '', last_line.rstrip())
                        # Extract first word from current page's first line
                        first_word_match = re.match(r'^(\[.*?\]\s*)?(\S+)(.*)', first_line)
                        if first_word_match:
                            tag_prefix = first_word_match.group(1) or ""
                            first_word = first_word_match.group(2)
                            rest_of_line = first_word_match.group(3)
                            # Append first word to previous page's last line
                            prev_lines[-1] = last_line_fixed + first_word
                            all_page_texts[-1] = "\n".join(prev_lines)
                            # Remove first word from current page's first line
                            new_first = (tag_prefix + rest_of_line.lstrip()).strip()
                            if new_first and not re.match(r'^\[.*?\]\s*$', new_first):
                                lines[0] = new_first
                            else:
                                lines = lines[1:]  # line is now empty, remove it
                            annotated = "\n".join(lines)

        # A page break can also split a suffix without a hyphen.
        if prev_page_last_line and annotated:
            first = re.match(r"^\[BODY:[^\]]+\]\s+(\w+)(.*)", annotated)
            tail = re.search(r"(\w+)$", prev_page_last_line)
            if first and tail and prev_page_last_line.startswith("[BODY:"):
                pair = tail[1] + " " + first[1]
                if repair_boundaries(pair) != pair:
                    all_page_texts[-1] += first[1]
                    annotated = (annotated[:first.start(1)] + first[2].lstrip()
                                 if first[2].strip() else "") + annotated[first.end():]
                    annotated = annotated.strip()

        if annotated.strip():
            page_numbers.append(page_num + (job.start if job and job.start else 1))
            annotated = repair_boundaries(annotated)
            all_page_texts.append(annotated)
            # Track last line for cross-page hyphenation
            lines = annotated.strip().split("\n")
            prev_page_last_line = lines[-1] if lines else None
        else:
            # Empty page (scanned without OCR, or decorative) — skip
            if page_num > 0:  # don't count cover page
                skipped_pages.append(page_num + 1)
            prev_page_last_line = None

    # Append footnote definitions at end of each chunk (later phase will distribute)
    footnote_defs = {}
    for fn in all_footnotes:
        footnote_defs[fn.ref_num] = fn.text

    # Chunking
    chunks: list[Chunk] = []
    chunk_texts: list[str] = []
    chunk_start = 0
    footnote_id_offset = 0  # Global offset to make footnote IDs unique across chunks

    for i, page_text in enumerate(all_page_texts):
        chunk_texts.append(f"--- Sayfa {page_numbers[i]} ---\n{page_text}")

        if len(chunk_texts) >= pages_per_chunk or i == len(all_page_texts) - 1:
            combined = "\n\n".join(chunk_texts)

            # Append footnote definitions referenced in this chunk
            chunk_fn_refs = set(re.findall(r'\[\^(\d+)\]', combined))
            if chunk_fn_refs:
                fn_section = "\n\n--- Dipnotlar ---\n"
                for ref in sorted(chunk_fn_refs, key=int):
                    if ref in footnote_defs:
                        fn_section += f"[^{ref}]: {footnote_defs[ref]}\n"
                combined += fn_section

            # Re-number footnote IDs to be globally unique across chunks
            if footnote_id_offset > 0 and chunk_fn_refs:
                # Find all footnote refs and defs in this chunk, re-number them
                local_refs = sorted(set(re.findall(r'\[\^(\d+)\]', combined)), key=int, reverse=True)
                for ref in local_refs:
                    new_ref = str(int(ref) + footnote_id_offset)
                    # Replace definitions [^N]: and inline refs [^N]
                    combined = combined.replace(f"[^{ref}]:", f"[^{new_ref}]:")
                    combined = combined.replace(f"[^{ref}]", f"[^{new_ref}]")

            # Update offset for next chunk
            if chunk_fn_refs:
                max_local = max(int(r) for r in chunk_fn_refs)
                footnote_id_offset += max_local

            chunk = Chunk(
                index=len(chunks),
                text=combined,
                page_start=page_numbers[chunk_start],
                page_end=page_numbers[i],
            )
            chunks.append(chunk)
            chunk_texts = []
            chunk_start = i + 1

    doc.close()

    return ExtractionResult(
        chunks=chunks,
        images=all_images,
        total_pages=total_pages,
        title_guess=title_guess,
        author_guess=author_guess,
        cover_image=cover,
        font_stats=font_stats,
        pdf_toc=pdf_toc,
        footnotes=all_footnotes,
        skipped_pages=skipped_pages,
    )
