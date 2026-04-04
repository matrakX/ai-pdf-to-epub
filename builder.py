"""
builder.py — Professional EPUB3 builder.

Features:
  - Chapter splitting from PDF bookmarks/TOC (priority) or Markdown headings (fallback)
  - Footnote support via Markdown footnotes extension → EPUB aside elements
  - Kindle-optimized CSS typography
  - Title page generation
  - Proper XHTML5 with escaped entities
  - Nested Table of Contents
"""

import re
import unicodedata
import uuid
from datetime import datetime, timezone
from html import escape as html_escape
from io import BytesIO
from pathlib import Path
from ebooklib import epub
import markdown


# ═══════════════════════════════════════════════════════════════════════════
# i18n — language-aware chapter fallback names
# ═══════════════════════════════════════════════════════════════════════════

_CHAPTER_NAMES: dict[str, dict[str, str]] = {
    "tr": {"preamble": "Önsöz", "chapter": "Bölüm", "content": "İçerik"},
    "en": {"preamble": "Preamble", "chapter": "Chapter", "content": "Content"},
    "de": {"preamble": "Vorwort", "chapter": "Kapitel", "content": "Inhalt"},
    "fr": {"preamble": "Préface", "chapter": "Chapitre", "content": "Contenu"},
    "es": {"preamble": "Prefacio", "chapter": "Capítulo", "content": "Contenido"},
    "it": {"preamble": "Prefazione", "chapter": "Capitolo", "content": "Contenuto"},
    "pt": {"preamble": "Prefácio", "chapter": "Capítulo", "content": "Conteúdo"},
    "nl": {"preamble": "Voorwoord", "chapter": "Hoofdstuk", "content": "Inhoud"},
    "ru": {"preamble": "Предисловие", "chapter": "Глава", "content": "Содержание"},
    "zh": {"preamble": "前言", "chapter": "第章", "content": "内容"},
    "ja": {"preamble": "序文", "chapter": "章", "content": "目次"},
    "ko": {"preamble": "서문", "chapter": "장", "content": "내용"},
    "ar": {"preamble": "مقدمة", "chapter": "فصل", "content": "محتوى"},
}

def _i18n(language: str, key: str) -> str:
    """Get localized chapter name. Falls back to English."""
    return _CHAPTER_NAMES.get(language, _CHAPTER_NAMES["en"])[key]


def _is_chapter_empty(md_text: str) -> bool:
    """Check if a chapter's markdown content is effectively empty."""
    stripped = re.sub(r'^#{1,3}\s+.*$', '', md_text, flags=re.MULTILINE)  # remove headings
    stripped = re.sub(r'\[IMAGE:[^\]]+\]', '', stripped)  # remove image tags
    stripped = re.sub(r'\s+', ' ', stripped).strip()
    return len(stripped) < 10


# ═══════════════════════════════════════════════════════════════════════════
# Kindle-optimized CSS
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_CSS = """\
@charset "utf-8";

/* ── Base typography ───────────────────────────────────── */
body {
    font-family: Georgia, "Palatino Linotype", "Book Antiqua", Palatino, serif;
    line-height: 1.7;
    margin: 0;
    padding: 0 1em;
    color: #111;
    orphans: 2;
    widows: 2;
    -webkit-hyphens: auto;
    -epub-hyphens: auto;
    hyphens: auto;
}

/* ── Headings ──────────────────────────────────────────── */
h1 {
    font-size: 1.8em;
    font-weight: bold;
    text-align: center;
    margin: 3em 0 1.5em 0;
    padding-bottom: 0.3em;
    border-bottom: 1px solid #ccc;
    page-break-before: always;
    page-break-after: avoid;
    -webkit-hyphens: none;
    hyphens: none;
}
h1:first-child { margin-top: 2em; page-break-before: avoid; }

h2 {
    font-size: 1.4em;
    font-weight: bold;
    margin: 2em 0 0.8em 0;
    page-break-after: avoid;
    -webkit-hyphens: none;
    hyphens: none;
}

h3 {
    font-size: 1.15em;
    font-weight: bold;
    margin: 1.5em 0 0.5em 0;
    page-break-after: avoid;
}

/* ── Paragraphs ────────────────────────────────────────── */
p {
    margin: 0 0 0.6em 0;
    text-align: justify;
    text-indent: 1.5em;
}

h1 + p, h2 + p, h3 + p,
blockquote + p, ul + p, ol + p,
hr + p, .scene-break + p,
.no-indent, p:first-child { text-indent: 0; }

/* ── Drop cap ──────────────────────────────────────────── */
.dropcap {
    float: left;
    font-size: 3.2em;
    line-height: 0.75;
    margin: 0.05em 0.1em 0 0;
    padding: 0;
    font-weight: bold;
    color: #222;
}
/* Kindle-specific drop cap (inline fallback) */
.dropcap-inline {
    font-size: 1.4em;
    font-weight: bold;
}

/* ── Blockquote / Epigraph ─────────────────────────────── */
blockquote {
    margin: 1.2em 2em;
    padding: 0.5em 1em;
    border-left: 3px solid #999;
    font-style: italic;
    color: #333;
}
blockquote p { text-indent: 0; margin-bottom: 0.4em; }

.epigraph {
    margin: 2em 3em 2em 2em;
    padding: 0;
    border-left: none;
    font-style: italic;
    color: #444;
    text-align: right;
    font-size: 0.95em;
}
.epigraph p { text-indent: 0; text-align: right; }
.epigraph .attribution {
    font-style: normal;
    font-size: 0.9em;
    color: #666;
    margin-top: 0.3em;
}

/* ── Lists ─────────────────────────────────────────────── */
ul, ol { margin: 0.8em 0; padding-left: 2em; }
li { margin-bottom: 0.3em; }
li p { text-indent: 0; margin-bottom: 0.2em; }

/* ── Images ─────────────────────────────────────────────── */
.image-container {
    text-align: center;
    margin: 1.5em 0;
    page-break-inside: avoid;
}
.image-container img {
    max-width: 100%;
    height: auto;
}
.image-caption {
    font-size: 0.85em;
    color: #555;
    font-style: italic;
    text-align: center;
    margin-top: 0.3em;
    text-indent: 0;
}

/* ── Inline ────────────────────────────────────────────── */
strong, b { font-weight: bold; }
em, i { font-style: italic; }
small { font-size: 0.85em; }

/* ── Scene break ───────────────────────────────────────── */
hr {
    border: none;
    margin: 2em 0;
    text-align: center;
    page-break-inside: avoid;
    page-break-after: avoid;
}
hr::after {
    content: "\2022  \2022  \2022";
    color: #888;
    font-size: 1.2em;
    letter-spacing: 0.5em;
}
.scene-break {
    text-align: center;
    margin: 2em 0;
    color: #888;
    font-size: 1.2em;
    letter-spacing: 0.3em;
    page-break-inside: avoid;
    page-break-after: avoid;
}

/* ── Tables ─────────────────────────────────────────────── */
table {
    border-collapse: collapse;
    margin: 1em auto;
    max-width: 100%;
    font-size: 0.9em;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #aaa;
    padding: 0.4em 0.6em;
    text-align: left;
}
th { background-color: #f0f0f0; font-weight: bold; }

/* ── Footnotes (Kindle popup support via epub:type) ────── */
aside[epub\\:type~="footnote"] {
    font-size: 0.85em;
    color: #444;
    margin-top: 0.5em;
    padding: 0.5em;
    border-top: 1px solid #eee;
}
.footnote {
    font-size: 0.85em;
    color: #444;
    margin-top: 2em;
    border-top: 1px solid #ddd;
    padding-top: 0.5em;
}
.footnote ol { padding-left: 1.5em; }
.footnote li { margin-bottom: 0.3em; }
sup { font-size: 0.75em; vertical-align: super; line-height: 0; }
a.footnote-ref { text-decoration: none; color: #0066cc; }
a.footnote-backref { text-decoration: none; color: #999; }
a[epub\\:type~="noteref"] {
    font-size: 0.75em;
    vertical-align: super;
    line-height: 0;
    text-decoration: none;
    color: #0066cc;
}

/* ── Centered text ─────────────────────────────────────── */
.centered { text-align: center; text-indent: 0; }

/* ── Title page ────────────────────────────────────────── */
.title-page {
    text-align: center;
    padding: 4em 2em;
    page-break-after: always;
}
.title-page h1 {
    font-size: 2.2em;
    border: none;
    margin-top: 30vh;
    page-break-before: avoid;
}
.title-page .subtitle {
    font-size: 1.1em;
    color: #666;
    margin-top: 0.5em;
}
.title-page .author {
    font-size: 1.2em;
    color: #555;
    font-style: italic;
    margin-top: 1.5em;
}
"""


# ═══════════════════════════════════════════════════════════════════════════
# Chapter splitting — PDF TOC priority, Markdown heading fallback
# ═══════════════════════════════════════════════════════════════════════════

def _split_by_pdf_toc(
    md_text: str,
    pdf_toc: list[tuple[int, str, int]],
    total_pages: int,
    pages_per_chunk: int,
    language: str = "en",
) -> list[tuple[str, str, int]] | None:
    """
    Split markdown text using PDF TOC structure.
    Returns [(title, content, toc_level), ...] or None if TOC is unusable.
    """
    if not pdf_toc or len(pdf_toc) < 2:
        return None

    # We need to map TOC page numbers to approximate positions in the text.
    # Strategy: split text by "--- Sayfa N ---" markers (already stripped by AI,
    # but we might have them in raw fallback). Alternatively, split by H1/H2
    # headings and try to match TOC titles.

    # Try matching TOC titles to headings in the markdown
    chapters = []
    remaining = md_text

    for i, (level, title, page) in enumerate(pdf_toc):
        if level > 2:
            continue  # Only use level 1 and 2 for chapter splitting

        # Search for this title in the markdown (heading lines only)
        escaped_title = re.escape(title)
        # Only match heading lines to avoid false matches in body text
        pattern = rf'^#{{1,3}}\s+{escaped_title}\s*$'
        found = False
        match = re.search(pattern, remaining, re.MULTILINE | re.IGNORECASE)
        if match:
                # Split here
                before = remaining[:match.start()].strip()
                if before and chapters:
                    chapters[-1] = (chapters[-1][0], chapters[-1][1] + "\n\n" + before, chapters[-1][2])
                elif before:
                    chapters.append((_i18n(language, "preamble"), before, 1))

                # Capture content from match point (title included)
                remaining = remaining[match.start():]
                chapters.append((title, remaining, level))
                remaining = ""  # will be overwritten below
                found = True

        if not found and i == 0:
            # First TOC entry not found — TOC might not match content well
            return None

    # Properly redistribute content: each chapter gets text up to the next chapter
    # Currently each chapter has all remaining text from its start; trim to next chapter
    final_chapters = []
    for i, (title, content, level) in enumerate(chapters):
        if i + 1 < len(chapters):
            next_title = chapters[i + 1][0]
            next_escaped = re.escape(next_title)
            # Only match heading lines to avoid cutting at body text mentions
            p = rf'^#{{1,3}}\s+{next_escaped}\s*$'
            m = re.search(p, content, re.MULTILINE | re.IGNORECASE)
            if m and m.start() > 0:
                content = content[:m.start()].strip()
        final_chapters.append((title, content.strip(), level))

    # Append remaining text to last chapter
    if final_chapters and remaining.strip():
        last = final_chapters[-1]
        final_chapters[-1] = (last[0], last[1] + "\n\n" + remaining.strip(), last[2])
    elif remaining.strip():
        final_chapters.append((_i18n(language, "content"), remaining.strip(), 1))

    # Filter out empty chapters
    final_chapters = [(t, c, l) for t, c, l in final_chapters if not _is_chapter_empty(c)]

    if len(final_chapters) < 2:
        return None

    return final_chapters


def _split_by_headings(md_text: str, language: str = "en") -> list[tuple[str, str, int]]:
    """Fallback: split by Markdown headings. Returns [(title, content, level)]."""
    parts = re.split(r'^(#{1,3}\s+.+)$', md_text, flags=re.MULTILINE)
    chapters = []

    if len(parts) <= 1:
        # No headings at all — auto-split by size
        text = md_text.strip()
        if len(text) > 5000:
            idx, ch_num = 0, 1
            while idx < len(text):
                end = min(idx + 4000, len(text))
                if end < len(text):
                    brk = text.rfind("\n\n", idx, end)
                    if brk > idx:
                        end = brk + 2
                chapters.append((f"{_i18n(language, 'chapter')} {ch_num}", text[idx:end].strip(), 1))
                idx, ch_num = end, ch_num + 1
        else:
            chapters.append((_i18n(language, "content"), text, 1))
        return chapters

    preamble = parts[0].strip()
    if preamble:
        chapters.append((_i18n(language, "preamble"), preamble, 1))

    for i in range(1, len(parts), 2):
        heading = parts[i]
        level = len(heading) - len(heading.lstrip("#"))
        title = heading.lstrip("#").strip()
        content = heading
        if i + 1 < len(parts):
            content += "\n" + parts[i + 1]
        chapters.append((title, content.strip(), level))

    return chapters


# ═══════════════════════════════════════════════════════════════════════════
# Markdown → XHTML
# ═══════════════════════════════════════════════════════════════════════════

def _md_to_html(md_text: str, is_first_chapter: bool = False) -> str:
    """Convert Markdown to XHTML including tables, footnotes, and professional formatting."""
    html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "smarty", "footnotes"],
        extension_configs={
            "footnotes": {
                "BACKLINK_TEXT": "&#8617;",
            }
        },
        output_format="xhtml",
    )
    # Convert [IMAGE:filename] → <img> tags
    html = re.sub(
        r'\[IMAGE:([^\]]+)\]',
        r'<div class="image-container"><img src="images/\1" alt="" /></div>',
        html,
    )
    # Fix <p> wrapping around block-level elements
    html = re.sub(r'<p>\s*(<div class="image-container">)', r'\1', html)
    html = re.sub(r'(</div>)\s*</p>', r'\1', html)
    html = re.sub(r'<p>\s*(<table)', r'\1', html)
    html = re.sub(r'(</table>)\s*</p>', r'\1', html)

    # ── Post-processing for professional quality ──

    # Scene breaks: <hr /> → ornamental scene break
    html = html.replace('<hr />', '<div class="scene-break">&#8226; &#8226; &#8226;</div>')
    html = html.replace('<hr/>', '<div class="scene-break">&#8226; &#8226; &#8226;</div>')

    # Kindle popup footnotes: convert footnote refs to epub:type="noteref"
    html = re.sub(
        r'<sup[^>]*id="fnref:(\d+)"[^>]*>\s*<a\s+',
        r'<sup id="fnref:\1"><a epub:type="noteref" ',
        html,
    )
    html = re.sub(
        r'<a\s+class="footnote-ref"',
        r'<a class="footnote-ref" epub:type="noteref"',
        html,
    )

    # Footnote bodies → <aside epub:type="footnote">
    html = re.sub(
        r'<div\s+class="footnote"',
        r'<aside epub:type="footnote" class="footnote"',
        html,
    )
    if '<aside epub:type="footnote"' in html:
        html = re.sub(
            r'(<aside epub:type="footnote" class="footnote".*?)</div>\s*$',
            r'\1</aside>',
            html, flags=re.DOTALL,
        )

    # Drop cap: first body <p> in the chapter (after h1, possibly after blockquote/epigraph)
    # Try: </h1> [optional blockquote/div] <p>FirstLetter...
    _LETTER_RE = r'[a-zA-Z\u00c0-\u024f\u0130\u0131\u015e\u015f\u011e\u011f\u00c7\u00e7\u00d6\u00f6\u00dc\u00fc]'
    html = re.sub(
        rf'(</h1>(?:\s*<blockquote>.*?</blockquote>)?\s*<p[^>]*>)\s*({_LETTER_RE})',
        r'\1<span class="dropcap">\2</span>',
        html,
        count=1,
        flags=re.DOTALL,
    )

    # If no h1-based drop cap, apply to very first <p> in first chapter
    if is_first_chapter and 'class="dropcap"' not in html:
        html = re.sub(
            rf'(<p[^>]*>)\s*({_LETTER_RE})',
            r'\1<span class="dropcap">\2</span>',
            html,
            count=1,
        )

    return html


def _wrap_xhtml(
    title: str, body_html: str, language: str,
    epub_type: str = "", css_file: str = "style/default.css",
) -> bytes:
    """Wrap body HTML in a full EPUB3 XHTML document with epub namespace."""
    safe_title = html_escape(title)
    epub_attr = f' epub:type="{epub_type}"' if epub_type else ""
    doc = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"\n'
        '      xmlns:epub="http://www.idpf.org/2007/ops"\n'
        f'      xml:lang="{language}" lang="{language}">\n'
        '<head>\n'
        f'  <title>{safe_title}</title>\n'
        f'  <link rel="stylesheet" type="text/css" href="{css_file}" />\n'
        '</head>\n'
        f'<body>\n<section{epub_attr}>\n{body_html}\n</section>\n</body>\n'
        '</html>'
    )
    return doc.encode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# Image optimization
# ═══════════════════════════════════════════════════════════════════════════

def _optimize_image(img_bytes: bytes, max_width: int = 1200, quality: int = 80) -> bytes:
    """
    Resize and compress images for EPUB.
    - Max width 1200px (good for retina e-readers)
    - JPEG quality 80 for photos, PNG for graphics
    - Falls back to original if Pillow not available
    """
    try:
        from PIL import Image

        img = Image.open(BytesIO(img_bytes))

        # Skip tiny images or SVGs
        if img.width < 50 or img.height < 50:
            return img_bytes

        # Resize if wider than max
        if img.width > max_width:
            ratio = max_width / img.width
            new_height = int(img.height * ratio)
            img = img.resize((max_width, new_height), Image.LANCZOS)

        # Output format: keep PNG for images with alpha, else JPEG for size
        buf = BytesIO()
        if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
            img.save(buf, format="PNG", optimize=True)
        else:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=quality, optimize=True)

        result = buf.getvalue()
        # Only use optimized if it's actually smaller
        if len(result) < len(img_bytes):
            return result
        return img_bytes
    except ImportError:
        return img_bytes
    except Exception:
        return img_bytes


# ═══════════════════════════════════════════════════════════════════════════
# EPUB builder
# ═══════════════════════════════════════════════════════════════════════════

def build_epub(
    markdown_text: str,
    output_path: str | Path,
    title: str = "Converted Book",
    author: str = "Unknown",
    language: str = "tr",
    cover_image: bytes | None = None,
    images: dict[str, bytes] | None = None,
    pdf_toc: list[tuple[int, str, int]] | None = None,
    total_pages: int = 0,
    pages_per_chunk: int = 5,
) -> Path:
    """Build a professional EPUB3 from Markdown text."""
    output_path = Path(output_path)
    book = epub.EpubBook()

    # Metadata
    uid = str(uuid.uuid4())
    book.set_identifier(uid)
    book.set_title(title)
    book.set_language(language)
    book.add_author(author)
    book.add_metadata("DC", "publisher", "PDF-to-EPUB Converter")
    book.add_metadata(None, "meta", "", {"property": "dcterms:modified",
                      "content": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})

    # CSS
    style = epub.EpubItem(
        uid="style_default",
        file_name="style/default.css",
        media_type="text/css",
        content=DEFAULT_CSS.encode("utf-8"),
    )
    book.add_item(style)

    # Cover — detect actual image format after optimization
    if cover_image:
        cover_image = _optimize_image(cover_image, max_width=1200, quality=85)
        # Detect format from magic bytes
        if cover_image[:3] == b'\xff\xd8\xff':
            cover_filename = "images/cover.jpg"
        else:
            cover_filename = "images/cover.png"
        book.set_cover(cover_filename, cover_image)

    # Embedded images — optimize
    if images:
        for filename, img_bytes in images.items():
            img_bytes = _optimize_image(img_bytes, max_width=1200, quality=80)
            ext = Path(filename).suffix.lower()
            media_type = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".gif": "image/gif", ".webp": "image/webp", ".svg": "image/svg+xml",
            }.get(ext, "image/png")
            book.add_item(epub.EpubItem(
                uid=f"img_{filename.replace('.', '_')}",
                file_name=f"images/{filename}",
                media_type=media_type,
                content=img_bytes,
            ))

    # Title page (epub:type="titlepage")
    title_html = (
        '<div class="title-page">\n'
        f'  <h1>{html_escape(title)}</h1>\n'
        f'  <p class="author">{html_escape(author)}</p>\n'
        '</div>'
    )
    title_page = epub.EpubHtml(title=title, file_name="title.xhtml", lang=language)
    title_page.content = _wrap_xhtml(title, title_html, language, epub_type="titlepage")
    title_page.add_item(style)
    book.add_item(title_page)

    # Chapter splitting — try PDF TOC first, fallback to headings
    chapters_data = None
    if pdf_toc:
        chapters_data = _split_by_pdf_toc(markdown_text, pdf_toc, total_pages, pages_per_chunk, language)

    if not chapters_data:
        chapters_data = _split_by_headings(markdown_text, language)

    # Build chapters — skip empty ones
    epub_chapters = []
    toc_items = []

    for idx, (ch_title, ch_md, ch_level) in enumerate(chapters_data):
        if _is_chapter_empty(ch_md):
            continue  # Skip blank chapters
        ch_html = _md_to_html(ch_md, is_first_chapter=(idx == 0))
        chapter = epub.EpubHtml(
            title=ch_title,
            file_name=f"chapter_{idx:03d}.xhtml",
            lang=language,
        )
        chapter.content = _wrap_xhtml(ch_title, ch_html, language, epub_type="chapter")
        chapter.add_item(style)
        book.add_item(chapter)
        epub_chapters.append(chapter)
        toc_items.append((chapter, ch_level))

    # Build nested TOC
    book.toc = _build_nested_toc(toc_items)

    # Navigation
    book.add_item(epub.EpubNcx())
    nav = epub.EpubNav()
    nav.add_item(style)
    book.add_item(nav)

    # Spine
    book.spine = ["nav", title_page] + epub_chapters

    # Write
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(output_path), book, {})
    return output_path


def _build_nested_toc(items: list[tuple[epub.EpubHtml, int]]) -> list:
    """Build nested TOC from (chapter, level) pairs."""
    if not items:
        return []

    # Simple approach: group by level
    toc = []
    current_section = None

    for chapter, level in items:
        if level <= 1:
            if current_section:
                toc.append(current_section)
            current_section = (epub.Section(chapter.title), [chapter])
        elif current_section:
            current_section[1].append(chapter)
        else:
            toc.append(chapter)

    if current_section:
        toc.append(current_section)

    # Flatten single-item sections
    result = []
    for item in toc:
        if isinstance(item, tuple) and len(item[1]) == 1:
            result.append(item[1][0])
        else:
            result.append(item)

    return result
