"""
processor.py — AI processing engine with content validation.

Features:
  - Compressed English prompt with few-shot examples
  - Chunk complexity scoring (skip AI for simple chunks)
  - Post-AI normalization pipeline
  - Cross-chunk context for continuity
  - Context caching via OpenRouter headers
  - Token/cost tracking per chunk and total
  - Enhanced heading-aware fallback
  - Structural validation (markdown syntax, tables, footnotes)
  - Word-count + sentence spot-check validation
  - Auto-retry with explicit loss warning on failure
"""

import asyncio
import aiohttp
import os
import re
import random
import logging
from dataclasses import dataclass, field
from dotenv import load_dotenv
from extractor import Chunk, FontStats

load_dotenv()

logger = logging.getLogger(__name__)

# Defaults — can be overridden at runtime via process_chunks() parameters
DEFAULT_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_CONCURRENCY = 5
MAX_RETRIES = 3
TEMPERATURE = 0.1
WORD_LOSS_THRESHOLD = 0.80
SENTENCE_SAMPLE_COUNT = 5

# Cost per million tokens (USD) — approximate, varies by model
COST_INPUT_PER_M = 0.10
COST_OUTPUT_PER_M = 0.40
COST_CACHE_READ_PER_M = 0.025


def _build_system_prompt(font_stats: FontStats | None = None, language: str = "en") -> str:
    """Build system prompt adapted to the document's language."""

    font_context = ""
    if font_stats:
        hsizes = ', '.join(f'{s}pt' for s in font_stats.heading_sizes) if font_stats.heading_sizes else 'unknown'
        font_context = f"""
Document font analysis:
- Body font: {font_stats.body_size}pt (normal paragraphs)
- Heading sizes (large→small): {hsizes}
- Anything larger than body = heading. Determine level by relative size.
"""

    return f"""\
You are a book text formatter. Convert annotated raw text extracted from PDF into clean Markdown for a professional e-book.
The document language is: {language}
{font_context}
## RULES

1. **Preserve all text verbatim** — do not summarize, paraphrase, or reorder. The ONLY text modification allowed is fixing word boundaries (rule 15).
2. Map semantic tags to headings: `[H1:...]` → `#`, `[H2:...]` → `##`, `[H3:...]` → `###`, `[BODY:...]` → plain paragraph.
3. If no semantic tags, use font size (body={font_stats.body_size if font_stats else 11}pt; larger=heading).
4. Preserve inline Markdown (**bold**, *italic*) as-is.
5. Remove all `[H1:...]`, `[H2:...]`, `[H3:...]`, `[BODY:...]` tags from output.
6. Remove `--- Page N ---` lines.
7. Keep `[IMAGE:filename.ext]` lines unchanged.
8. Keep table content from `[TABLE]...[/TABLE]` blocks; remove the `[TABLE]`/`[/TABLE]` tags.
9. Keep footnote refs `[^N]` and definitions `[^N]: text` unchanged.
10. Remove `--- Footnotes ---` lines.
11. Clean header/footer remnants.
12. Single blank line between paragraphs.
13. Merge short broken lines that belong to the same sentence into one paragraph.
14. Preserve all Unicode characters and diacritics exactly as they appear.
15. **Fix PDF word-boundary errors** — PDF extraction often produces broken words. You MUST fix these:
    - **False spaces** (space inserted inside a word): e.g. "imp ortant" → "important", "beau tiful" → "beautiful"
    - **Merged words** (missing space between words): e.g. "theworld" → "the world", "7meters" → "7 meters"
    - Use your knowledge of the document language ({language}) to determine correct word boundaries.
    - Do NOT change any actual words — only fix spacing.

## ADVANCED FORMATTING

16. Scene/section breaks (`***`, `* * *`, `---`) → `---` (horizontal rule).
17. Epigraphs (short italic quote after chapter heading with author attribution) → blockquote.
18. Centered text (poetry, dedications) → keep each line separate with two trailing spaces.
19. Letters/notes (date, salutation, signature) → blockquote.
20. Numbered/bulleted lists → proper Markdown lists.
21. Dialogue lines starting with dash → keep as separate paragraphs.

## NEGATIVE RULES — NEVER DO THESE

- NEVER summarize or shorten any paragraph.
- NEVER add commentary, explanations, or notes (e.g. "Here is the formatted text:").
- NEVER wrap output in code fences (```).
- NEVER translate or change language of any text.
- NEVER reorder paragraphs or sections.
- NEVER drop footnotes, tables, or image references.
- NEVER change actual words — only fix spacing between/within words (rule 15).

## FEW-SHOT EXAMPLE

INPUT:
[H1: Chapter One]
[BODY: This book explores the **greatest challenges** of our mo dern world. The author has exa mined the process of *social change* in detail.]
[BODY: The secondparagraph continues here.[^1]]
--- Footnotes ---
[^1]: For more information on this topic, see page 42.

OUTPUT:
# Chapter One

This book explores the **greatest challenges** of our modern world. The author has examined the process of *social change* in detail.

The second paragraph continues here.[^1]

[^1]: For more information on this topic, see page 42.

## OUTPUT FORMAT

Produce only clean Markdown. No explanations, no code fences.\
"""


# ═══════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ProcessingResult:
    chunk_index: int
    markdown: str
    success: bool
    error: str | None = None
    word_ratio: float = 1.0
    validated: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    complexity: str = "medium"
    structural_warnings: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def _extract_raw_words(text: str) -> list[str]:
    cleaned = re.sub(r'\[(?:H[123]|BODY):[^\]]*\]', '', text)
    cleaned = re.sub(r'\[\d+\.?\d*pt[^\]]*\]', '', cleaned)
    cleaned = re.sub(r'---\s*(?:Sayfa|Dipnotlar)\s*\d*\s*---', '', cleaned)
    cleaned = re.sub(r'\[IMAGE:[^\]]+\]', '', cleaned)
    cleaned = re.sub(r'\[/?TABLE\]', '', cleaned)
    cleaned = re.sub(r'\[\^\d+\](?::[^\n]+)?', '', cleaned)
    cleaned = re.sub(r'[#*_`>\-|]', '', cleaned)
    return [w.lower() for w in cleaned.split() if len(w) >= 2]


def _extract_sentences(text: str) -> list[str]:
    cleaned = re.sub(r'\[(?:H[123]|BODY):[^\]]*\]', '', text)
    cleaned = re.sub(r'\[\d+\.?\d*pt[^\]]*\]', '', cleaned)
    cleaned = re.sub(r'---\s*(?:Sayfa|Dipnotlar)\s*\d*\s*---', '', cleaned)
    cleaned = re.sub(r'\[IMAGE:[^\]]+\]', '', cleaned)
    cleaned = re.sub(r'\[/?TABLE\]', '', cleaned)
    raw_sentences = re.split(r'[.!?]', cleaned)
    sentences = []
    for s in raw_sentences:
        words = s.strip().split()
        if len(words) >= 8:
            core = ' '.join(words[2:-1]) if len(words) > 5 else ' '.join(words)
            core = re.sub(r'[#*_`>\-|]', '', core).strip()
            if len(core) > 15:
                sentences.append(core.lower())
    return sentences


def _validate_output(input_text: str, output_text: str) -> tuple[bool, float, list[str]]:
    input_words = _extract_raw_words(input_text)
    output_words = _extract_raw_words(output_text)
    if not input_words:
        return True, 1.0, []

    # Word ratio — allow more flexibility since AI fixes word boundaries
    # (splitting merged words increases count, merging false-split decreases)
    word_ratio = len(output_words) / len(input_words)

    input_sentences = _extract_sentences(input_text)
    # For sentence check, compare character sequences (space-insensitive)
    # This prevents false negatives from word-boundary corrections
    output_nospace = re.sub(r'\s+', '', ' '.join(output_words))
    missing = []
    sample = random.sample(input_sentences, min(SENTENCE_SAMPLE_COUNT, len(input_sentences))) if input_sentences else []
    for sentence in sample:
        sentence_nospace = re.sub(r'\s+', '', sentence)
        if sentence_nospace in output_nospace:
            continue
        # Fallback: word overlap check
        sentence_words = sentence.split()
        output_word_set = set(output_words)
        found_count = sum(1 for w in sentence_words if w in output_word_set)
        if found_count < len(sentence_words) * 0.6:
            missing.append(sentence[:80])

    # More lenient thresholds: word boundaries may shift count by ±15%
    is_valid = word_ratio >= 0.70 and word_ratio <= 1.40 and len(missing) == 0
    return is_valid, word_ratio, missing


# ═══════════════════════════════════════════════════════════════════════════
# Fallback cleanup
# ═══════════════════════════════════════════════════════════════════════════

def _fallback_clean(text: str) -> str:
    """Heading-aware fallback when AI fails. Converts tags to Markdown headings."""
    lines = text.split('\n')
    out = []
    for line in lines:
        stripped = line.strip()
        # Skip page/footnote separators
        if re.match(r'---\s*(?:Sayfa|Page|Dipnotlar|Footnotes)\s*\d*\s*---', stripped):
            continue
        # Remove [TABLE]/[/TABLE] tags
        stripped = re.sub(r'\[/?TABLE\]', '', stripped)
        # Convert heading tags to Markdown headings
        h1 = re.match(r'\[H1:\s*(.*?)\]', stripped)
        if h1:
            out.append(f'# {h1.group(1).strip()}')
            continue
        h2 = re.match(r'\[H2:\s*(.*?)\]', stripped)
        if h2:
            out.append(f'## {h2.group(1).strip()}')
            continue
        h3 = re.match(r'\[H3:\s*(.*?)\]', stripped)
        if h3:
            out.append(f'### {h3.group(1).strip()}')
            continue
        # Remove BODY tags, keep content
        stripped = re.sub(r'\[BODY:\s*(.*?)\]', r'\1', stripped)
        # Remove raw font size tags
        stripped = re.sub(r'\[\d+\.?\d*pt[^\]]*\]\s*', '', stripped)
        if stripped:
            out.append(stripped)
        elif out and out[-1] != '':
            out.append('')

    result = '\n'.join(out)
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()


# ═══════════════════════════════════════════════════════════════════════════
# B1: Chunk complexity scoring
# ═══════════════════════════════════════════════════════════════════════════

def _chunk_complexity(chunk: Chunk) -> str:
    """Score chunk as 'simple', 'medium', or 'complex'.
    Simple chunks skip AI and use enhanced fallback directly."""
    text = chunk.text
    has_table = '[TABLE]' in text
    has_footnote = bool(re.search(r'\[\^\d+\]', text))
    has_image = '[IMAGE:' in text
    has_headings = bool(re.search(r'\[H[123]:', text))
    body_tags = len(re.findall(r'\[BODY:', text))

    # Complex: tables + footnotes or tables + multiple heading levels
    heading_levels = len(set(re.findall(r'\[(H[123]):', text)))
    if has_table and has_footnote:
        return "complex"
    if has_table and heading_levels >= 2:
        return "complex"

    # Simple: only BODY tags, no special elements
    if not has_table and not has_footnote and not has_image and body_tags > 0:
        # Check if it's mostly plain text (all lines are BODY)
        non_body = re.sub(r'\[BODY:[^\]]*\]', '', text)
        non_body = re.sub(r'---\s*(?:Sayfa|Page)\s*\d*\s*---', '', non_body)
        non_body = re.sub(r'\s+', '', non_body)
        if len(non_body) < 50 and not has_headings:
            return "simple"

    return "medium"


# ═══════════════════════════════════════════════════════════════════════════
# B2: Post-AI normalization
# ═══════════════════════════════════════════════════════════════════════════

def _normalize_markdown(text: str) -> str:
    """Fix common AI output artifacts."""
    lines = text.split('\n')
    out = []
    prev_heading_level = 0

    for line in lines:
        # Fix heading hierarchy — no jumps (e.g. # → ### without ##)
        heading_match = re.match(r'^(#{1,6})\s+(.+)', line)
        if heading_match:
            hashes = heading_match.group(1)
            title = heading_match.group(2)
            level = len(hashes)
            # If jumping levels (e.g. H1→H3), cap at prev+1
            if prev_heading_level > 0 and level > prev_heading_level + 1:
                level = prev_heading_level + 1
                hashes = '#' * level
                line = f'{hashes} {title}'
            prev_heading_level = level
        elif line.strip():
            # Reset heading tracking on non-heading non-blank lines
            pass

        out.append(line)

    text = '\n'.join(out)

    # Fix orphan bold/italic markers — remove unmatched ** or *
    # Count ** pairs: if odd number, remove the last one
    bold_count = len(re.findall(r'\*\*', text))
    if bold_count % 2 != 0:
        # Remove the very last **
        text = re.sub(r'\*\*(?!.*\*\*)', '', text, count=1)

    italic_singles = re.findall(r'(?<!\*)\*(?!\*)', text)
    if len(italic_singles) % 2 != 0:
        text = re.sub(r'(?<!\*)\*(?!\*)(?!.*(?<!\*)\*(?!\*))', '', text, count=1)

    # Ensure consistent blank lines around headings
    text = re.sub(r'([^\n])\n(#{1,6}\s)', r'\1\n\n\2', text)
    text = re.sub(r'(#{1,6}\s[^\n]+)\n([^\n#])', r'\1\n\n\2', text)

    # Ensure table rows have consistent pipe counts
    table_lines = []
    in_table = False
    result_lines = text.split('\n')
    final = []
    for line in result_lines:
        if '|' in line and re.match(r'^\s*\|', line):
            if not in_table:
                in_table = True
                table_lines = []
            table_lines.append(line)
        else:
            if in_table:
                # Normalize table pipe counts
                if table_lines:
                    max_pipes = max(l.count('|') for l in table_lines)
                    for tl in table_lines:
                        deficit = max_pipes - tl.count('|')
                        if deficit > 0:
                            tl = tl.rstrip()
                            if not tl.endswith('|'):
                                tl += ' |' * deficit
                            else:
                                tl = tl[:-1] + ' |' * deficit + '|'
                        final.append(tl)
                in_table = False
                table_lines = []
            final.append(line)

    if table_lines:
        max_pipes = max(l.count('|') for l in table_lines)
        for tl in table_lines:
            deficit = max_pipes - tl.count('|')
            if deficit > 0:
                tl = tl.rstrip()
                if not tl.endswith('|'):
                    tl += ' |' * deficit
                else:
                    tl = tl[:-1] + ' |' * deficit + '|'
            final.append(tl)

    text = '\n'.join(final)

    # Collapse 3+ blank lines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# ═══════════════════════════════════════════════════════════════════════════
# D2: Structural validation
# ═══════════════════════════════════════════════════════════════════════════

def _validate_structure(markdown: str) -> list[str]:
    """Check structural correctness of Markdown. Returns list of warnings."""
    warnings = []

    # Check for residual semantic tags that should have been removed
    residual = re.findall(r'\[(?:H[123]|BODY):[^\]]*\]', markdown)
    if residual:
        warnings.append(f"Residual semantic tags found: {len(residual)}")

    # Check footnote ref/definition matching
    refs = set(re.findall(r'\[\^(\d+)\](?!:)', markdown))
    defs = set(re.findall(r'\[\^(\d+)\]:', markdown))
    orphan_refs = refs - defs
    orphan_defs = defs - refs
    if orphan_refs:
        warnings.append(f"Footnote refs without definitions: {sorted(orphan_refs)}")
    if orphan_defs:
        warnings.append(f"Footnote definitions without refs: {sorted(orphan_defs)}")

    # Check heading level jumps (e.g. # → ### without ##)
    heading_levels = []
    for match in re.finditer(r'^(#{1,6})\s', markdown, re.MULTILINE):
        heading_levels.append(len(match.group(1)))
    for i in range(1, len(heading_levels)):
        if heading_levels[i] > heading_levels[i-1] + 1:
            warnings.append(f"Heading level jump: H{heading_levels[i-1]} → H{heading_levels[i]}")
            break

    # Check unclosed bold/italic
    bold_count = len(re.findall(r'\*\*', markdown))
    if bold_count % 2 != 0:
        warnings.append("Unclosed bold markers (**)")

    italic_singles = re.findall(r'(?<!\*)\*(?!\*)', markdown)
    if len(italic_singles) % 2 != 0:
        warnings.append("Unclosed italic markers (*)")

    # Check for residual [TABLE] tags
    if '[TABLE]' in markdown or '[/TABLE]' in markdown:
        warnings.append("Residual [TABLE] tags found")

    return warnings


# ═══════════════════════════════════════════════════════════════════════════
# API call with validation + retry + token tracking
# ═══════════════════════════════════════════════════════════════════════════

def _calculate_cost(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> float:
    """Calculate cost in USD from token counts."""
    # Cached tokens are billed at cache read rate, rest at normal input rate
    normal_input = prompt_tokens - cached_tokens
    cost = (
        (normal_input / 1_000_000) * COST_INPUT_PER_M +
        (cached_tokens / 1_000_000) * COST_CACHE_READ_PER_M +
        (completion_tokens / 1_000_000) * COST_OUTPUT_PER_M
    )
    return round(cost, 6)


async def _call_openrouter(
    session: aiohttp.ClientSession,
    chunk: Chunk,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    prev_context: str = "",
    api_key: str = "",
    model: str = "",
) -> ProcessingResult:

    # B1: Check complexity — simple chunks skip AI
    complexity = _chunk_complexity(chunk)
    if complexity == "simple":
        fallback_md = _fallback_clean(chunk.text)
        fallback_md = _normalize_markdown(fallback_md)
        struct_warnings = _validate_structure(fallback_md)
        return ProcessingResult(
            chunk_index=chunk.index,
            markdown=fallback_md,
            success=True,
            complexity="simple",
            structural_warnings=struct_warnings,
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/matrak/pdf-to-epub",
        "X-Title": "PDF-to-EPUB Converter",
    }

    base_payload = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": max(8000, len(chunk.text) * 2),
    }

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0

    async def _single_call(messages: list[dict], use_cache: bool = True) -> tuple[str | None, str | None]:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cached_tokens
        payload = {**base_payload, "messages": messages}
        call_headers = {**headers}

        # C1: Context caching — cache the system prompt for Gemini
        if use_cache:
            payload["provider"] = {"allow_fallbacks": False}
            # OpenRouter passes cache control to Gemini via message-level cache_control
            if messages and messages[0]["role"] == "system":
                messages[0]["cache_control"] = {"type": "ephemeral"}

        try:
            async with session.post(
                OPENROUTER_URL, headers=call_headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=180)
            ) as resp:
                body = await resp.json()
                if resp.status == 200:
                    content = body["choices"][0]["message"]["content"]
                    for fence in ["```markdown\n", "```\n", "```"]:
                        if content.startswith(fence):
                            content = content[len(fence):]
                    if content.endswith("```"):
                        content = content[:-3]

                    # C2: Parse token usage
                    usage = body.get("usage", {})
                    total_prompt_tokens += usage.get("prompt_tokens", 0)
                    total_completion_tokens += usage.get("completion_tokens", 0)
                    total_cached_tokens += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

                    return content.strip(), None
                elif resp.status == 429:
                    return None, "rate_limited"
                else:
                    err = body.get("error", {}).get("message", f"HTTP {resp.status}")
                    return None, err
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError) as e:
            return None, str(e)

    # B3: Cross-chunk context — prefix previous chunk's last heading + paragraph
    context_prefix = ""
    if prev_context:
        context_prefix = f"[CONTEXT FROM PREVIOUS SECTION]\n{prev_context}\n[END CONTEXT]\n\n"

    user_msg = f"{context_prefix}Convert the following annotated PDF text to clean Markdown (pages {chunk.page_start}-{chunk.page_end}):\n\n{chunk.text}"

    async with semaphore:
        for attempt in range(MAX_RETRIES):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]

            content, error = await _single_call(messages)

            if error == "rate_limited":
                await asyncio.sleep((2 ** attempt) * 2)
                continue
            if error:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                cost = _calculate_cost(total_prompt_tokens, total_completion_tokens, total_cached_tokens)
                return ProcessingResult(
                    chunk_index=chunk.index,
                    markdown=_fallback_clean(chunk.text),
                    success=False,
                    error=f"API error: {error}",
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                    complexity=complexity,
                )

            # B2: Post-AI normalization
            content = _normalize_markdown(content)

            # Validate
            is_valid, word_ratio, missing = _validate_output(chunk.text, content)

            # D2: Structural validation
            struct_warnings = _validate_structure(content)

            if is_valid:
                cost = _calculate_cost(total_prompt_tokens, total_completion_tokens, total_cached_tokens)
                if struct_warnings:
                    logger.warning("Chunk %d structure: %s", chunk.index, "; ".join(struct_warnings))
                return ProcessingResult(
                    chunk_index=chunk.index, markdown=content,
                    success=True, word_ratio=word_ratio, validated=True,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                    complexity=complexity,
                    structural_warnings=struct_warnings,
                )

            # Content loss — retry with warning
            if attempt < MAX_RETRIES - 1:
                missing_info = ""
                if missing:
                    missing_info = "\nMissing sentences:\n" + "\n".join(f"- {m}" for m in missing[:3])
                retry_msg = (
                    f"WARNING: Content loss detected in your previous output "
                    f"(word ratio: {word_ratio:.0%}).{missing_info}\n\n"
                    f"You MUST output ALL text verbatim. "
                    f"Reformat the following text AGAIN:\n\n{chunk.text}"
                )
                messages2 = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": retry_msg},
                ]
                content2, error2 = await _single_call(messages2)
                if content2:
                    content2 = _normalize_markdown(content2)
                    is_valid2, word_ratio2, _ = _validate_output(chunk.text, content2)
                    if word_ratio2 > word_ratio:
                        content, word_ratio, is_valid = content2, word_ratio2, is_valid2
                        struct_warnings = _validate_structure(content)

                if is_valid:
                    cost = _calculate_cost(total_prompt_tokens, total_completion_tokens, total_cached_tokens)
                    return ProcessingResult(
                        chunk_index=chunk.index, markdown=content,
                        success=True, word_ratio=word_ratio, validated=True,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        cached_tokens=total_cached_tokens,
                        cost_usd=cost,
                        complexity=complexity,
                        structural_warnings=struct_warnings,
                    )

            cost = _calculate_cost(total_prompt_tokens, total_completion_tokens, total_cached_tokens)
            if word_ratio >= 0.70:
                return ProcessingResult(
                    chunk_index=chunk.index, markdown=content,
                    success=True, error=f"Validation warning: word ratio {word_ratio:.0%}",
                    word_ratio=word_ratio, validated=False,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                    complexity=complexity,
                    structural_warnings=struct_warnings,
                )
            else:
                return ProcessingResult(
                    chunk_index=chunk.index, markdown=_fallback_clean(chunk.text),
                    success=False, error=f"Content loss ({word_ratio:.0%}), raw fallback used",
                    word_ratio=word_ratio, validated=False,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                    complexity=complexity,
                )

    cost = _calculate_cost(total_prompt_tokens, total_completion_tokens, total_cached_tokens)
    return ProcessingResult(
        chunk_index=chunk.index, markdown=_fallback_clean(chunk.text),
        success=False, error="Max retries exceeded",
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        cached_tokens=total_cached_tokens,
        cost_usd=cost,
        complexity=complexity,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def _extract_chunk_tail(markdown: str) -> str:
    """Extract last heading + last paragraph from processed markdown for cross-chunk context."""
    lines = markdown.strip().split('\n')
    last_heading = ""
    last_para_lines = []

    for line in lines:
        if re.match(r'^#{1,6}\s', line):
            last_heading = line
        elif line.strip():
            if not last_para_lines or lines[lines.index(line) - 1].strip():
                last_para_lines.append(line.strip())
            else:
                last_para_lines = [line.strip()]

    parts = []
    if last_heading:
        parts.append(last_heading)
    if last_para_lines:
        parts.append(' '.join(last_para_lines[-3:]))  # Last 3 lines of last paragraph
    return '\n'.join(parts)


async def process_chunks(
    chunks: list[Chunk],
    font_stats: FontStats | None = None,
    on_progress: callable = None,
    api_key: str = "",
    model: str = "",
    language: str = "en",
) -> list[ProcessingResult]:
    """Process all chunks with complexity-based routing, cross-chunk context, and cost tracking."""
    api_key = api_key or DEFAULT_API_KEY
    model = model or DEFAULT_MODEL

    if not api_key or api_key.startswith("sk-or-YOUR"):
        results = []
        for chunk in chunks:
            results.append(ProcessingResult(
                chunk_index=chunk.index, markdown=_fallback_clean(chunk.text),
                success=False, error="No API key — fallback cleanup used",
            ))
            if on_progress:
                on_progress(len(results), len(chunks), chunk.index, False)
        return results

    system_prompt = _build_system_prompt(font_stats, language)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    # B3: Cross-chunk context — extract from raw input text (no waiting needed)
    # Pre-compute context from each chunk's raw text so all chunks launch concurrently
    chunks_sorted = sorted(chunks, key=lambda c: c.index)
    prev_contexts: dict[int, str] = {}
    for i, chunk in enumerate(chunks_sorted):
        if i > 0:
            prev_chunk = chunks_sorted[i - 1]
            # Extract last heading + last lines from raw text as lightweight context
            prev_lines = prev_chunk.text.strip().split('\n')
            last_heading = ""
            last_body = ""
            for ln in prev_lines:
                hm = re.match(r'\[H[123]:\s*(.*?)\]', ln.strip())
                if hm:
                    last_heading = hm.group(0)
                bm = re.match(r'\[BODY:\s*(.*?)\]', ln.strip())
                if bm:
                    last_body = bm.group(1)
            ctx_parts = [p for p in [last_heading, last_body] if p]
            if ctx_parts:
                prev_contexts[chunk.index] = '\n'.join(ctx_parts)

    results: list[ProcessingResult] = []

    async with aiohttp.ClientSession() as session:
        tasks = [
            asyncio.create_task(
                _call_openrouter(session, chunk, semaphore, system_prompt,
                                 prev_contexts.get(chunk.index, ""),
                                 api_key=api_key, model=model)
            )
            for chunk in chunks_sorted
        ]
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            if on_progress:
                on_progress(len(results), len(chunks), result.chunk_index, result.success)

    results.sort(key=lambda r: r.chunk_index)

    # Log total cost
    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)
    simple_count = sum(1 for r in results if r.complexity == "simple")
    logger.info(
        "AI processing complete: %d chunks (%d simple/skipped), "
        "tokens: %d prompt + %d completion (%d cached), "
        "cost: $%.4f",
        len(results), simple_count,
        total_prompt, total_completion, total_cached,
        total_cost,
    )

    return results


def process_chunks_sync(
    chunks: list[Chunk],
    font_stats: FontStats | None = None,
    on_progress: callable = None,
    api_key: str = "",
    model: str = "",
    language: str = "en",
) -> list[ProcessingResult]:
    """Synchronous wrapper."""
    return asyncio.run(process_chunks(chunks, font_stats, on_progress, api_key, model, language))
