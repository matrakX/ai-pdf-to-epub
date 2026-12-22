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
  - Full text and image sequence validation
  - Auto-retry with explicit loss warning on failure
"""

import asyncio
import jobs
from dataclasses import replace
import aiohttp
import os
import re
import logging
from dataclasses import dataclass, field
from dotenv import load_dotenv
from extractor import Chunk, FontStats, repair_boundaries

load_dotenv()

logger = logging.getLogger(__name__)

# Defaults — can be overridden at runtime via process_chunks() parameters
DEFAULT_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL") or "deepseek/deepseek-v4.1-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_CONCURRENCY = 2
MAX_RETRIES = 2
TEMPERATURE = 0.1
WORD_LOSS_THRESHOLD = 0.80

# Cost per million tokens (USD) — approximate, varies by model
COST_INPUT_PER_M = 0.10
COST_OUTPUT_PER_M = 0.40
COST_CACHE_READ_PER_M = 0.025


def _build_system_prompt(language: str = "en") -> str:
    """Build system prompt adapted to the document's language.
    Font context is NOT included here — it goes in the user message for better cache hits."""

    return f"""\
You are a book text formatter. Convert annotated PDF text into clean Markdown. Language: {language}

## RULES
1. Preserve all text verbatim. Only allowed change: fix word boundaries (rule 10).
2. `[H1:...]`→`#`, `[H2:...]`→`##`, `[H3:...]`→`###`, `[BODY:...]`→paragraph.
3. Remove all semantic tags, `--- Page N ---`, `--- Footnotes ---` lines from output.
4. Preserve **bold**, *italic*, `[IMAGE:...]`, `[^N]` refs/defs, table content (remove `[TABLE]` tags).
5. Merge broken lines of same sentence into one paragraph. Single blank line between paragraphs.
6. Clean header/footer remnants. Preserve all Unicode/diacritics.
7. Scene breaks→`---`. Epigraphs/letters→blockquote. Lists→Markdown lists.
8. Centered text (poetry)→separate lines with two trailing spaces.
9. Dialogue lines starting with dash→separate paragraphs.
10. **Fix word boundaries**: false spaces ("imp ortant"→"important") and merged words ("theworld"→"the world"). Use {language} knowledge. Never change actual words.

## NEVER
- Summarize, paraphrase, reorder, translate, or add commentary.
- Wrap in code fences. Drop footnotes/tables/images.

## EXAMPLE
IN: `[H1: Chapter One]` `[BODY: The mo dern world has **great** challenges.[^1]]`
OUT:
# Chapter One

The modern world has **great** challenges.[^1]

Output only clean Markdown.\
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
    cost_usd: float | None = 0.0
    complexity: str = "medium"
    structural_warnings: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def _images(text):
    return re.findall(r"\[IMAGE:([^\]]+)\]", text)


def _validate_output(input_text: str, output_text: str) -> tuple[bool, bool, float, list[str]]:
    """Compare the entire sequence, including repeats, digits and short words."""
    source = _fallback_clean(input_text)

    def letters(text):
        return re.sub(r"[\W_]", "", text.casefold())

    expected, actual = letters(source), letters(output_text)
    ratio = len(actual) / len(expected) if expected else float(not actual)
    # Do not let formatting introduce new breaks inside intact source words.
    # Keep a space-insensitive comparison for legitimate joins.
    def boundaries(text):
        offset = 0
        positions = set()
        for token in text.casefold().split():
            positions.add(offset)
            offset += len(letters(token))
        return positions

    def protected(text):
        return re.findall(r"\b(?:bir\s+de|her\s+şey)\b", re.sub(r"\s+", " ", text.casefold()))

    valid = (protected(source) == protected(output_text)
             and expected == actual and _images(source) == _images(output_text)
             and boundaries(output_text) <= boundaries(source) | {len(expected)})
    return valid, valid, ratio, [] if valid else ["Text or image sequence differs"]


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
        tagged = re.match(r'^\[(H[123]|BODY):\d+(?:\.\d+)?pt[^\]]*\]\s*(.*)$', stripped)
        if tagged:
            kind, body = tagged.groups()
            prefix = "" if kind == "BODY" else "#" * int(kind[1]) + " "
            if out and out[-1]:
                out.append("")
            out.append(prefix + body)
            continue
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
    return repair_boundaries(result.strip())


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

    # Simple: headings + body only, no tables/footnotes/images
    # Fallback handles [H1:]→#, [BODY:]→paragraph perfectly
    if not has_table and not has_footnote and not has_image and body_tags > 0:
        non_body = re.sub(r'\[(?:BODY|H[123]):[^\]]*\]', '', text)
        non_body = re.sub(r'---\s*(?:Sayfa|Page)\s*\d*\s*---', '', non_body)
        non_body = re.sub(r'\s+', '', non_body)
        # Allow headings — fallback converts them correctly
        if len(non_body) < 50:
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

def _calculate_cost(prompt_tokens: int, completion_tokens: int, cached_tokens: int,
                    model: str = "google/gemini-2.5-flash-lite") -> float | None:
    """Use the bundled estimate only for the model it describes."""
    if model != "google/gemini-2.5-flash-lite":
        return None
    # Cached tokens are billed at cache read rate, rest at normal input rate
    normal_input = prompt_tokens - cached_tokens
    cost = (
        (normal_input / 1_000_000) * COST_INPUT_PER_M +
        (cached_tokens / 1_000_000) * COST_CACHE_READ_PER_M +
        (completion_tokens / 1_000_000) * COST_OUTPUT_PER_M
    )
    return round(cost, 6)


def _usage(body, model):
    usage = body.get("usage") or {}
    prompt = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    charge = usage.get("cost")
    if charge is None and usage:
        charge = _calculate_cost(prompt, completion, cached, model)
    return prompt, completion, cached, charge


def cost_summary(results: list[ProcessingResult]) -> str:
    if any(r.cost_usd is None for r in results):
        return ""
    return f", estimated cost: ${sum(r.cost_usd for r in results):.4f}"


def _budget(text, model, mode):
    factor = {"convert": .85, "translate": 1.15, "bilingual": 1.9}[mode]
    options = {"max_tokens": min(12000, 384 + int(len(text) * factor))}
    if model.startswith("deepseek/deepseek-v4.1-flash"):
        options["reasoning"] = {"enabled": False}
    return options


def _uncertain(text):
    return bool(re.search(r"�|\w{28,}|\w{3,}[ \t]+(?:iyor|ıyor|uyor|üyor|mişti|mıştı|lardan|lerden|lıkta|likte)\b|(?:\b\w\s+){4}", text))


def _divide(text):
    # Avoid breaking words, image references, table rows or footnote definitions.
    if "[TABLE]" in text or "[^" in text:
        return None
    cuts = [m.start() for m in re.finditer(r"\n(?=\[(?:BODY|H[123]|IMAGE):)", text) if not text[:m.start()].strip().startswith("--- Sayfa") or "\n" in text[:m.start()]]
    if not cuts:
        cuts = [m.start() for m in re.finditer(r"(?<=[.!?]) +", text)]
    if not cuts:
        cuts = [m.start() for m in re.finditer(r"(?<=\w) +(?=\w)", text)]
    if not cuts:
        return None
    pos = min(cuts, key=lambda i: abs(i - len(text)/2))
    return text[:pos].strip(), text[pos:].strip()


def _combine(chunk, parts, spent=None):
    billed = parts + ([spent] if spent else [])
    ok = all(r.success for r in parts)
    return ProcessingResult(
        chunk.index, "\n\n".join(r.markdown for r in parts), ok,
        error="; ".join(r.error for r in parts if r.error) or None,
        validated=ok and all(r.validated for r in parts),
        prompt_tokens=sum(r.prompt_tokens for r in billed),
        completion_tokens=sum(r.completion_tokens for r in billed),
        cached_tokens=sum(r.cached_tokens for r in billed),
        cost_usd=None if any(r.cost_usd is None for r in billed) else sum(r.cost_usd for r in billed),
        complexity="simple" if all(r.complexity == "simple" for r in billed) else "medium",
        structural_warnings=[w for r in parts for w in r.structural_warnings])


async def _run_pages(chunks, call, mode, progress, offline=False):
    job = jobs.current.get()
    if job:
        job.total = len(chunks)
        job.processing = jobs.time.monotonic()
        job.stage(1, f"{job.read_total} sayfa okundu. {len(chunks)} içerik sayfası işlenecek.")
        job.show()
    limit = min(job.limit if job else 5200, 3300 if mode == "bilingual" else 5200)

    async def part(chunk, split=True):
        jobs.check()
        if mode == "convert" and (offline or (split and not _uncertain(chunk.text))):
            return ProcessingResult(chunk.index, _fallback_clean(chunk.text), True,
                                    validated=True, complexity="simple")
        halves = _divide(chunk.text) if split else None
        if len(chunk.text) > limit and halves:
            if job:
                job.splits += 1
            pieces = [await part(replace(chunk, text=t)) for t in halves]
            return _combine(chunk, pieces)
        spent = await call(chunk)
        if not halves or "Truncated model response" not in (spent.error or ""):
            return spent
        if job:
            job.splits += 1
            job.note(f"Sayfa {chunk.page_start} çıktı sınırında bölündü.")
        pieces = [await part(replace(chunk, text=t), split=False) for t in halves]
        return _combine(chunk, pieces, spent)

    async def page(chunk):
        jobs.check()
        if job:
            key = job.key(chunk.text)
            data = job.load(key)
            if data:
                job.reused += 1
                job.note(f"Sayfa {chunk.page_start} kayıttan alındı.")
                return replace(ProcessingResult(**data), chunk_index=chunk.index,
                               prompt_tokens=0, completion_tokens=0, cached_tokens=0, cost_usd=0)
        if mode == "convert" and _uncertain(chunk.text) and not offline:
            blocks = re.split(r"\n(?=\[(?:BODY|H[123]):)", chunk.text)
            if "[TABLE]" in chunk.text or "[^" in chunk.text:
                blocks = [chunk.text]
            pieces = [await part(replace(chunk, text=t)) for t in blocks if t.strip()]
            result = _combine(chunk, pieces)
        else:
            result = await part(chunk)
        if job:
            job.note(f"Sayfa {chunk.page_start} · " + ("Tamamlandı" if result.success else "Uyarı, işlem kaydını kontrol edin."))
            if result.success:
                job.save(key, result)
            if result.complexity == "simple":
                job.local += 1
            else:
                job.remote += 1
        return result

    results = []
    pending = set()
    queue = iter(chunks)
    try:
        while True:
            jobs.check()
            while len(pending) < MAX_CONCURRENCY:
                chunk = next(queue, None)
                if chunk is None:
                    break
                pending.add(asyncio.create_task(page(chunk)))
            if not pending:
                break
            done, pending = await asyncio.wait(pending, timeout=.25,
                                               return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                r = task.result()
                results.append(r)
                if progress:
                    progress(len(results), len(chunks), r.chunk_index, r.success)
                if job:
                    job.done += 1
                    job.show()
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    return sorted(results, key=lambda r: r.chunk_index)


async def _call_openrouter(
    session: aiohttp.ClientSession,
    chunk: Chunk,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    prev_context: str = "",
    api_key: str = "",
    model: str = "",
    **kwargs,
) -> ProcessingResult:

    # B1: Check complexity — simple chunks skip AI
    complexity = _chunk_complexity(chunk)
    if complexity == "simple" and not _uncertain(chunk.text):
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

    # Font context passed via closure from process_chunks
    font_prefix = kwargs.get("font_prefix", "")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/matrak/pdf-to-epub",
        "X-Title": "PDF-to-EPUB Converter",
    }

    base_payload = {
        "model": model,
        "temperature": TEMPERATURE,
        **_budget(chunk.text, model, "convert"),
    }

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    cost = 0.0

    async def _single_call(messages: list[dict], use_cache: bool = True) -> tuple[str | None, str | None]:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cached_tokens, cost
        payload = {**base_payload, "messages": messages}
        call_headers = {**headers}

        # C1: Context caching — cache the system prompt for Gemini
        if use_cache and model.startswith("google/"):
            payload["provider"] = {"allow_fallbacks": False}
            # OpenRouter passes cache control to Gemini via message-level cache_control
            if model.startswith("google/") and messages and messages[0]["role"] == "system":
                messages[0]["cache_control"] = {"type": "ephemeral"}

        jobs.check()
        job = jobs.current.get()
        if job:
            job.request(chunk.page_start)
            job.active += 1
            job.show()
        try:
            async with session.post(
                OPENROUTER_URL, headers=call_headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=180)
            ) as resp:
                if job:
                    job.response(chunk.page_start, resp.status)
                body = await resp.json()
                if resp.status == 200:
                    choice = body["choices"][0]
                    content = choice["message"]["content"] or ""
                    for fence in ["```markdown\n", "```\n", "```"]:
                        if content.startswith(fence):
                            content = content[len(fence):]
                    if content.endswith("```"):
                        content = content[:-3]

                    # C2: Parse token usage
                    prompt, completion, cached, charge = _usage(body, model)
                    total_prompt_tokens += prompt
                    total_completion_tokens += completion
                    total_cached_tokens += cached
                    cost = cost + charge if cost is not None and charge is not None else None
                    if job:
                        job.cost += charge or 0
                        job.known &= charge is not None
                    if choice.get("finish_reason") == "length":
                        return None, "Truncated model response"
                    return content.strip(), None
                elif resp.status == 429:
                    return None, "rate_limited"
                else:
                    err = body.get("error", {}).get("message", f"HTTP {resp.status}")
                    return None, err
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, IndexError) as e:
            return None, str(e)
        finally:
            if job:
                job.pages.pop(chunk.page_start, None)
                job.active -= 1
                job.show()

    # B3: Cross-chunk context — prefix previous chunk's last heading + paragraph
    context_prefix = ""
    if prev_context:
        context_prefix = f"[CONTEXT FROM PREVIOUS SECTION]\n{prev_context}\n[END CONTEXT]\n\n"

    user_msg = f"{font_prefix}{context_prefix}Convert the following annotated PDF text to clean Markdown (pages {chunk.page_start}-{chunk.page_end}):\n\n{chunk.text}"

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
                if error != "Truncated model response" and attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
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
            content = repair_boundaries(_normalize_markdown(content))

            # Validate
            is_valid, _, word_ratio, missing = _validate_output(chunk.text, content)

            # D2: Structural validation
            struct_warnings = _validate_structure(content)

            if is_valid:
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

            error2 = None
            # Content loss — retry with warning
            if attempt < MAX_RETRIES - 1:
                missing_info = ""
                if missing:
                    missing_info = "\nMissing sentences:\n" + "\n".join(f"- {m}" for m in missing[:3])
                retry_msg = (
                    f"WARNING: Content loss detected in your previous output "
                    f"(character ratio: {word_ratio:.0%}).{missing_info}\n\n"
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
                    content2 = repair_boundaries(_normalize_markdown(content2))
                    is_valid2, _, word_ratio2, _ = _validate_output(chunk.text, content2)
                    if is_valid2:
                        content, word_ratio, is_valid = content2, word_ratio2, is_valid2
                        struct_warnings = _validate_structure(content)

                if is_valid:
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

            return ProcessingResult(
                chunk_index=chunk.index, markdown=_fallback_clean(chunk.text),
                success=False, error="Truncated model response" if error2 == "Truncated model response" else f"Content loss ({word_ratio:.0%}), raw fallback used",
                word_ratio=word_ratio, validated=False,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cached_tokens=total_cached_tokens,
                cost_usd=cost,
                complexity=complexity,
            )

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

    for index, line in enumerate(lines):
        if re.match(r'^#{1,6}\s', line):
            last_heading = line
        elif line.strip():
            if not last_para_lines or lines[index - 1].strip():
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

    offline = not api_key or api_key.startswith("sk-or-YOUR")

    system_prompt = _build_system_prompt(language)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    # Font context goes in user message (not system) for better cache hits
    font_prefix = ""
    if font_stats:
        hsizes = ', '.join(f'{s}pt' for s in font_stats.heading_sizes) if font_stats.heading_sizes else 'unknown'
        font_prefix = f"Font info: body={font_stats.body_size}pt, headings={hsizes}. Larger than body=heading.\n"

    # Only send uncertain fragments, without neighboring clean text.
    chunks_sorted = sorted(chunks, key=lambda c: c.index)
    async with aiohttp.ClientSession() as session:
        async def call(chunk):
            return await _call_openrouter(session, chunk, semaphore, system_prompt,
                                          api_key=api_key, model=model, font_prefix=font_prefix)
        results = await _run_pages(chunks_sorted, call, "convert", on_progress, offline)


    # Log total cost
    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    simple_count = sum(1 for r in results if r.complexity == "simple")
    logger.info(
        "AI processing complete: %d chunks (%d simple/skipped), "
        "tokens: %d prompt + %d completion (%d cached)%s",
        len(results), simple_count,
        total_prompt, total_completion, total_cached,
        cost_summary(results),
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


# ═══════════════════════════════════════════════════════════════════════════
# Translation mode
# ═══════════════════════════════════════════════════════════════════════════

def _build_translation_prompt(source_lang: str, target_lang: str) -> str:
    """Build system prompt for translating + formatting PDF text."""
    return f"""\
You are a professional book translator and formatter. Translate annotated PDF text from {source_lang} to {target_lang} and output clean Markdown.

## RULES
1. Translate ALL text faithfully from {source_lang} to {target_lang}. Preserve the author's tone, style, and intent.
2. `[H1:...]`→`#`, `[H2:...]`→`##`, `[H3:...]`→`###`, `[BODY:...]`→paragraph.
3. Remove all semantic tags, `--- Page N ---`, `--- Footnotes ---` lines from output.
4. Preserve **bold**, *italic* formatting. Keep `[IMAGE:...]` unchanged. Translate footnote text but keep `[^N]` refs/defs.
5. Remove `[TABLE]`/`[/TABLE]` tags but translate table content.
6. Keep each BODY paragraph separate. Single blank line between paragraphs.
7. Fix word boundaries before translating: false spaces and merged words.
8. Scene breaks→`---`. Epigraphs/letters→blockquote. Lists→Markdown lists.
9. Proper nouns remain in original form unless they have a well-known {target_lang} equivalent.
10. Technical terms, book/movie titles: keep original in parentheses if helpful.
11. Translate idioms to natural {target_lang} equivalents, NOT word-for-word.
12. Each source paragraph = one translated paragraph. Do NOT merge or split paragraphs.

## NEVER
- Skip or summarize any paragraph.
- Add commentary, translator notes, or explanations.
- Wrap in code fences.
- Leave untranslated text (except proper nouns per rule 9-10).
- Change structure or order of content.

Output only translated clean Markdown.\
"""


def _build_bilingual_prompt(source_lang: str, target_lang: str) -> str:
    """Build system prompt for bilingual paragraph-by-paragraph output."""
    return f"""\
You are a professional book translator. Process annotated PDF text from {source_lang} and produce bilingual Markdown: each body paragraph shows the original text as a blockquote followed by its {target_lang} translation.

## FORMAT
For each `[BODY:...]` paragraph:
1. Output the cleaned original {source_lang} text as a blockquote (> prefix)
2. Output the {target_lang} translation as a normal paragraph
3. Blank line between pairs

Headings (`[H1/H2/H3:...]`): translate to {target_lang} ONLY using # / ## / ###. Do NOT duplicate headings.

Example output:
# Translated Heading

> Original first paragraph in {source_lang}.

Translated first paragraph in {target_lang}.

> Original second paragraph.

Translated second paragraph.

## RULES
1. `[H1:...]`→`#`, `[H2:...]`→`##`, `[H3:...]`→`###` — translate heading text to {target_lang}.
2. `[BODY:...]`→blockquote (cleaned original) + paragraph (translation).
3. Remove all semantic tags, `--- Page N ---`, `--- Footnotes ---` lines.
4. Preserve **bold**, *italic*. Keep `[IMAGE:...]` unchanged (no blockquote). Translate footnote text, keep `[^N]` refs.
5. Remove `[TABLE]`/`[/TABLE]` tags, translate table content (no blockquote for tables).
6. Keep one pair per BODY paragraph. Fix false spaces and merged words in original text.
7. Scene breaks→`---`. Lists→Markdown lists (original + translation).
8. Proper nouns: keep original form.
9. Translate idioms naturally, NOT word-for-word.
10. One source paragraph = one blockquote + one translated paragraph. Do NOT merge or split.

## NEVER
- Skip any paragraph or its translation pair.
- Add translator notes or commentary.
- Wrap in code fences.
- Put headings in blockquotes.

Output only bilingual Markdown.\
"""


def _translation_complete(source: str, output: str, bilingual: bool):
    """Structural checks only. Headings, figures and tables are never doubled."""
    clean = _fallback_clean(source)

    def paragraphs(md):
        return [part.strip() for part in re.split(r"\n\s*\n", md)
                if part.strip() and not part.strip().startswith(("#", "[IMAGE:", "|", "[^", "---"))]

    original = paragraphs(clean)
    translated = paragraphs(output)
    quotes = [part for part in translated if part.startswith(">")]
    expected = len(original) * (2 if bilingual else 1)
    ratio = len(translated) / expected if expected else 1.0
    if not output.strip() or _images(source) != _images(output):
        return False, ratio
    if len(re.findall(r"^#+\s", output, re.M)) < len(re.findall(r"^#+\s", clean, re.M)):
        return False, ratio
    if bilingual:
        if len(quotes) != len(original) or len(translated) != expected:
            return False, ratio
        for src, quote, target in zip(original, translated[::2], translated[1::2]):
            if not quote.startswith(">") or target.startswith(">"):
                return False, ratio
            if not _validate_output(src, quote)[0]:
                return False, ratio
    if (len(re.findall(r"^\|", output, re.M)) < len(re.findall(r"^\|", clean, re.M))
            or not set(re.findall(r"\[\^\d+\]", clean)) <= set(re.findall(r"\[\^\d+\]", output))):
        return False, ratio
    if len(translated) != expected or len(output) < len(clean) * .2:
        return False, ratio
    return True, ratio


async def _call_openrouter_translate(
    session: aiohttp.ClientSession,
    chunk: Chunk,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    prev_context: str = "",
    api_key: str = "",
    model: str = "",
    **kwargs,
) -> ProcessingResult:
    """Translate text, keeping illustration-only chunks local."""
    local = _fallback_clean(chunk.text)
    if _images(local) and not re.sub(r"\[IMAGE:[^\]]+\]", "", local).strip():
        return ProcessingResult(chunk.index, local, True, validated=True)

    font_prefix = kwargs.get("font_prefix", "")
    glossary = kwargs.get("glossary", "")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/matrak/pdf-to-epub",
        "X-Title": "PDF-to-EPUB Translator",
    }

    base_payload = {
        "model": model,
        "temperature": 0.3,
        **_budget(chunk.text, model, "bilingual" if kwargs.get("bilingual") else "translate"),
    }

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    cost = 0.0

    async def _single_call(messages: list[dict]) -> tuple[str | None, str | None]:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cached_tokens, cost
        payload = {**base_payload, "messages": messages}

        if model.startswith("google/") and messages and messages[0]["role"] == "system":
            messages[0]["cache_control"] = {"type": "ephemeral"}

        jobs.check()
        job = jobs.current.get()
        if job:
            job.request(chunk.page_start)
            job.active += 1
            job.show()
        try:
            async with session.post(
                OPENROUTER_URL, headers=headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=300)
            ) as resp:
                if job:
                    job.response(chunk.page_start, resp.status)
                body = await resp.json()
                if resp.status == 200:
                    choice = body["choices"][0]
                    content = choice["message"]["content"] or ""
                    for fence in ["```markdown\n", "```\n", "```"]:
                        if content.startswith(fence):
                            content = content[len(fence):]
                    if content.endswith("```"):
                        content = content[:-3]

                    prompt, completion, cached, charge = _usage(body, model)
                    total_prompt_tokens += prompt
                    total_completion_tokens += completion
                    total_cached_tokens += cached
                    cost = cost + charge if cost is not None and charge is not None else None
                    if job:
                        job.cost += charge or 0
                        job.known &= charge is not None
                    if choice.get("finish_reason") == "length":
                        return None, "Truncated model response"
                    return content.strip(), None
                elif resp.status == 429:
                    return None, "rate_limited"
                else:
                    err = body.get("error", {}).get("message", f"HTTP {resp.status}")
                    return None, err
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, IndexError) as e:
            return None, str(e)
        finally:
            if job:
                job.pages.pop(chunk.page_start, None)
                job.active -= 1
                job.show()

    # Build user message with optional context and glossary
    context_prefix = ""
    if prev_context:
        context_prefix = f"[SOURCE CONTEXT — do not output]\n{prev_context}\n[END CONTEXT]\n\n"

    glossary_prefix = ""
    if glossary:
        glossary_prefix = f"[GLOSSARY — use these translations consistently]\n{glossary}\n[END GLOSSARY]\n\n"

    user_msg = f"{font_prefix}{glossary_prefix}{context_prefix}Translate and format (pages {chunk.page_start}-{chunk.page_end}):\n\n{chunk.text}"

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
                if error != "Truncated model response" and attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return ProcessingResult(
                    chunk_index=chunk.index,
                    markdown=_fallback_clean(chunk.text),
                    success=False,
                    error=f"API error: {error}",
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                )

            content = repair_boundaries(_normalize_markdown(content))
            struct_warnings = _validate_structure(content)

            valid, para_ratio = _translation_complete(
                chunk.text, content, kwargs.get("bilingual", False)
            )
            if valid:
                return ProcessingResult(
                    chunk_index=chunk.index,
                    markdown=content,
                    success=True,
                    word_ratio=para_ratio,
                    validated=True,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    cached_tokens=total_cached_tokens,
                    cost_usd=cost,
                    structural_warnings=struct_warnings,
                )

            # Invalid structure: retry, then return an explicit failure.

    return ProcessingResult(
        chunk_index=chunk.index,
        markdown=_fallback_clean(chunk.text),
        success=False,
        error="Translation failed after max retries",
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        cached_tokens=total_cached_tokens,
        cost_usd=cost,
    )


async def translate_chunks(
    chunks: list[Chunk],
    font_stats: FontStats | None = None,
    on_progress: callable = None,
    api_key: str = "",
    model: str = "",
    source_lang: str = "en",
    target_lang: str = "tr",
    **kwargs,
) -> list[ProcessingResult]:
    """Translate all chunks from source_lang to target_lang with formatting.
    Pass bilingual=True for bilingual paragraph-by-paragraph output."""
    api_key = api_key or DEFAULT_API_KEY
    model = model or DEFAULT_MODEL

    if not api_key or api_key.startswith("sk-or-YOUR"):
        results = []
        for chunk in chunks:
            results.append(ProcessingResult(
                chunk_index=chunk.index, markdown=_fallback_clean(chunk.text),
                success=False, error="No API key — translation requires API key",
            ))
            if on_progress:
                on_progress(len(results), len(chunks), chunk.index, False)
        return results

    bilingual = kwargs.get("bilingual", False)
    if bilingual:
        system_prompt = _build_bilingual_prompt(source_lang, target_lang)
    else:
        system_prompt = _build_translation_prompt(source_lang, target_lang)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    font_prefix = ""
    if font_stats:
        hsizes = ', '.join(f'{s}pt' for s in font_stats.heading_sizes) if font_stats.heading_sizes else 'unknown'
        font_prefix = f"Font info: body={font_stats.body_size}pt, headings={hsizes}.\n"

    # Pre-compute cross-chunk context from raw text
    chunks_sorted = sorted(chunks, key=lambda c: c.index)
    prev_contexts: dict[int, str] = {}
    for i, chunk in enumerate(chunks_sorted):
        if i > 0:
            prev_chunk = chunks_sorted[i - 1]
            prev_contexts[chunk.index] = _extract_chunk_tail(_fallback_clean(prev_chunk.text))

    results: list[ProcessingResult] = []

    async with aiohttp.ClientSession() as session:
        async def call(chunk):
            return await _call_openrouter_translate(
                session, chunk, semaphore, system_prompt, prev_contexts.get(chunk.index, ""),
                api_key=api_key, model=model, font_prefix=font_prefix, bilingual=bilingual)
        results = await _run_pages(chunks_sorted, call, "bilingual" if bilingual else "translate", on_progress)


    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    logger.info(
        "Translation complete: %d chunks, tokens: %d prompt + %d completion (%d cached)%s",
        len(results), total_prompt, total_completion, total_cached, cost_summary(results),
    )

    return results
