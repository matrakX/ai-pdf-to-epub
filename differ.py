"""
differ.py — Character/word-level diff reporting.

Compares original extracted text with AI-processed text to:
  - Compute accuracy score (% text preserved)
  - Generate HTML diff report (red = removed, green = added)
  - Per-chunk and total scores
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import escape as html_escape


@dataclass
class DiffResult:
    overall_score: float          # 0.0 – 1.0
    chunk_scores: list[float]     # per-chunk scores
    html_report: str              # styled HTML diff
    total_words_original: int
    total_words_processed: int
    words_preserved: int
    words_added: int
    words_removed: int


def _normalize(text: str) -> str:
    """Strip formatting tags and normalize whitespace for comparison."""
    t = re.sub(r'\[(?:H[123]|BODY):[^\]]*\]', '', text)
    t = re.sub(r'\[/?TABLE\]', '', t)
    t = re.sub(r'\[\^(\d+)\]', '', t)
    t = re.sub(r'\[\^(\d+)\]:[^\n]+', '', t)
    t = re.sub(r'\[IMAGE:[^\]]+\]', '', t)
    t = re.sub(r'--- Sayfa \d+ ---', '', t)
    t = re.sub(r'[#*_\[\]|>~`]', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def _tokenize(text: str) -> list[str]:
    return text.split()


def compute_diff(
    original_chunks: list[str],
    processed_chunks: list[str],
) -> DiffResult:
    """Compute word-level diff between original and processed texts."""
    chunk_scores = []
    all_original_words = []
    all_processed_words = []

    # Per-chunk comparison
    max_len = max(len(original_chunks), len(processed_chunks))
    for i in range(max_len):
        orig = _normalize(original_chunks[i]) if i < len(original_chunks) else ""
        proc = _normalize(processed_chunks[i]) if i < len(processed_chunks) else ""
        orig_words = _tokenize(orig)
        proc_words = _tokenize(proc)
        all_original_words.extend(orig_words)
        all_processed_words.extend(proc_words)

        if not orig_words:
            chunk_scores.append(1.0 if not proc_words else 0.5)
        else:
            sm = SequenceMatcher(None, orig_words, proc_words)
            chunk_scores.append(sm.ratio())

    # Total score
    total_sm = SequenceMatcher(None, all_original_words, all_processed_words)
    overall_score = total_sm.ratio()

    # Count operations
    words_preserved = 0
    words_added = 0
    words_removed = 0
    for tag, i1, i2, j1, j2 in total_sm.get_opcodes():
        if tag == "equal":
            words_preserved += (i2 - i1)
        elif tag == "delete":
            words_removed += (i2 - i1)
        elif tag == "insert":
            words_added += (j2 - j1)
        elif tag == "replace":
            words_removed += (i2 - i1)
            words_added += (j2 - j1)

    # Generate HTML diff report
    html_report = _generate_html_diff(
        all_original_words, all_processed_words, total_sm, overall_score,
        len(all_original_words), len(all_processed_words),
        words_preserved, words_added, words_removed, chunk_scores,
    )

    return DiffResult(
        overall_score=overall_score,
        chunk_scores=chunk_scores,
        html_report=html_report,
        total_words_original=len(all_original_words),
        total_words_processed=len(all_processed_words),
        words_preserved=words_preserved,
        words_added=words_added,
        words_removed=words_removed,
    )


def _generate_html_diff(
    orig_words, proc_words, sm, overall_score,
    total_orig, total_proc, preserved, added, removed, chunk_scores,
) -> str:
    """Generate styled HTML diff report."""
    css = """
    <style>
        body { font-family: -apple-system, 'Segoe UI', sans-serif; margin: 2em; line-height: 1.6; color: #222; }
        .stats { background: #f7f7f7; border-radius: 8px; padding: 1.2em; margin-bottom: 2em; }
        .stats h2 { margin-top: 0; }
        .score { font-size: 2em; font-weight: bold; }
        .score.high { color: #22863a; }
        .score.medium { color: #e36209; }
        .score.low { color: #cb2431; }
        .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.8em; margin-top: 1em; }
        .stat-item { background: #fff; padding: 0.6em; border-radius: 4px; text-align: center; }
        .stat-item .label { font-size: 0.85em; color: #666; }
        .stat-item .value { font-size: 1.2em; font-weight: bold; }
        .chunk-scores { margin: 1em 0; }
        .chunk-bar { height: 6px; display: inline-block; margin-right: 2px; border-radius: 3px; }
        .diff-text { font-family: 'Consolas', 'Monaco', monospace; font-size: 0.9em; line-height: 1.8; padding: 1em; background: #fafafa; border-radius: 8px; white-space: pre-wrap; word-wrap: break-word; max-height: 60vh; overflow-y: auto; }
        .del { background-color: #fdd; color: #b31d28; text-decoration: line-through; padding: 0.1em 0.2em; border-radius: 2px; }
        .ins { background-color: #dfd; color: #176f2c; padding: 0.1em 0.2em; border-radius: 2px; }
    </style>
    """

    score_pct = overall_score * 100
    score_class = "high" if score_pct >= 90 else ("medium" if score_pct >= 70 else "low")

    header = f"""
    <div class="stats">
        <h2>Text Preservation Report</h2>
        <div class="score {score_class}">{score_pct:.1f}% text preserved</div>
        <div class="stat-grid">
            <div class="stat-item"><div class="label">Original words</div><div class="value">{total_orig:,}</div></div>
            <div class="stat-item"><div class="label">Processed words</div><div class="value">{total_proc:,}</div></div>
            <div class="stat-item"><div class="label">Preserved</div><div class="value" style="color:#22863a">{preserved:,}</div></div>
            <div class="stat-item"><div class="label">Added</div><div class="value" style="color:#0366d6">{added:,}</div></div>
            <div class="stat-item"><div class="label">Removed</div><div class="value" style="color:#cb2431">{removed:,}</div></div>
        </div>
    </div>
    """

    # Chunk score bars
    chunk_html = '<div class="chunk-scores"><strong>Per-chunk score:</strong><br/>'
    for i, s in enumerate(chunk_scores):
        color = "#22863a" if s >= 0.9 else ("#e36209" if s >= 0.7 else "#cb2431")
        width = max(4, int(s * 60))
        chunk_html += f'<span class="chunk-bar" style="width:{width}px;background:{color}" title="Chunk {i+1}: {s*100:.0f}%"></span>'
    chunk_html += '</div>'

    # Word-level diff (limit to first 2000 ops to keep report manageable)
    diff_parts = []
    op_count = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if op_count > 2000:
            diff_parts.append('<span style="color:#666">[... remaining differences truncated ...]</span>')
            break
        if tag == "equal":
            text = " ".join(orig_words[i1:i2])
            diff_parts.append(html_escape(text))
        elif tag == "delete":
            text = " ".join(orig_words[i1:i2])
            diff_parts.append(f'<span class="del">{html_escape(text)}</span>')
        elif tag == "insert":
            text = " ".join(proc_words[j1:j2])
            diff_parts.append(f'<span class="ins">{html_escape(text)}</span>')
        elif tag == "replace":
            old = " ".join(orig_words[i1:i2])
            new = " ".join(proc_words[j1:j2])
            diff_parts.append(f'<span class="del">{html_escape(old)}</span>')
            diff_parts.append(f'<span class="ins">{html_escape(new)}</span>')
        op_count += 1

    diff_html = '<h3>Detailed Diff View</h3>\n<div class="diff-text">' + " ".join(diff_parts) + '</div>'

    return f"<html><head>{css}</head><body>{header}{chunk_html}{diff_html}</body></html>"
