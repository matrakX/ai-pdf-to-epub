"""
app.py — Gradio web UI for PDF-to-EPUB conversion.

Features:
  - Single file & batch (multiple PDF) conversion
  - Configurable AI model and API key via UI
  - Auto language detection or manual selection
  - Tab layout: Output | Preview | Diff Report | Validation
  - Live progress logging
  - EPUB preview with cover thumbnail, TOC list, HTML chapter preview
  - Diff report toggle
  - Validation logging
  - ZIP output for batch conversions
"""

import asyncio
import atexit
import io
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import gradio as gr

from extractor import extract_pdf, ExtractionResult
from processor import process_chunks, translate_chunks, ProcessingResult, FontStats
from builder import build_epub
from differ import compute_diff, DiffResult
from validator import validate_epub, ValidationResult


# Temp directory tracking for cleanup
_temp_dirs: list[Path] = []


def _cleanup_temp_dirs():
    """Remove previously created temp directories."""
    for d in _temp_dirs:
        shutil.rmtree(d, ignore_errors=True)
    _temp_dirs.clear()


atexit.register(_cleanup_temp_dirs)


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════

async def _convert_single(
    pdf_path: str,
    chunk_size: int,
    generate_diff: bool,
    api_key: str = "",
    model: str = "",
    language: str = "auto",
    progress_callback=None,
) -> dict:
    """Convert a single PDF. Returns dict with epub_path, log, diff_html, validation, etc."""
    log_lines = []

    def log(msg: str):
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines))

    pdf_name = Path(pdf_path).stem
    log(f"📄 Opening PDF: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Extracting text (font analysis, table scan, footnote detection)...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=chunk_size)

    log(f"  • {extraction.total_pages} pages, {len(extraction.chunks)} chunks")
    log(f"  • Body font: {extraction.font_stats.body_size}pt")
    if extraction.font_stats.heading_sizes:
        log(f"  • Heading fonts: {', '.join(f'{s}pt' for s in extraction.font_stats.heading_sizes)}")
    log(f"  • {len(extraction.images)} images, {len(extraction.footnotes)} footnotes")
    if extraction.pdf_toc:
        log(f"  • PDF TOC: {len(extraction.pdf_toc)} entries")
    log(f"  • Detected title: {extraction.title_guess}")
    log(f"  • Author: {extraction.author_guess}")
    if extraction.cover_image:
        log("  • Cover image found ✓")
    if extraction.skipped_pages:
        count = len(extraction.skipped_pages)
        if count <= 10:
            pages_str = ", ".join(str(p) for p in extraction.skipped_pages)
            log(f"  ⚠ {count} blank pages skipped (scanned/image?): page {pages_str}")
        else:
            log(f"  ⚠ {count} blank pages skipped (may be scanned PDF, OCR needed)")

    # Auto-detect language from first chunk text
    detected_lang = language
    if language == "auto":
        detected_lang = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Detected language: {detected_lang}")

    # ── Process with AI ──────────────────────────────────
    log(f"\n🤖 Formatting text with AI ({model})...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_ai_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Chunk {idx + 1} {status}")

    results: list[ProcessingResult] = await process_chunks(
        extraction.chunks,
        font_stats=extraction.font_stats,
        on_progress=on_ai_progress,
        api_key=api_key,
        model=model,
        language=detected_lang,
    )

    success_count = sum(1 for r in results if r.success)
    validated_count = sum(1 for r in results if r.validated)
    avg_ratio = sum(r.word_ratio for r in results) / len(results) if results else 0

    log(f"\n📊 AI results: {success_count}/{len(results)} successful, "
        f"{validated_count} validated, avg word ratio: {avg_ratio:.0%}")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)
    simple_count = sum(1 for r in results if r.complexity == "simple")

    if total_prompt_tokens > 0:
        log(f"💰 Token usage: {total_prompt_tokens:,} input + {total_completion_tokens:,} output "
            f"({total_cached_tokens:,} cached), total cost: ${total_cost:.4f}")
    if simple_count > 0:
        log(f"⚡ {simple_count} simple chunks processed directly (AI skipped)")

    for r in results:
        if r.error:
            log(f"  ⚠ Chunk {r.chunk_index + 1}: {r.error}")
        if r.structural_warnings:
            log(f"  🔍 Chunk {r.chunk_index + 1} structural warnings: {'; '.join(r.structural_warnings)}")

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 Building EPUB...")
    output_dir = Path(tempfile.mkdtemp(prefix="epub_"))
    _temp_dirs.append(output_dir)
    epub_path = output_dir / f"{pdf_name}.epub"

    build_epub(
        markdown_text=markdown_text,
        output_path=epub_path,
        title=extraction.title_guess,
        author=extraction.author_guess,
        language=detected_lang,
        cover_image=extraction.cover_image,
        images=extraction.images,
        pdf_toc=extraction.pdf_toc,
        total_pages=extraction.total_pages,
        pages_per_chunk=chunk_size,
    )
    epub_size = epub_path.stat().st_size
    if epub_size >= 1024 * 1024:
        log(f"  ✓ EPUB yazıldı: {epub_path.name} ({epub_size / (1024*1024):.1f} MB)")
    else:
        log(f"  ✓ EPUB yazıldı: {epub_path.name} ({epub_size / 1024:.0f} KB)")

    # ── Validate ─────────────────────────────────────────
    log("\n🔎 Validating EPUB...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())

    # ── Diff report ──────────────────────────────────────
    diff_html = ""
    if generate_diff:
        log("\n📊 Generating diff report...")
        processed_texts = [r.markdown for r in results]
        diff_result: DiffResult = compute_diff(original_chunks_text, processed_texts)
        diff_html = diff_result.html_report
        log(f"  Text preservation score: {diff_result.overall_score * 100:.1f}%")
        log(f"  Original: {diff_result.total_words_original:,} words → "
            f"Processed: {diff_result.total_words_processed:,} words")

    # ── Preview data ─────────────────────────────────────
    preview_html = _generate_preview_html(markdown_text, extraction)

    log(f"\n✅ Conversion complete!")

    return {
        "epub_path": str(epub_path),
        "log": "\n".join(log_lines),
        "diff_html": diff_html,
        "preview_html": preview_html,
        "validation": val_result.summary(),
    }


def _generate_preview_html(markdown_text: str, extraction: ExtractionResult) -> str:
    """Generate a preview HTML for the EPUB content."""
    import markdown as md_lib

    parts = []
    parts.append('<div style="font-family: Georgia, serif; padding: 1em; max-width: 700px; margin: auto;">')

    # Title
    parts.append(f'<h1 style="text-align:center; margin-bottom:0.5em;">{extraction.title_guess}</h1>')
    parts.append(f'<p style="text-align:center; color:#666;">{extraction.total_pages} pages</p>')
    parts.append('<hr/>')

    # TOC from PDF
    if extraction.pdf_toc:
        parts.append('<h2>Table of Contents</h2><ul style="list-style:none; padding-left:0;">')
        for level, title, page in extraction.pdf_toc:
            indent = (level - 1) * 20
            parts.append(
                f'<li style="margin-left:{indent}px; padding:2px 0;">'
                f'<span style="color:#888;">p.{page}</span> {title}</li>'
            )
        parts.append('</ul><hr/>')

    # First chapter preview (first 3000 chars of markdown)
    preview_md = markdown_text[:3000]
    if len(markdown_text) > 3000:
        preview_md += "\n\n*[... preview truncated ...]*"

    preview_body = md_lib.markdown(preview_md, extensions=["tables", "smarty"])
    parts.append('<h2>Preview</h2>')
    parts.append(preview_body)
    parts.append('</div>')

    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# Translate pipeline
# ═══════════════════════════════════════════════════════════════════════════

async def _translate_single(
    pdf_path: str,
    chunk_size: int,
    api_key: str = "",
    model: str = "",
    source_lang: str = "auto",
    target_lang: str = "tr",
    progress_callback=None,
) -> dict:
    """Translate a single PDF and build EPUB in target language."""
    log_lines = []

    def log(msg: str):
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines))

    pdf_name = Path(pdf_path).stem
    log(f"📄 Opening PDF: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Extracting text...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=chunk_size)

    log(f"  • {extraction.total_pages} pages, {len(extraction.chunks)} chunks")
    log(f"  • Body font: {extraction.font_stats.body_size}pt")
    log(f"  • {len(extraction.images)} images, {len(extraction.footnotes)} footnotes")
    if extraction.cover_image:
        log("  • Cover image found ✓")

    # Auto-detect source language
    detected_source = source_lang
    if source_lang == "auto":
        detected_source = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Detected source language: {detected_source}")

    log(f"  🎯 Target language: {target_lang}")

    # ── Translate with AI ────────────────────────────────
    log(f"\n🌍 Translating {detected_source} → {target_lang} with AI ({model})...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Chunk {idx + 1} {status}")

    results: list[ProcessingResult] = await translate_chunks(
        extraction.chunks,
        font_stats=extraction.font_stats,
        on_progress=on_progress,
        api_key=api_key,
        model=model,
        source_lang=detected_source,
        target_lang=target_lang,
    )

    success_count = sum(1 for r in results if r.success)
    log(f"\n📊 Translation results: {success_count}/{len(results)} successful")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)

    if total_prompt_tokens > 0:
        log(f"💰 Token usage: {total_prompt_tokens:,} input + {total_completion_tokens:,} output "
            f"({total_cached_tokens:,} cached), total cost: ${total_cost:.4f}")

    for r in results:
        if r.error:
            log(f"  ⚠ Chunk {r.chunk_index + 1}: {r.error}")

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 Building EPUB...")
    output_dir = Path(tempfile.mkdtemp(prefix="epub_"))
    _temp_dirs.append(output_dir)
    epub_path = output_dir / f"{pdf_name}_{target_lang}.epub"

    build_epub(
        markdown_text=markdown_text,
        output_path=epub_path,
        title=extraction.title_guess,
        author=extraction.author_guess,
        language=target_lang,
        cover_image=extraction.cover_image,
        images=extraction.images,
        pdf_toc=extraction.pdf_toc,
        total_pages=extraction.total_pages,
        pages_per_chunk=chunk_size,
    )
    epub_size = epub_path.stat().st_size
    size_str = f"{epub_size / (1024*1024):.1f} MB" if epub_size >= 1024*1024 else f"{epub_size / 1024:.0f} KB"
    log(f"  ✓ EPUB created: {epub_path.name} ({size_str})")

    # ── Validate ─────────────────────────────────────────
    log("\n🔎 Validating EPUB...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())

    # ── Diff (original vs translation) ───────────────────
    log("\n📊 Generating comparison report...")
    diff_result: DiffResult = compute_diff(original_chunks_text, [r.markdown for r in results])
    diff_html = diff_result.html_report

    # ── Preview ──────────────────────────────────────────
    preview_html = _generate_preview_html(markdown_text, extraction)

    log(f"\n✅ Translation complete!")

    return {
        "epub_path": str(epub_path),
        "log": "\n".join(log_lines),
        "diff_html": diff_html,
        "preview_html": preview_html,
        "validation": val_result.summary(),
    }


async def _bilingual_single(
    pdf_path: str,
    chunk_size: int,
    api_key: str = "",
    model: str = "",
    source_lang: str = "auto",
    target_lang: str = "tr",
    progress_callback=None,
) -> dict:
    """Build a bilingual EPUB — each paragraph in both source and target language."""
    log_lines = []

    def log(msg: str):
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines))

    pdf_name = Path(pdf_path).stem
    log(f"📄 Opening PDF: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Extracting text...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=chunk_size)

    log(f"  • {extraction.total_pages} pages, {len(extraction.chunks)} chunks")
    log(f"  • Body font: {extraction.font_stats.body_size}pt")
    log(f"  • {len(extraction.images)} images, {len(extraction.footnotes)} footnotes")
    if extraction.cover_image:
        log("  • Cover image found ✓")

    # Auto-detect source language
    detected_source = source_lang
    if source_lang == "auto":
        detected_source = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Detected source language: {detected_source}")

    log(f"  🎯 Target language: {target_lang}")

    # ── Bilingual translate with AI ──────────────────────
    log(f"\n📚 Building bilingual {detected_source} ↔ {target_lang} with AI ({model})...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Chunk {idx + 1} {status}")

    results: list[ProcessingResult] = await translate_chunks(
        extraction.chunks,
        font_stats=extraction.font_stats,
        on_progress=on_progress,
        api_key=api_key,
        model=model,
        source_lang=detected_source,
        target_lang=target_lang,
        bilingual=True,
    )

    success_count = sum(1 for r in results if r.success)
    log(f"\n📊 Bilingual results: {success_count}/{len(results)} successful")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)

    if total_prompt_tokens > 0:
        log(f"💰 Token usage: {total_prompt_tokens:,} input + {total_completion_tokens:,} output "
            f"({total_cached_tokens:,} cached), total cost: ${total_cost:.4f}")

    for r in results:
        if r.error:
            log(f"  ⚠ Chunk {r.chunk_index + 1}: {r.error}")

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 Building bilingual EPUB...")
    output_dir = Path(tempfile.mkdtemp(prefix="epub_"))
    _temp_dirs.append(output_dir)
    epub_path = output_dir / f"{pdf_name}_bilingual_{target_lang}.epub"

    build_epub(
        markdown_text=markdown_text,
        output_path=epub_path,
        title=extraction.title_guess,
        author=extraction.author_guess,
        language=target_lang,
        cover_image=extraction.cover_image,
        images=extraction.images,
        pdf_toc=extraction.pdf_toc,
        total_pages=extraction.total_pages,
        pages_per_chunk=chunk_size,
    )
    epub_size = epub_path.stat().st_size
    size_str = f"{epub_size / (1024*1024):.1f} MB" if epub_size >= 1024*1024 else f"{epub_size / 1024:.0f} KB"
    log(f"  ✓ EPUB created: {epub_path.name} ({size_str})")

    # ── Validate ─────────────────────────────────────────
    log("\n🔎 Validating EPUB...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())

    # ── Diff (original vs bilingual) ─────────────────────
    log("\n📊 Generating comparison report...")
    diff_result: DiffResult = compute_diff(original_chunks_text, [r.markdown for r in results])
    diff_html = diff_result.html_report

    # ── Preview ──────────────────────────────────────────
    preview_html = _generate_preview_html(markdown_text, extraction)

    log(f"\n✅ Bilingual EPUB complete!")

    return {
        "epub_path": str(epub_path),
        "log": "\n".join(log_lines),
        "diff_html": diff_html,
        "preview_html": preview_html,
        "validation": val_result.summary(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Gradio handlers
# ═══════════════════════════════════════════════════════════════════════════

def convert_handler(files, chunk_size, generate_diff, api_key, model, language, progress=gr.Progress()):
    """Main conversion handler — supports single and batch files."""
    if not files:
        return None, "❌ Please upload a PDF file.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ No valid PDF file found.", "", "", ""

    # Validate API key
    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY
    if not api_key:
        return None, "❌ Please enter your OpenRouter API key.", "", "", ""

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

    # Clean up temp dirs from previous conversions
    _cleanup_temp_dirs()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        for i, pdf_path in enumerate(file_paths):
            if is_batch:
                all_logs.append(f"\n{'='*60}\n📚 File {i+1}/{len(file_paths)}: {Path(pdf_path).name}\n{'='*60}")

            try:
                result = loop.run_until_complete(
                    _convert_single(pdf_path, chunk_size, generate_diff,
                                    api_key=api_key, model=model, language=language)
                )

                epub_paths.append(result["epub_path"])
                all_logs.append(result["log"])
                if result["diff_html"]:
                    all_diff_html.append(result["diff_html"])
                all_preview_html.append(result["preview_html"])
                all_validation.append(result["validation"])
            except Exception as e:
                error_msg = f"❌ File failed: {Path(pdf_path).name} — {e}"
                all_logs.append(error_msg)
                all_validation.append(error_msg)
    finally:
        loop.close()

    combined_log = "\n".join(all_logs)
    combined_validation = "\n\n".join(all_validation)
    combined_preview = "\n<hr style='margin:2em 0;'/>\n".join(all_preview_html)
    combined_diff = "\n".join(all_diff_html) if all_diff_html else "<p>No diff report generated.</p>"

    # Output file(s)
    if not epub_paths:
        return None, "\n".join(all_logs), "", combined_diff, combined_validation

    if is_batch:
        zip_dir = Path(tempfile.mkdtemp(prefix="epub_batch_"))
        _temp_dirs.append(zip_dir)
        zip_path = zip_dir / "epub_batch.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for ep in epub_paths:
                zf.write(ep, Path(ep).name)
        output_file = str(zip_path)
        combined_log += f"\n\n📦 {len(epub_paths)} EPUBs packaged into ZIP file."
    else:
        output_file = epub_paths[0]

    return output_file, combined_log, combined_preview, combined_diff, combined_validation


def translate_handler(files, chunk_size, api_key, model, source_lang, target_lang, progress=gr.Progress()):
    """Translation handler — translates PDF(s) and builds EPUB in target language."""
    if not files:
        return None, "❌ Please upload a PDF file.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ No valid PDF file found.", "", "", ""

    # Validate API key (translation always needs one)
    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY
    if not api_key:
        return None, "❌ Please enter your OpenRouter API key. Translation requires an API key.", "", "", ""

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

    _cleanup_temp_dirs()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        for i, pdf_path in enumerate(file_paths):
            if is_batch:
                all_logs.append(f"\n{'='*60}\n📚 File {i+1}/{len(file_paths)}: {Path(pdf_path).name}\n{'='*60}")
            try:
                result = loop.run_until_complete(
                    _translate_single(pdf_path, chunk_size,
                                      api_key=api_key, model=model,
                                      source_lang=source_lang, target_lang=target_lang)
                )
                epub_paths.append(result["epub_path"])
                all_logs.append(result["log"])
                if result["diff_html"]:
                    all_diff_html.append(result["diff_html"])
                all_preview_html.append(result["preview_html"])
                all_validation.append(result["validation"])
            except Exception as e:
                error_msg = f"❌ File failed: {Path(pdf_path).name} — {e}"
                all_logs.append(error_msg)
                all_validation.append(error_msg)
    finally:
        loop.close()

    combined_log = "\n".join(all_logs)
    combined_validation = "\n\n".join(all_validation)
    combined_preview = "\n<hr style='margin:2em 0;'/>\n".join(all_preview_html)
    combined_diff = "\n".join(all_diff_html) if all_diff_html else "<p>No comparison report.</p>"

    if not epub_paths:
        return None, combined_log, "", combined_diff, combined_validation

    if is_batch:
        zip_dir = Path(tempfile.mkdtemp(prefix="epub_translate_batch_"))
        _temp_dirs.append(zip_dir)
        zip_path = zip_dir / "translated_batch.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for ep in epub_paths:
                zf.write(ep, Path(ep).name)
        output_file = str(zip_path)
        combined_log += f"\n\n📦 {len(epub_paths)} translated EPUBs packaged into ZIP file."
    else:
        output_file = epub_paths[0]

    return output_file, combined_log, combined_preview, combined_diff, combined_validation


def bilingual_handler(files, chunk_size, api_key, model, source_lang, target_lang, progress=gr.Progress()):
    """Bilingual handler — builds EPUB with each paragraph in both languages."""
    if not files:
        return None, "❌ Please upload a PDF file.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ No valid PDF file found.", "", "", ""

    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY
    if not api_key:
        return None, "❌ Please enter your OpenRouter API key. Bilingual mode requires an API key.", "", "", ""

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

    _cleanup_temp_dirs()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        for i, pdf_path in enumerate(file_paths):
            if is_batch:
                all_logs.append(f"\n{'='*60}\n📚 File {i+1}/{len(file_paths)}: {Path(pdf_path).name}\n{'='*60}")
            try:
                result = loop.run_until_complete(
                    _bilingual_single(pdf_path, chunk_size,
                                      api_key=api_key, model=model,
                                      source_lang=source_lang, target_lang=target_lang)
                )
                epub_paths.append(result["epub_path"])
                all_logs.append(result["log"])
                if result["diff_html"]:
                    all_diff_html.append(result["diff_html"])
                all_preview_html.append(result["preview_html"])
                all_validation.append(result["validation"])
            except Exception as e:
                error_msg = f"❌ File failed: {Path(pdf_path).name} — {e}"
                all_logs.append(error_msg)
                all_validation.append(error_msg)
    finally:
        loop.close()

    combined_log = "\n".join(all_logs)
    combined_validation = "\n\n".join(all_validation)
    combined_preview = "\n<hr style='margin:2em 0;'/>\n".join(all_preview_html)
    combined_diff = "\n".join(all_diff_html) if all_diff_html else "<p>No comparison report.</p>"

    if not epub_paths:
        return None, combined_log, "", combined_diff, combined_validation

    if is_batch:
        zip_dir = Path(tempfile.mkdtemp(prefix="epub_bilingual_batch_"))
        _temp_dirs.append(zip_dir)
        zip_path = zip_dir / "bilingual_batch.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for ep in epub_paths:
                zf.write(ep, Path(ep).name)
        output_file = str(zip_path)
        combined_log += f"\n\n📦 {len(epub_paths)} bilingual EPUBs packaged into ZIP file."
    else:
        output_file = epub_paths[0]

    return output_file, combined_log, combined_preview, combined_diff, combined_validation


# ═══════════════════════════════════════════════════════════════════════════
# Language detection
# ═══════════════════════════════════════════════════════════════════════════

_LANG_MARKERS = {
    "tr": ["bir", "ve", "bu", "için", "olan", "ile", "gibi", "daha", "çok", "üzere"],
    "en": ["the", "and", "that", "this", "with", "from", "have", "been", "which", "their"],
    "de": ["und", "die", "der", "das", "ein", "ist", "nicht", "sich", "auch", "eine"],
    "fr": ["les", "des", "une", "est", "dans", "pour", "sur", "avec", "que", "pas"],
    "es": ["los", "las", "una", "del", "por", "con", "para", "que", "más", "como"],
    "it": ["che", "una", "del", "per", "con", "sono", "della", "anche", "più", "suo"],
    "pt": ["que", "uma", "para", "com", "não", "mais", "como", "dos", "ser", "está"],
    "nl": ["het", "een", "van", "dat", "met", "zijn", "niet", "ook", "naar", "maar"],
    "ru": ["что", "это", "как", "для", "все", "они", "при", "уже", "или", "так"],
    "zh": ["的", "了", "在", "是", "我", "有", "和", "就", "不", "人"],
    "ja": ["の", "に", "は", "を", "た", "が", "で", "て", "と", "し"],
    "ko": ["의", "을", "를", "이", "가", "에", "는", "은", "로", "와"],
    "ar": ["من", "في", "على", "أن", "هذا", "إلى", "التي", "عن", "مع", "ما"],
}


def _detect_language(text: str) -> str:
    """Detect language from text using word frequency markers."""
    words = re.sub(r'\[(?:H[123]|BODY):[^\]]*\]', '', text)
    words = re.sub(r'\[\d+\.?\d*pt[^\]]*\]', '', words)
    words = words.lower().split()
    word_set = set(words)

    scores = {}
    for lang, markers in _LANG_MARKERS.items():
        scores[lang] = sum(1 for m in markers if m in word_set)

    if not scores or max(scores.values()) == 0:
        return "en"
    return max(scores, key=scores.get)


# ═══════════════════════════════════════════════════════════════════════════
# Gradio UI
# ═══════════════════════════════════════════════════════════════════════════

# Popular models available on OpenRouter
MODEL_CHOICES = [
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "anthropic/claude-sonnet-4",
    "anthropic/claude-3.5-haiku",
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "deepseek/deepseek-chat-v3-0324",
    "meta-llama/llama-4-maverick",
]

LANGUAGE_CHOICES = [
    ("Auto-detect", "auto"),
    ("English", "en"),
    ("Türkçe", "tr"),
    ("Deutsch", "de"),
    ("Français", "fr"),
    ("Español", "es"),
    ("Italiano", "it"),
    ("Português", "pt"),
    ("Nederlands", "nl"),
    ("Русский", "ru"),
    ("中文", "zh"),
    ("日本語", "ja"),
    ("한국어", "ko"),
    ("العربية", "ar"),
]


def create_ui():
    with gr.Blocks(
        title="PDF to EPUB Converter & Translator",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            "# 📖 PDF to EPUB — Convert & Translate\n"
            "Convert PDF files to EPUB or translate them into another language.\n"
            "Supports any language. Single or batch processing."
        )

        with gr.Row():
            with gr.Column(scale=1):
                mode_radio = gr.Radio(
                    choices=["📖 Convert", "🌍 Translate", "📚 Bilingual"],
                    value="📖 Convert",
                    label="Mode",
                    info="Bilingual: each paragraph in both languages — great for language learners",
                )

                file_input = gr.File(
                    label="PDF File(s)",
                    file_types=[".pdf"],
                    file_count="multiple",
                    type="filepath",
                )

                with gr.Accordion("⚙️ AI Settings", open=True):
                    api_key_input = gr.Textbox(
                        label="OpenRouter API Key",
                        placeholder="sk-or-v1-...",
                        type="password",
                        info="Get your key at openrouter.ai/keys. Leave blank to use .env file.",
                    )
                    model_dropdown = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value="google/gemini-2.5-flash-lite",
                        label="AI Model",
                        allow_custom_value=True,
                        info="Select a model or type any OpenRouter model ID",
                    )
                    language_dropdown = gr.Dropdown(
                        choices=[label for label, _ in LANGUAGE_CHOICES],
                        value="Auto-detect",
                        label="Document Language",
                        info="Auto-detect works for most languages",
                    )
                    # Translation-specific: target language
                    target_language_dropdown = gr.Dropdown(
                        choices=[label for label, _ in LANGUAGE_CHOICES if _ != "auto"],
                        value="Türkçe",
                        label="Target Language",
                        info="The language to translate the PDF into",
                        visible=False,
                    )

                with gr.Accordion("🔧 Advanced", open=False):
                    chunk_slider = gr.Slider(
                        minimum=3, maximum=20, value=10, step=1,
                        label="Chunk size (pages/chunk)",
                        info="Larger = fewer API calls & lower cost. Smaller = more accurate.",
                    )
                    diff_toggle = gr.Checkbox(
                        label="Generate diff report",
                        value=True,
                        info="Compare original and AI output",
                    )

                action_btn = gr.Button("🚀 Convert", variant="primary", size="lg")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("📦 Output"):
                        output_file = gr.File(label="EPUB / ZIP file")
                        log_output = gr.Textbox(
                            label="Processing log",
                            lines=20,
                            max_lines=40,
                            interactive=False,
                        )

                    with gr.TabItem("👁️ Preview"):
                        preview_html = gr.HTML(label="EPUB Preview")

                    with gr.TabItem("📊 Diff Report"):
                        diff_html = gr.HTML(label="Text Preservation Report")

                    with gr.TabItem("✅ Validation"):
                        validation_output = gr.Textbox(
                            label="EPUB Validation Results",
                            lines=15,
                            interactive=False,
                        )

        # --- Mode toggle: show/hide target language, update button label ---
        def _on_mode_change(mode):
            is_translate = mode in ("🌍 Translate", "📚 Bilingual")
            btn_labels = {
                "📖 Convert": "🚀 Convert",
                "🌍 Translate": "🌍 Translate",
                "📚 Bilingual": "📚 Build Bilingual",
            }
            return (
                gr.update(visible=is_translate),                     # target_language_dropdown
                gr.update(label="Source Language" if is_translate else "Document Language"),  # language_dropdown label
                gr.update(value=btn_labels.get(mode, "🚀 Convert")),  # action_btn label
            )

        mode_radio.change(
            fn=_on_mode_change,
            inputs=[mode_radio],
            outputs=[target_language_dropdown, language_dropdown, action_btn],
        )

        # --- Unified click handler ---
        def _on_action(mode, files, chunk_size, generate_diff, api_key, model,
                       language_label, target_language_label, progress=gr.Progress()):
            # Map language labels to codes
            lang_code = "auto"
            for label, code in LANGUAGE_CHOICES:
                if label == language_label:
                    lang_code = code
                    break

            if mode == "📚 Bilingual":
                target_code = "tr"
                for label, code in LANGUAGE_CHOICES:
                    if label == target_language_label:
                        target_code = code
                        break
                return bilingual_handler(files, chunk_size, api_key, model,
                                         lang_code, target_code, progress)
            elif mode == "🌍 Translate":
                target_code = "tr"
                for label, code in LANGUAGE_CHOICES:
                    if label == target_language_label:
                        target_code = code
                        break
                return translate_handler(files, chunk_size, api_key, model,
                                         lang_code, target_code, progress)
            else:
                return convert_handler(files, chunk_size, generate_diff, api_key,
                                       model, lang_code, progress)

        action_btn.click(
            fn=_on_action,
            inputs=[mode_radio, file_input, chunk_slider, diff_toggle,
                    api_key_input, model_dropdown, language_dropdown, target_language_dropdown],
            outputs=[output_file, log_output, preview_html, diff_html, validation_output],
        )

    return app


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = create_ui()
    port = int(os.environ.get("GRADIO_SERVER_PORT", 7862))
    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        inbrowser=True,
    )
