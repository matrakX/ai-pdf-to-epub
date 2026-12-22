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
import jobs
import ui_text as ui
from concurrent.futures import ThreadPoolExecutor
from reader import render_epub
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
from processor import process_chunks, translate_chunks, ProcessingResult, FontStats, cost_summary
from builder import build_epub
from differ import compute_diff, DiffResult
from validator import validate_epub, ValidationResult


# Temp directory tracking for cleanup
_temp_dirs: list[Path] = []


def _cleanup_temp_dirs():
    """Only run on shutdown. Concurrent sessions can still be downloading."""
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
    job = jobs.current.get()
    if job:
        job.begin(pdf_path, job.settings)
        if job.start:
            pdf_name += f"_sample_{job.start}"
    log(f"📄 PDF açılıyor: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Metin, yazı tipleri, tablolar ve dipnotlar inceleniyor...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=1 if job else chunk_size)
    if not extraction.chunks:
        raise ValueError("No readable text or images found in the PDF.")

    log(f"  • {extraction.total_pages} sayfa, {len(extraction.chunks)} parça")
    log(f"  • Metin boyutu: {extraction.font_stats.body_size}pt")
    if extraction.font_stats.heading_sizes:
        log(f"  • Başlık boyutları: {', '.join(f'{s}pt' for s in extraction.font_stats.heading_sizes)}")
    log(f"  • {len(extraction.images)} görsel, {len(extraction.footnotes)} dipnot")
    if extraction.pdf_toc:
        log(f"  • İçindekiler: {len(extraction.pdf_toc)} kayıt")
    log(f"  • Başlık: {extraction.title_guess}")
    log(f"  • Yazar: {extraction.author_guess}")
    if extraction.cover_image:
        log("  • Kapak bulundu ✓")
    if extraction.skipped_pages:
        count = len(extraction.skipped_pages)
        if count <= 10:
            pages_str = ", ".join(str(p) for p in extraction.skipped_pages)
            log(f"  ⚠ {count} boş sayfa atlandı. Sayfalar {pages_str}")
        else:
            log(f"  ⚠ {count} boş sayfa atlandı. OCR gerekebilir.")

    # Auto-detect language from first chunk text
    detected_lang = language
    if language == "auto":
        detected_lang = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Belge dili: {detected_lang}")

    # ── Process with AI ──────────────────────────────────
    log(f"\n🤖 Metin düzenleniyor...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_ai_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Parça {idx + 1} {status}")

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

    log(f"\n📊 İşlem sonuçları: {success_count}/{len(results)} başarılı, "
        f"{validated_count} doğrulandı, ortalama karakter oranı: {avg_ratio:.0%}")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)
    simple_count = sum(1 for r in results if r.complexity == "simple")

    if total_prompt_tokens > 0:
        log(f"💰 Token kullanımı: {total_prompt_tokens:,} girdi + {total_completion_tokens:,} çıktı "
            f"({total_cached_tokens:,} önbellekte){cost_summary(results)}")
    if simple_count > 0:
        log(f"⚡ {simple_count} parça yerelde işlendi")

    for r in results:
        if r.error:
            chunk = extraction.chunks[r.chunk_index]
            log(f"  ⚠ Sayfalar {chunk.page_start}–{chunk.page_end}: {r.error}")
        if r.structural_warnings:
            log(f"  🔍 Parça {r.chunk_index + 1} yapı uyarıları: {'; '.join(r.structural_warnings)}")

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    jobs.check()
    if job:
        job.stage(2, "Bölümler ve görseller paketleniyor.")
    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 EPUB oluşturuluyor...")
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

    if job:
        job.stage(3, "EPUB yapısı denetleniyor.")
    # ── Validate ─────────────────────────────────────────
    log("\n🔎 EPUB doğrulanıyor...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())
    if job:
        job.invalid |= not val_result.is_valid
        job.note("EPUB doğrulandı." if val_result.is_valid else "Doğrulama hatası.")

    # ── Diff report ──────────────────────────────────────
    diff_html = ""
    if generate_diff:
        log("\n📊 Karşılaştırma hazırlanıyor...")
        processed_texts = [r.markdown for r in results]
        diff_result: DiffResult = compute_diff(original_chunks_text, processed_texts)
        diff_html = diff_result.html_report
        log(f"  Metin korunumu: {diff_result.overall_score * 100:.1f}%")
        log(f"  Kaynak: {diff_result.total_words_original:,} kelime → "
            f"Çıktı: {diff_result.total_words_processed:,} kelime")

    # ── Preview data ─────────────────────────────────────
    if job:
        job.stage(3, "Okuyucu hazırlanıyor.")
    preview_html = render_epub(epub_path)

    log(f"\n✅ Dönüşüm tamamlandı.")

    return {
        "epub_path": str(epub_path),
        "log": "\n".join(log_lines),
        "diff_html": diff_html,
        "preview_html": preview_html,
        "validation": val_result.summary(),
    }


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
    job = jobs.current.get()
    if job:
        job.begin(pdf_path, job.settings)
        if job.start:
            pdf_name += f"_sample_{job.start}"
    log(f"📄 PDF açılıyor: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Metin çıkarılıyor...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=1 if job else chunk_size)
    if not extraction.chunks:
        raise ValueError("No readable text or images found in the PDF.")

    log(f"  • {extraction.total_pages} sayfa, {len(extraction.chunks)} parça")
    log(f"  • Metin boyutu: {extraction.font_stats.body_size}pt")
    log(f"  • {len(extraction.images)} görsel, {len(extraction.footnotes)} dipnot")
    if extraction.cover_image:
        log("  • Kapak bulundu ✓")

    # Auto-detect source language
    detected_source = source_lang
    if source_lang == "auto":
        detected_source = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Kaynak dil: {detected_source}")

    log(f"  🎯 Hedef dil: {target_lang}")

    # ── Translate with AI ────────────────────────────────
    log(f"\n🌍 Çeviri yapılıyor. {detected_source} → {target_lang} ({model})...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Parça {idx + 1} {status}")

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
    log(f"\n📊 Çeviri sonuçları: {success_count}/{len(results)} başarılı")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)

    if total_prompt_tokens > 0:
        log(f"💰 Token kullanımı: {total_prompt_tokens:,} girdi + {total_completion_tokens:,} çıktı "
            f"({total_cached_tokens:,} önbellekte){cost_summary(results)}")

    for r in results:
        if r.error:
            chunk = extraction.chunks[r.chunk_index]
            log(f"  ⚠ Sayfalar {chunk.page_start}–{chunk.page_end}: {r.error}")

    if success_count != len(extraction.chunks) or not all(r.validated for r in results):
        raise ValueError("Incomplete translation. No EPUB exported. " + "\n".join(log_lines))

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    jobs.check()
    if job:
        job.stage(2, "Bölümler ve görseller paketleniyor.")
    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 EPUB oluşturuluyor...")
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
    log(f"  ✓ EPUB oluşturuldu: {epub_path.name} ({size_str})")

    if job:
        job.stage(3, "EPUB yapısı denetleniyor.")
    # ── Validate ─────────────────────────────────────────
    log("\n🔎 EPUB doğrulanıyor...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())
    if job:
        job.invalid |= not val_result.is_valid
        job.note("EPUB doğrulandı." if val_result.is_valid else "Doğrulama hatası.")

    # ── Diff (original vs translation) ───────────────────
    log("\n📊 Karşılaştırma hazırlanıyor...")
    diff_result: DiffResult = compute_diff(original_chunks_text, [r.markdown for r in results])
    diff_html = diff_result.html_report

    # ── Preview ──────────────────────────────────────────
    if job:
        job.stage(3, "Okuyucu hazırlanıyor.")
    preview_html = render_epub(epub_path)

    log(f"\n✅ Çeviri tamamlandı.")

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
    job = jobs.current.get()
    if job:
        job.begin(pdf_path, job.settings)
        if job.start:
            pdf_name += f"_sample_{job.start}"
    log(f"📄 PDF açılıyor: {pdf_name}")

    # ── Extract ──────────────────────────────────────────
    log("🔍 Metin çıkarılıyor...")
    extraction: ExtractionResult = extract_pdf(pdf_path, pages_per_chunk=1 if job else chunk_size)
    if not extraction.chunks:
        raise ValueError("No readable text or images found in the PDF.")

    log(f"  • {extraction.total_pages} sayfa, {len(extraction.chunks)} parça")
    log(f"  • Metin boyutu: {extraction.font_stats.body_size}pt")
    log(f"  • {len(extraction.images)} görsel, {len(extraction.footnotes)} dipnot")
    if extraction.cover_image:
        log("  • Kapak bulundu ✓")

    # Auto-detect source language
    detected_source = source_lang
    if source_lang == "auto":
        detected_source = _detect_language(extraction.chunks[0].text if extraction.chunks else "")
        log(f"  🌐 Kaynak dil: {detected_source}")

    log(f"  🎯 Hedef dil: {target_lang}")

    # ── Bilingual translate with AI ──────────────────────
    log(f"\n📚 Çift dilli kitap hazırlanıyor. {detected_source} ↔ {target_lang} ({model})...")
    original_chunks_text = [c.text for c in extraction.chunks]

    def on_progress(done, total, idx, success):
        status = "✓" if success else "⚠"
        log(f"  [{done}/{total}] Parça {idx + 1} {status}")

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
    log(f"\n📊 Çift dilli kitap sonuçları: {success_count}/{len(results)} başarılı")

    # Token/cost summary
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_cached_tokens = sum(r.cached_tokens for r in results)

    if total_prompt_tokens > 0:
        log(f"💰 Token kullanımı: {total_prompt_tokens:,} girdi + {total_completion_tokens:,} çıktı "
            f"({total_cached_tokens:,} önbellekte){cost_summary(results)}")

    for r in results:
        if r.error:
            chunk = extraction.chunks[r.chunk_index]
            log(f"  ⚠ Sayfalar {chunk.page_start}–{chunk.page_end}: {r.error}")

    if success_count != len(extraction.chunks) or not all(r.validated for r in results):
        raise ValueError("Incomplete translation. No EPUB exported. " + "\n".join(log_lines))

    # ── Merge markdown ───────────────────────────────────
    markdown_text = "\n\n".join(r.markdown for r in results)

    jobs.check()
    if job:
        job.stage(2, "Bölümler ve görseller paketleniyor.")
    # ── Build EPUB ───────────────────────────────────────
    log("\n📖 Çift dilli EPUB hazırlanıyor...")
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
    log(f"  ✓ EPUB oluşturuldu: {epub_path.name} ({size_str})")

    if job:
        job.stage(3, "EPUB yapısı denetleniyor.")
    # ── Validate ─────────────────────────────────────────
    log("\n🔎 EPUB doğrulanıyor...")
    val_result: ValidationResult = validate_epub(epub_path)
    log(val_result.summary())
    if job:
        job.invalid |= not val_result.is_valid
        job.note("EPUB doğrulandı." if val_result.is_valid else "Doğrulama hatası.")

    # ── Diff (original vs bilingual) ─────────────────────
    log("\n📊 Karşılaştırma hazırlanıyor...")
    diff_result: DiffResult = compute_diff(original_chunks_text, [r.markdown for r in results])
    diff_html = diff_result.html_report

    # ── Preview ──────────────────────────────────────────
    if job:
        job.stage(3, "Okuyucu hazırlanıyor.")
    preview_html = render_epub(epub_path)

    log(f"\n✅ Çift dilli EPUB tamamlandı.")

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
        return None, "❌ PDF yükleyin.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ Geçerli PDF bulunamadı.", "", "", ""

    # Conversion can also run locally.
    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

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
            except jobs.Stopped as e:
                return None, str(e), "", "", ""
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
        combined_log += f"\n\n📦 {len(epub_paths)} EPUB arşivlendi."
    else:
        output_file = epub_paths[0]

    return output_file, combined_log, combined_preview, combined_diff, combined_validation


def translate_handler(files, chunk_size, api_key, model, source_lang, target_lang, progress=gr.Progress()):
    """Translation handler — translates PDF(s) and builds EPUB in target language."""
    if not files:
        return None, "❌ PDF yükleyin.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ Geçerli PDF bulunamadı.", "", "", ""

    # Conversion can also run locally. (translation always needs one)
    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY
    if not api_key:
        return None, "❌ Çeviri için Gelişmiş ayarlar bölümüne OpenRouter anahtarınızı girin.", "", "", ""

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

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
            except jobs.Stopped as e:
                return None, str(e), "", "", ""
            except Exception as e:
                error_msg = f"❌ File failed: {Path(pdf_path).name} — {e}"
                all_logs.append(error_msg)
                all_validation.append(error_msg)
    finally:
        loop.close()

    combined_log = "\n".join(all_logs)
    combined_validation = "\n\n".join(all_validation)
    combined_preview = "\n<hr style='margin:2em 0;'/>\n".join(all_preview_html)
    combined_diff = "\n".join(all_diff_html) if all_diff_html else "<p>Karşılaştırma raporu yok.</p>"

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
        combined_log += f"\n\n📦 {len(epub_paths)} çevrilmiş EPUB arşivlendi."
    else:
        output_file = epub_paths[0]

    return output_file, combined_log, combined_preview, combined_diff, combined_validation


def bilingual_handler(files, chunk_size, api_key, model, source_lang, target_lang, progress=gr.Progress()):
    """Bilingual handler — builds EPUB with each paragraph in both languages."""
    if not files:
        return None, "❌ PDF yükleyin.", "", "", ""

    if not isinstance(files, list):
        files = [files]

    file_paths = []
    for f in files:
        if hasattr(f, "name"):
            file_paths.append(f.name)
        elif isinstance(f, str):
            file_paths.append(f)

    if not file_paths:
        return None, "❌ Geçerli PDF bulunamadı.", "", "", ""

    api_key = (api_key or "").strip()
    if not api_key:
        from processor import DEFAULT_API_KEY
        api_key = DEFAULT_API_KEY
    if not api_key:
        return None, "❌ Çift dilli kitap için Gelişmiş ayarlar bölümüne OpenRouter anahtarınızı girin.", "", "", ""

    is_batch = len(file_paths) > 1
    all_logs = []
    epub_paths = []
    all_diff_html = []
    all_preview_html = []
    all_validation = []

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
            except jobs.Stopped as e:
                return None, str(e), "", "", ""
            except Exception as e:
                error_msg = f"❌ File failed: {Path(pdf_path).name} — {e}"
                all_logs.append(error_msg)
                all_validation.append(error_msg)
    finally:
        loop.close()

    combined_log = "\n".join(all_logs)
    combined_validation = "\n\n".join(all_validation)
    combined_preview = "\n<hr style='margin:2em 0;'/>\n".join(all_preview_html)
    combined_diff = "\n".join(all_diff_html) if all_diff_html else "<p>Karşılaştırma raporu yok.</p>"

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
        combined_log += f"\n\n📦 {len(epub_paths)} çift dilli EPUB arşivlendi."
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
    "deepseek/deepseek-v4.1-flash",
    "google/gemma-3-27b-it",
    "qwen/qwen3.5-9b",
]

LANGUAGE_CHOICES = [
    ("Otomatik algıla", "auto"),
    ("İngilizce", "en"),
    ("Türkçe", "tr"),
    ("Almanca", "de"),
    ("Fransızca", "fr"),
    ("İspanyolca", "es"),
    ("İtalyanca", "it"),
    ("Portekizce", "pt"),
    ("Felemenkçe", "nl"),
    ("Rusça", "ru"),
    ("Çince", "zh"),
    ("Japonca", "ja"),
    ("Korece", "ko"),
    ("Arapça", "ar"),
]


APP_CSS = Path(__file__).with_name("tracking.css").read_text(encoding="utf8")


def create_ui(initial_epub=None):
    with gr.Blocks(title="PDF → EPUB · Kitap dönüştürme") as app:
        with gr.Row(elem_id="topbar"):
            gr.HTML('<header class="mast"><b>◫　PDF → EPUB</b></header>',
                    js_on_load=Path(__file__).with_name("locale.js").read_text(encoding="utf8"))
            locale = gr.Radio(["TR", "EN"], value="TR", show_label=False, container=False,
                              min_width=114, scale=0, elem_id="locale")
        gr.HTML(ui.pair('<h1 class="headline">Kitap dönüştürme</h1>',
                        '<h1 class="headline">Book conversion</h1>'))
        with gr.Row(elem_id="desk"):
            with gr.Column(scale=1, min_width=0, elem_id="setup"):
                gr.HTML(ui.pair('<h2 class="settings-title">Kaynak ve ayarlar</h2>',
                                '<h2 class="settings-title">Source and settings</h2>'))
                file_input = gr.File(label="PDF seç", file_types=[".pdf"], file_count="multiple",
                                     type="filepath", elem_id="drop", height=116, show_label=False)
                mode_radio = gr.Dropdown(["Dönüştür", "Çevir", "Çift dilli EPUB"],
                                         value="Dönüştür", label="İşlem", filterable=False)
                language_dropdown = gr.Dropdown(
                    choices=[label for label, _ in LANGUAGE_CHOICES],
                    value="Otomatik algıla", label="Belge dili")
                target_language_dropdown = gr.Dropdown(
                    choices=[label for label, code in LANGUAGE_CHOICES if code != "auto"],
                    value="Türkçe", label="Hedef dil", visible=False)
                model_dropdown = gr.Dropdown(choices=MODEL_CHOICES,
                    value=MODEL_CHOICES[0], label="Yapay zekâ modeli",
                    allow_custom_value=True)
                with gr.Accordion("Gelişmiş ayarlar", open=False) as advanced:
                    api_key_input = gr.Textbox(label="OpenRouter API anahtarı",
                        placeholder="sk-or-v1-...", type="password",
                        info="Boş bırakırsanız varsa .env anahtarı kullanılır.")
                    chunk_slider = gr.Slider(minimum=1, maximum=6, value=5, step=1,
                                             label="Parça sınırı · bin karakter")
                    diff_toggle = gr.Checkbox(label="Karşılaştırma raporu", value=True)
                start_page = gr.Number(value=1, minimum=1, precision=0, label="Önizleme başlangıç sayfası")
                action_btn = gr.Button("5 sayfayı dene", variant="primary", elem_id="sample")
                full_btn = gr.Button("Onayla ve tüm kitabı işle", elem_id="whole")
                gr.HTML(ui.pair('<p class="hint">Anahtarsız dönüşüm yereldir. Durdurduğunuz işleme aynı '
                        'ayarlarla devam edebilirsiniz. Gönderilen istekler ücretlendirilebilir.</p>',
                        '<p class="hint">Without an API key, conversion runs locally. Resume with the same '
                        'settings. Requests already sent may incur charges.</p>'))
            with gr.Column(scale=3, min_width=0, elem_id="workspace"):
                with gr.Column(elem_id="monitor", min_width=0):
                    tracker = gr.HTML(value=ui.panel(jobs.IDLE), elem_id="tracking")
                    with gr.Row(elem_id="controls"):
                        status = gr.HTML(ui.panel("PDF seçmeniz bekleniyor."))
                        stop_btn = gr.Button("Durdur", min_width=88, scale=0, elem_id="halt")
                download = gr.DownloadButton(
                    "EPUB indir", value=str(initial_epub) if initial_epub else None,
                    visible=bool(initial_epub), variant="primary", elem_id="download-book")
                with gr.Tabs(selected="reader" if initial_epub else "output", elem_id="views") as views:
                    with gr.TabItem("Çıktı", id="output") as output_tab:
                        output_file = gr.File(label="EPUB / ZIP dosyası", interactive=False, height=100, elem_id="output-file")
                        gr.HTML(ui.pair("<b>İşlem kaydı</b>", "<b>Processing log</b>"))
                        log_output = gr.HTML(ui.pair("Dönüşüm ayrıntıları burada görünecek.",
                                                     "Conversion details will appear here."))
                    with gr.TabItem("Okuyucu", id="reader") as reader_tab:
                        preview_html = gr.HTML(value=render_epub(initial_epub) if initial_epub else
                                               ui.pair("Bir EPUB açın veya dönüşümü tamamlayın.", "Open an EPUB or finish a conversion."))
                        upload = gr.UploadButton("EPUB aç", file_types=[".epub"])
                        upload.upload(render_epub, inputs=upload, outputs=preview_html)
                    with gr.TabItem("Karşılaştırma") as diff_tab:
                        diff_html = gr.HTML(value=ui.pair("Metin karşılaştırması dönüşümden sonra burada görünecek.", "Compare the text here after conversion."))
                    with gr.TabItem("Doğrulama") as validation_tab:
                        validation_output = gr.HTML(ui.pair("EPUB doğrulama sonuçları", "EPUB validation results"))

        def localize(language, mode, source, target):
            en = language == "EN"
            translate = mode != "Dönüştür"

            def label(tr, eng):
                return gr.update(label=eng if en else tr)

            def languages(include_auto):
                return [(ui.LANGUAGES[code] if en else tr, tr)
                        for tr, code in LANGUAGE_CHOICES if include_auto or code != "auto"]

            return (
                gr.update(choices=[(eng if en else tr, tr) for tr, eng in ui.MODES.items()],
                          value=mode, label="Mode" if en else "İşlem"),
                gr.update(choices=languages(True), value=source,
                          label=(("Source language" if translate else "Document language") if en
                                 else ("Kaynak dil" if translate else "Belge dili"))),
                gr.update(choices=languages(False), value=target, visible=translate,
                          label="Target language" if en else "Hedef dil"),
                label("Yapay zekâ modeli", "AI model"), label("Gelişmiş ayarlar", "Advanced settings"),
                gr.update(label="OpenRouter API key" if en else "OpenRouter API anahtarı",
                          info="Leave blank to use the .env key if configured." if en else
                               "Boş bırakırsanız varsa .env anahtarı kullanılır."),
                label("Parça sınırı · bin karakter", "Chunk limit · thousand characters"),
                label("Karşılaştırma raporu", "Comparison report"),
                label("Önizleme başlangıç sayfası", "Preview start page"),
                "Test 5 pages" if en else "5 sayfayı dene",
                "Approve and process entire book" if en else "Onayla ve tüm kitabı işle",
                "Stop" if en else "Durdur",
                label("Çıktı", "Output"), label("Okuyucu", "Reader"),
                label("Karşılaştırma", "Comparison"), label("Doğrulama", "Validation"),
                label("EPUB / ZIP dosyası", "EPUB / ZIP file"),
                gr.update(label="Open EPUB" if en else "EPUB aç"),
                gr.update(label="Download" if en else "İndir"),
            )

        app.load(None, outputs=locale, js="""() => {
            try { return localStorage.getItem('epub.ui') === 'EN' ? 'EN' : 'TR' }
            catch { return 'TR' }
        }""")
        for event in (locale.change, mode_radio.input):
            event(localize, inputs=[locale, mode_radio, language_dropdown, target_language_dropdown],
                  outputs=[mode_radio, language_dropdown, target_language_dropdown, model_dropdown,
                           advanced, api_key_input, chunk_slider, diff_toggle, start_page, action_btn,
                           full_btn, stop_btn, output_tab, reader_tab, diff_tab, validation_tab,
                           output_file, upload, download], queue=False, show_progress="hidden",
                  js="""(...args) => {
                    window.dispatchEvent(new CustomEvent('epub-language', {detail: args[0]}))
                    return args
                  }""")

        def _on_action(mode, files, chunk_size, generate_diff, api_key, model,
                       language_label, target_language_label, progress=gr.Progress()):
            # Map language labels to codes
            lang_code = "auto"
            for label, code in LANGUAGE_CHOICES:
                if label == language_label:
                    lang_code = code
                    break

            if mode == "Çift dilli EPUB":
                target_code = "tr"
                for label, code in LANGUAGE_CHOICES:
                    if label == target_language_label:
                        target_code = code
                        break
                return bilingual_handler(files, chunk_size, api_key, model,
                                         lang_code, target_code, progress)
            elif mode == "Çevir":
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

        running = {}
        approved = gr.State("")
        inputs = [mode_radio, file_input, chunk_slider, diff_toggle, api_key_input,
                  model_dropdown, language_dropdown, target_language_dropdown,
                  start_page, approved, locale]
        outputs = [output_file, log_output, preview_html, diff_html, validation_output,
                   status, approved, tracker, download, views]

        def bind(full):
            def run(mode, files, size, diff, key, model, lang, target, start, previous, language,
                    request: gr.Request, progress=gr.Progress()):
                import hashlib
                from processor import DEFAULT_API_KEY
                if not files:
                    raise gr.Error(ui.english("PDF seçin.") if language == "EN" else "PDF seçin.")
                session = request.session_hash
                settings = (mode, model, lang, target, bool((key or "").strip() or DEFAULT_API_KEY), size)
                signature = hashlib.sha256(repr((files, settings, start)).encode()).hexdigest()
                if full and signature != previous:
                    raise gr.Error(ui.english("Önce aynı dosya ve ayarlarla 5 sayfalık testi tamamlayın.") if language == "EN" else "Önce aynı dosya ve ayarlarla 5 sayfalık testi tamamlayın.")
                job = jobs.Job(lambda *a, **kw: None)
                job.start = None if full else int(start)
                job.settings = settings
                job.limit = min(5200, int(size) * 1000)
                if running.setdefault(session, job) is not job:
                    raise gr.Error(ui.english("Bu oturumda işlem sürüyor.") if language == "EN" else "Bu oturumda işlem sürüyor.")
                def work():
                    token = jobs.current.set(job)
                    try:
                        return _on_action(mode, files, size, diff, key, model, lang, target, job.progress)
                    finally:
                        jobs.current.reset(token)

                try:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(work)
                        try:
                            while not future.done():
                                yield (*[gr.skip() for _ in range(5)], ui.panel("İşlem sürüyor…"), previous, ui.panel(job.panel()), gr.update(visible=False), gr.skip())
                                try:
                                    future.result(timeout=.65)
                                except TimeoutError:
                                    pass
                            result = future.result()
                        finally:
                            if not future.done():
                                job.stopped.set()
                    ok = bool(result[0]) and "File failed:" not in result[1] and not job.invalid
                    if job.stopped.is_set():
                        message = "Durduruldu. Aynı düğmeyle kaldığınız yerden devam edin."
                    elif ok:
                        job.phase = 4
                        message = "Tamamlandı." if full else "Önizleme hazır. Tüm kitap için onay bekleniyor."
                    else:
                        message = "İşlem tamamlanamadı. İşlem kaydını kontrol edin."
                    job.note(message)
                    result = tuple(s.replace("File failed:", "Dosya işlenemedi:").replace(
                        "Incomplete translation. No EPUB exported.", "Çeviri eksik. EPUB oluşturulmadı.")
                        if i in (1, 4) and isinstance(s, str) else s for i, s in enumerate(result))
                    path = result[0]
                    label = "ZIP indir" if path and str(path).lower().endswith(".zip") else "EPUB indir"
                    if language == "EN":
                        label = "Download ZIP" if label.startswith("ZIP") else "Download EPUB"
                    yield (result[0], ui.report(result[1]), result[2], result[3], ui.report(result[4]),
                           ui.panel(message), signature if ok and not full else previous, ui.panel(job.panel(message)),
                           gr.update(value=path, visible=bool(path), label=label),
                           gr.update(selected="reader" if path and result[2] else "output"))
                finally:
                    running.pop(session, None)
            return run

        def stop(request: gr.Request):
            job = running.get(request.session_hash)
            if job:
                job.stopped.set()
                return ui.panel("Durduruluyor…")
            return ui.panel("Etkin işlem yok.")

        for button, full in [(action_btn, False), (full_btn, True)]:
            button.click(bind(full), inputs=inputs, outputs=outputs, concurrency_limit=4, show_progress="hidden")
        stop_btn.click(stop, outputs=status, queue=False)

    return app


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = create_ui()
    port = int(os.environ.get("GRADIO_SERVER_PORT", 7862))
    app.launch(
        css=APP_CSS,
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=port,
        share=False,
        inbrowser=True,
    )
