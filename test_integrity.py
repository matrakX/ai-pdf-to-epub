import asyncio
import io
import zipfile
from xml.etree import ElementTree

import fitz
from PIL import Image
import builder
import extractor
import processor


def test_pdf_to_chapters(tmp_path):
    path = tmp_path / "book.pdf"
    with fitz.open() as doc:
        for text in ["Eve dönüş", "Son.", "oyuncak larla", ""]:
            page = doc.new_page()
            if text:
                page.insert_text((80, 200), text)
        doc[-1].insert_image(fitz.Rect(80, 100, 200, 220),
                             stream=png())
        doc.save(path)
    result = extractor.extract_pdf(path, 1)
    assert len(result.chunks) == 4
    assert "Son." in result.chunks[1].text
    assert "oyuncaklarla" in result.chunks[2].text
    assert "[IMAGE:" in result.chunks[3].text
    for text in ("# Eve dönüş", "Son.", "[IMAGE:x.png]"):
        assert not builder._is_chapter_empty(text)


def png():
    buf = io.BytesIO()
    Image.new("RGB", (90, 90), "red").save(buf, "PNG")
    return buf.getvalue()


def test_boundaries_and_fallback():
    source = "[H1:16pt] Başlık\n[BODY:11pt] uzaklaşı yor, oyuncak larla, bir de her şey kar a"
    clean = processor._fallback_clean(source)
    assert clean == "# Başlık\n\nuzaklaşıyor, oyuncaklarla, bir de her şey kar a"
    assert not any(processor._validate_output(source, clean[:-6])[:2])
    assert not any(processor._validate_output("[IMAGE:x.png]", "")[:2])
    assert processor._validate_output(source, clean)[0]


def test_real_turkish_pdf_and_epub(tmp_path):
    path = tmp_path / "turkish.pdf"
    with fitz.open() as doc:
        for line in ("Tren uzaklaşı yor.", "Çocuk oyuncak", "larla oynuyor."):
            page = doc.new_page()
            page.insert_font(fontname="review", fontbuffer=fitz.Font("helv").buffer)
            page.insert_text((80, 200), line, fontname="review")
        doc.save(path)
    chunks = extractor.extract_pdf(path, 1).chunks
    md = "\n\n".join(processor._fallback_clean(c.text) for c in chunks)
    assert "uzaklaşıyor" in md and "oyuncaklarla" in md
    epub = tmp_path / "book.epub"
    builder.build_epub(md, epub, title="Test", author="Test", language="tr")
    with zipfile.ZipFile(epub) as z:
        body = z.read("EPUB/chapter_000.xhtml").decode()
        assert "uzaklaşıyor" in body and "oyuncaklarla" in body


def test_toc_and_image_bytes(tmp_path):
    md = "Önsöz\n\n# Bir\n\n[IMAGE:x.png]\n\n# İki\n\nSon."
    toc = [(1, "Bir", 2), (1, "İki", 3)]
    parts = builder._split_by_pdf_toc(md, toc, 3, 1)
    assert len(parts) == 3 and "İki" not in parts[1][1]
    assert parts[-1][1].endswith("Son.")
    buf = io.BytesIO()
    Image.effect_noise((256, 256), 100).convert("RGB").save(buf, "PNG")
    out = tmp_path / "images.epub"
    builder.build_epub(md, out, pdf_toc=toc, images={"x.png": buf.getvalue()})
    with zipfile.ZipFile(out) as z:
        name = "images/figure_0000.jpg"
        assert z.read("EPUB/" + name).startswith(b"\xff\xd8")
        assert name in z.read("EPUB/chapter_001.xhtml").decode()
        assert 'media-type="image/jpeg"' in z.read("EPUB/content.opf").decode()
        chapter = ElementTree.fromstring(z.read("EPUB/chapter_002.xhtml"))
        assert "Son." in "".join(chapter.itertext())


class Reply:
    status = 200

    def __init__(self, text):
        self.text = text
        self.calls = 0

    def post(self, *args, **kwargs):
        self.calls += 1
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return {"choices": [{"message": {"content": self.text}}],
                "usage": {"cost": .02, "prompt_tokens": 15}}


def test_translation_retries_and_cost():
    chunk = extractor.Chunk(0, "--- Sayfa 1 ---\n" + "\n".join(
        f"[BODY:11pt] Paragraph number {i}." for i in range(4)), 1, 1)
    good = Reply("\n\n".join(f"> Paragraph number {i}.\n\nParagraf {i}." for i in range(4)))
    bad = Reply("Just one paragraph. " * 10)
    for session, bilingual in [(good, True), (bad, False)]:
        result = asyncio.run(processor._call_openrouter_translate(
            session, chunk, asyncio.Semaphore(1), "", bilingual=bilingual))
        assert result.validated == result.success == bilingual
        assert session.calls == (1 if bilingual else processor.MAX_RETRIES)
        assert result.cost_usd == .02 * session.calls
    assert processor._calculate_cost(100, 20, 0, "other") is None
    assert processor.cost_summary([processor.ProcessingResult(0, "", True, cost_usd=None)]) == ""


def test_parallel_outputs_and_incomplete_translation(tmp_path, monkeypatch):
    import app
    path = tmp_path / "short.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((100, 200), "One paragraph.")
        doc.save(path)
    async def incomplete(*args, **kwargs):
        return [processor.ProcessingResult(0, "Original", False, error="missing paragraph")]
    monkeypatch.setattr(app, "translate_chunks", incomplete)
    monkeypatch.setattr(app, "_temp_dirs", [])
    async def converted(*args, **kwargs):
        return [processor.ProcessingResult(0, "One paragraph.", True, prompt_tokens=5, cost_usd=None)]
    monkeypatch.setattr(app, "process_chunks", converted)
    first = app.convert_handler([str(path)], 1, False, "fake", "test", "en", lambda *a, **k: None)
    assert first[0], first[1]
    failed = app.translate_handler([str(path)], 1, "fake", "test", "en", "tr", lambda *a, **k: None)
    assert not failed[0] and "Incomplete translation" in failed[1]
    assert zipfile.is_zipfile(first[0])
    app._cleanup_temp_dirs()


def test_missing_paragraph_falls_back_even_with_high_ratio():
    text = "This long paragraph must be kept entirely. " * 5
    chunk = extractor.Chunk(0, "[BODY:11pt] " + text + "\n[BODY:11pt] Son.", 2, 3)
    reply = Reply(text)
    result = asyncio.run(processor._call_openrouter(reply, chunk, asyncio.Semaphore(1), ""))
    assert reply.calls == 2
    assert not result.success and result.markdown.endswith("Son.")
    assert result.cost_usd == .04
    assert not processor._validate_output("oyuncaklarla", "oyuncak larla")[0]


def test_block_breaks_protected_words_and_drawing(tmp_path):
    assert not processor._validate_output("bir de her şey", "birde herşey")[0]
    path = tmp_path / "drawing.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((90, 120), "oyuncak")
        page.insert_text((90, 180), "larla oynuyor.")
        doc.new_page()
        page = doc.new_page()
        page.draw_rect(fitz.Rect(110, 150, 250, 260), fill=(0, 0, 1))
        doc.save(path)
    result = extractor.extract_pdf(path, 1)
    assert "oyuncaklarla" in result.chunks[0].text
    assert result.skipped_pages == [2]
    assert result.chunks[1].page_start == 3
    assert "[IMAGE:page_0003.png]" in result.chunks[1].text


def test_translation_handlers_create_readable_epubs(tmp_path, monkeypatch):
    import app
    path = tmp_path / "book.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((100, 200), "A small book.")
        doc.save(path)
    monkeypatch.setattr(app, "_temp_dirs", [])
    for handler, reply in [(app.translate_handler, "Küçük bir kitap."),
                           (app.bilingual_handler, "> A small book.\n\nKüçük bir kitap.")]:
        session = Reply(reply)
        monkeypatch.setattr(processor.aiohttp, "ClientSession", lambda: session)
        response = handler([str(path)], 1, "fake", "test", "en", "tr", lambda *a, **kw: None)
        assert response[0], response[1]
        assert session.calls == 1
        assert "$0.0200" in response[1]
        with zipfile.ZipFile(response[0]) as z:
            chapter = ElementTree.fromstring(z.read("EPUB/chapter_000.xhtml"))
            body = "".join(chapter.itertext())
            assert "Küçük bir kitap." in body
            assert ("A small book." in body) == (handler == app.bilingual_handler)
    app._cleanup_temp_dirs()
