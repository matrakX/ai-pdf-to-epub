import asyncio
import pytest
import jobs
import processor as p
from extractor import Chunk


def test_limits():
    flash = "deepseek/deepseek-v4.1-flash"
    opts = p._budget("x" * 1000, flash, "convert")
    assert opts["reasoning"] == {"enabled": False}
    assert opts["max_tokens"] < p._budget("x" * 1000, flash, "bilingual")["max_tokens"]
    assert "reasoning" not in p._budget("abc", "another", "convert")


def test_cut_once_and_skip_clean():
    calls = []
    async def call(chunk):
        calls.append(chunk.text)
        return p.ProcessingResult(chunk.index, chunk.text, False, error="Truncated model response")
    async def run():
        chunks = [Chunk(0, "[BODY:11pt] Clean sentence.\n[BODY:11pt] bozuk � metin. Son cümle.", 1, 1)]
        result = await p._run_pages(chunks, call, "convert", None)
        assert not result[0].success
        assert len(calls) == len(set(calls)) == 3
        assert all("Clean" not in t for t in calls)
    asyncio.run(run())


def test_resume_and_stop(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"document")
    calls = []
    async def call(chunk):
        calls.append(chunk.index)
        return p.ProcessingResult(chunk.index, "ok", True, validated=True, cost_usd=.1)
    async def run():
        job = jobs.Job(lambda *a, **kw: None, root=tmp_path)
        token = jobs.current.set(job)
        try:
            chunks = [Chunk(i, str(i), i+1, i+1) for i in range(6)]
            job.begin(path, ("one",))
            def stop(*args):
                job.stopped.set()
            with pytest.raises(jobs.Stopped):
                await p._run_pages(chunks, call, "translate", stop)
            assert len(calls) == 2
            job.stopped.clear()
            job.begin(path, ("one",))
            results = await p._run_pages(chunks, call, "translate", None)
            assert len(calls) == 6 and job.reused == 2
            assert results[0].cost_usd == 0
            job.begin(path, ("two",))
            await p._run_pages(chunks, call, "translate", None)
            assert len(calls) == 12
        finally:
            jobs.current.reset(token)
    asyncio.run(run())


def test_tracking(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"document")
    job = jobs.Job(lambda *a, **kw: None, root=tmp_path)
    job.begin(path, ())
    job.read_total, job.reading = 5, 2
    assert "2/5" in job.panel()
    job.stage(1, "Metin")
    job.total = 5
    job.request(121)
    job.pages[121] -= 65
    assert "65 saniye" in job.panel() and "Sayfa 121" in job.panel()
    job.response(121, 200)
    job.pages.clear()
    job.known = False
    job.stage(2, "Paketleme")
    assert "Son API yanıtı" in job.panel() and "Bilinmiyor" in job.panel()
    assert "En uzun istek" not in job.panel()
    job.stopped.set()
    assert "Durduruluyor" in job.panel()


def test_default_and_economy_presets():
    import app
    assert app.MODEL_CHOICES[0] == "deepseek/deepseek-v4.1-flash"
    assert app.MODEL_CHOICES[1:] == ["google/gemma-3-27b-it", "qwen/qwen3.5-9b"]
    assert "google/gemini-2.5-flash-lite" not in app.MODEL_CHOICES
