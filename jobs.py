"""Local, resumable work. Never persist credentials or source paths."""
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
import time
from uuid import uuid4
from html import escape

current = ContextVar("job", default=None)


class Stopped(Exception):
    pass


@dataclass
class Job:
    progress: object
    start: int | None = None
    settings: tuple = ()
    limit: int = 5200
    stopped: Event = field(default_factory=Event)
    root: Path = field(default_factory=lambda: Path.home() / ".epub-converter" / "cache")
    cost: float = 0
    known: bool = True
    splits: int = 0
    active: int = 0

    started: float = field(default_factory=time.monotonic)
    processing: float = field(default_factory=time.monotonic)
    phase: int = 0
    total: int = 0
    done: int = 0
    reused: int = 0
    local: int = 0
    remote: int = 0
    reading: int = 0
    read_total: int = 0
    pages: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    last_response: float | None = None
    invalid: bool = False
    file_number: int = 0

    def note(self, message):
        elapsed = int(time.monotonic() - self.started)
        self.events = [f"{elapsed//60:02}:{elapsed%60:02}　{message}", *self.events[:3]]

    def stage(self, phase, message):
        self.check()
        self.phase = phase
        self.note(message)

    def request(self, page):
        self.pages[page] = time.monotonic()
        self.note(f"Sayfa {page} için API isteği gönderildi.")

    def response(self, page, status):
        self.last_response = time.monotonic()
        self.note(f"Sayfa {page} · API yanıtı {status}")

    def panel(self, final=""):
        now = time.monotonic()
        elapsed = int(now - self.started)
        labels = ["PDF okuma", "Metin işleme", "EPUB oluşturma", "Doğrulama", "Hazır"]
        phase = self.phase
        total, n = (self.total, self.done) if phase else (self.read_total, self.reading)
        percent = int(100*n/max(total,1))
        active = self.pages.copy()
        stage = labels[phase]
        if active and not final:
            stage = "API yanıtı bekleniyor · Sayfa " + ", ".join(map(str, sorted(active)))
        if self.stopped.is_set() and not final:
            stage = "Durduruluyor…"
        steps = "".join(f'<span class="{"past" if i<phase else "now" if i==phase else ""}">'
                        f'{"✓" if i<phase else i+1} {s}</span>' for i,s in enumerate(labels))
        eta = "—"
        if phase == 1 and n > self.reused and n < total and not final:
            eta = f"~{(now-self.processing)*(total-n)/(n-self.reused):.0f} sn"
        price = f"$ {self.cost:.5f}" if self.known else "Bilinmiyor"
        stats = [("Yerel", self.local), ("AI", self.remote), ("Kayıttan", self.reused),
                 ("Etkin istek", self.active), ("Geçen", f"{elapsed//60:02}:{elapsed%60:02}"),
                 ("Kalan işlem", eta), ("API maliyeti", price), ("Bölünen", self.splits)]
        cells = "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k,v in stats)
        delay = int(now-min(active.values())) if active else 0
        warn = f'<div class="slow">En uzun istek {delay} saniyedir yanıt bekliyor.</div>' if delay>=60 else ""
        last = f"Son API yanıtı {int(now-self.last_response)} sn önce" if self.last_response else "API yanıtı yok"
        events = "<br>".join(map(escape, self.events[:3]))
        title = escape(final or stage)
        return f"""<div class="live"><div class="steps">{steps}</div>
        <div class="line"><strong>{title}</strong><b>{n}/{total} sayfa · %{percent} {"metin" if phase else "okuma"}</b></div>
        <progress max="100" value="{percent}"></progress><div class="numbers">{cells}</div>{warn}
        <div class="line"><b>Son işlemler · Dosya {self.file_number}</b><small>{last} · {time.strftime('%H:%M:%S')}</small></div>
        <div class="events">{events}</div></div>"""

    def check(self):
        if self.stopped.is_set():
            raise Stopped("Durduruldu. Tamamlanan parçalar kaydedildi.")

    def begin(self, path, settings):
        self.check()
        digest = sha256(json.dumps(["v1", settings], ensure_ascii=False).encode())
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                digest.update(block)
        self.folder = self.root / digest.hexdigest()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file_number += 1
        self.reading = self.read_total = 0
        self.stage(0, "PDF açılıyor.")
        self.done = self.reused = self.local = self.remote = 0
        self.total = 0
        self.progress(0, desc="PDF okunuyor…")

    def show(self):
        elapsed = time.monotonic() - self.started
        fresh = self.done - self.reused
        eta = f"{elapsed * (self.total-self.done)/fresh:.0f} sn" if fresh else "hesaplanıyor"
        price = f"$ {self.cost:.5f}" if self.known else "bilinmiyor"
        self.progress(self.done / max(1, self.total), desc=(
            f"{self.done}/{self.total} sayfa · Yerel {self.local} · AI {self.remote} · "
            f"Kayıt {self.reused} · Etkin {self.active} · Bölünen {self.splits} · "
            f"Kalan ~{eta} · {price}"))

    def key(self, text):
        return self.folder / (sha256(text.encode()).hexdigest() + ".json")

    def load(self, path):
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None

    def save(self, path, result):
        data = asdict(result)
        tmp = path.with_suffix("." + uuid4().hex + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        os.replace(tmp, path)


def check():
    job = current.get()
    if job:
        job.check()

IDLE = ('<div class="live"><div class="line"><strong>İşlem takibi</strong><small>BEKLEMEDE</small></div>'
        '<div class="steps"><span>1 PDF okuma</span><span>2 Metin işleme</span>'
        '<span>3 EPUB oluşturma</span><span>4 Doğrulama</span><span>5 Hazır</span></div>'
        '<progress max="100" value="0"></progress><div class="numbers">'
        + "".join(f"<div><small>{label}</small><b>—</b></div>" for label in
                  ("Yerel", "AI", "Kayıttan", "Etkin istek", "Geçen", "Kalan işlem", "API maliyeti", "Bölünen"))
        + '</div></div>')
