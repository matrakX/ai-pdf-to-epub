"""Render EPUB spine content locally, without executing book scripts or loading remote assets."""
import base64
from io import BytesIO
from PIL import Image
from html import escape
import json
from pathlib import Path
import posixpath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

TAGS = set("p div section article span h1 h2 h3 h4 h5 h6 blockquote em strong b i u s sup sub small pre code table thead tbody tr td th ul ol li figure figcaption aside br hr".split())


def resolve(base, ref):
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), unquote(urlsplit(ref).path)))


def render_epub(path):
    with ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 200 * 1024**2:
            raise ValueError("EPUB açılmış boyutu 200 MB sınırını aşıyor.")
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        opf = container.find(".//{*}rootfile").get("full-path")
        root = ET.fromstring(archive.read(opf))
        items = {el.get("id"): el for el in root.findall(".//{*}manifest/{*}item")}
        names = set(archive.namelist())
        labels = {}
        for el in items.values():
            if "nav" in el.get("properties", "").split():
                nav = resolve(opf, el.get("href"))
                for a in ET.fromstring(archive.read(nav)).findall(".//{*}nav//{*}a"):
                    labels.setdefault(resolve(nav, a.get("href", "")), "".join(a.itertext()).strip("* "))

        def clean(el, base):
            tag = el.tag.split("}")[-1].lower()
            if tag in {"style", "script", "iframe", "object", "embed"}:
                return ""
            if tag == "img":
                src = resolve(base, el.get("src", ""))
                mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png",
                        ".webp": "webp", ".gif": "gif"}.get(Path(src).suffix.lower())
                if mime and src in names:
                    raw = archive.read(src)
                    with Image.open(BytesIO(raw)) as image:
                        width, height = image.size
                    data = base64.b64encode(raw).decode()
                    return (f'<img width="{width}" height="{height}" loading="lazy" '
                            f'src="data:image/{mime};base64,{data}" alt="">')
                return escape(el.get("alt", ""))
            content = escape(el.text or "") + "".join(
                clean(child, base) + escape(child.tail or "") for child in el)
            if tag in ("hr", "br"):
                return f"<{tag}>"
            return f"<{tag}>{content}</{tag}>" if tag in TAGS else content

        sections = []
        for ref in root.findall(".//{*}spine/{*}itemref"):
            item = items[ref.get("idref")]
            if "nav" in item.get("properties", "").split():
                continue
            src = resolve(opf, item.get("href"))
            doc = ET.fromstring(archive.read(src))
            body = doc.find(".//{*}body")
            if body is None:
                continue
            label = labels.get(src) or doc.findtext(".//{*}title") or f"Bölüm {len(sections)+1}"
            # Prefer sustained prose over scanned front matter or a one-symbol heading.
            paragraphs = ["".join(node.itertext()).strip() for node in body.findall(".//{*}p")]
            prose = any(len(line.split()) >= 32 for line in paragraphs)
            if not any(ch.isalnum() for ch in label):
                label = f"Bölüm {len(sections)+1}"
            sections.append((label, clean(body, src), prose))
        if not any(section[2] for section in sections):
            for index, (title, content, _) in enumerate(sections):
                if title in labels.values() and "<p>" in content:
                    sections[index] = (title, content, True)
                    break
    if not sections:
        raise ValueError("Okunabilir bölüm bulunamadı.")
    template = Path(__file__).with_name("reader.html").read_text(encoding="utf8")
    page = template.replace("BOOK_DATA", json.dumps(sections).replace("<", r"\u003c"))
    return ('<iframe title="EPUB okuyucu" sandbox="allow-scripts" allowfullscreen '
            'style="width:100%;height:clamp(540px,80vh,1050px);border:0;border-radius:12px" '
            f'srcdoc="{escape(page, quote=True)}"></iframe>')
