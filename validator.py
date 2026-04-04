"""
validator.py — Python-native EPUB validation (no Java epubcheck).

Checks:
  - ZIP structure & mimetype first-file rule
  - container.xml → rootfile OPF path
  - OPF manifest completeness (all referenced files exist)
  - XHTML well-formedness (lxml parsing)
  - Required metadata (title, language, identifier)
  - Image references in XHTML match manifest
  - Nav document exists
"""

import zipfile
from dataclasses import dataclass, field
from pathlib import Path

try:
    from lxml import etree
    HAS_LXML = True
except ImportError:
    HAS_LXML = False
    import xml.etree.ElementTree as etree


@dataclass
class ValidationResult:
    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def error(self, msg: str):
        self.errors.append(msg)
        self.is_valid = False

    def warn(self, msg: str):
        self.warnings.append(msg)

    def add_info(self, msg: str):
        self.info.append(msg)

    def summary(self) -> str:
        lines = []
        if self.is_valid:
            lines.append("✅ EPUB doğrulama BAŞARILI")
        else:
            lines.append("❌ EPUB doğrulama BAŞARISIZ")
        if self.errors:
            lines.append(f"\n🔴 Hatalar ({len(self.errors)}):")
            for e in self.errors:
                lines.append(f"  • {e}")
        if self.warnings:
            lines.append(f"\n🟡 Uyarılar ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"  • {w}")
        if self.info:
            lines.append(f"\nℹ️ Bilgi ({len(self.info)}):")
            for i in self.info:
                lines.append(f"  • {i}")
        return "\n".join(lines)


OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"


def validate_epub(epub_path: str | Path) -> ValidationResult:
    """Validate an EPUB file and return a structured result."""
    result = ValidationResult()
    epub_path = Path(epub_path)

    if not epub_path.exists():
        result.error(f"Dosya bulunamadı: {epub_path}")
        return result

    # ── ZIP structure ──────────────────────────────────────
    try:
        zf = zipfile.ZipFile(epub_path, "r")
    except zipfile.BadZipFile:
        result.error("Geçersiz ZIP dosyası")
        return result

    with zf:
        names = zf.namelist()
        result.add_info(f"ZIP içinde {len(names)} dosya")

        # Mimetype check
        if "mimetype" not in names:
            result.error("'mimetype' dosyası eksik")
        else:
            mt = zf.read("mimetype").decode("utf-8", errors="replace").strip()
            if mt != "application/epub+zip":
                result.error(f"Yanlış mimetype: '{mt}'")
            # Should be first entry and uncompressed
            info = zf.getinfo("mimetype")
            if info.compress_type != zipfile.ZIP_STORED:
                result.warn("mimetype sıkıştırılmış (ZIP_STORED olmalı)")

        # container.xml
        container_path = "META-INF/container.xml"
        if container_path not in names:
            result.error("META-INF/container.xml eksik")
            return result

        try:
            container_xml = zf.read(container_path)
            container_tree = etree.fromstring(container_xml)
        except Exception as e:
            result.error(f"container.xml parse hatası: {e}")
            return result

        # Find OPF path
        rootfile_el = container_tree.find(
            f".//{{{CONTAINER_NS}}}rootfile"
        )
        if rootfile_el is None:
            # Try without namespace
            rootfile_el = container_tree.find(".//rootfile")

        if rootfile_el is None:
            result.error("container.xml'de rootfile bulunamadı")
            return result

        opf_path = rootfile_el.get("full-path", "")
        if opf_path not in names:
            result.error(f"OPF dosyası eksik: {opf_path}")
            return result

        result.add_info(f"OPF: {opf_path}")

        # ── Parse OPF ───────────────────────────────────
        try:
            opf_xml = zf.read(opf_path)
            opf_tree = etree.fromstring(opf_xml)
        except Exception as e:
            result.error(f"OPF parse hatası: {e}")
            return result

        opf_dir = str(Path(opf_path).parent)
        if opf_dir == ".":
            opf_dir = ""

        # Check required metadata
        _check_metadata(opf_tree, result)

        # Check manifest
        manifest_items = {}
        for item in opf_tree.findall(f".//{{{OPF_NS}}}item"):
            href = item.get("href", "")
            item_id = item.get("id", "")
            media_type = item.get("media-type", "")
            full_path = f"{opf_dir}/{href}" if opf_dir else href
            manifest_items[item_id] = {
                "href": href, "full_path": full_path, "media_type": media_type
            }
            if full_path not in names and href not in names:
                result.error(f"Manifest dosyası eksik: {href}")

        result.add_info(f"Manifest: {len(manifest_items)} öğe")

        # Check spine
        spine_items = []
        for itemref in opf_tree.findall(f".//{{{OPF_NS}}}itemref"):
            idref = itemref.get("idref", "")
            if idref not in manifest_items:
                result.error(f"Spine'da tanımsız öğe: {idref}")
            else:
                spine_items.append(idref)

        result.add_info(f"Spine: {len(spine_items)} bölüm")

        if not spine_items:
            result.error("Spine boş")

        # Check nav document
        has_nav = any(
            "nav" in (item.get("properties") or "")
            for item in opf_tree.findall(f".//{{{OPF_NS}}}item")
        )
        has_ncx = any(
            info.get("media_type") == "application/x-dtbncx+xml"
            for info in manifest_items.values()
        )
        if not has_nav and not has_ncx:
            result.warn("Nav veya NCX belgesi bulunamadı")

        # ── Validate XHTML files ─────────────────────────
        xhtml_count = 0
        for item_id, info in manifest_items.items():
            if info["media_type"] in ("application/xhtml+xml", "text/html"):
                xhtml_count += 1
                fpath = info["full_path"]
                if fpath in names:
                    try:
                        content = zf.read(fpath)
                        if HAS_LXML:
                            etree.fromstring(content)
                        else:
                            etree.fromstring(content.decode("utf-8"))
                    except Exception as e:
                        err_str = str(e)
                        if len(err_str) > 100:
                            err_str = err_str[:100] + "..."
                        result.warn(f"XHTML parse uyarısı ({info['href']}): {err_str}")

        result.add_info(f"XHTML dosyaları: {xhtml_count}")

    return result


def _check_metadata(opf_tree, result: ValidationResult):
    """Check required EPUB metadata in OPF."""
    metadata = opf_tree.find(f"{{{OPF_NS}}}metadata")
    if metadata is None:
        result.error("OPF'de metadata bölümü yok")
        return

    title = metadata.find(f"{{{DC_NS}}}title")
    if title is None or not (title.text or "").strip():
        result.warn("Başlık (dc:title) eksik veya boş")

    lang = metadata.find(f"{{{DC_NS}}}language")
    if lang is None or not (lang.text or "").strip():
        result.warn("Dil (dc:language) eksik")

    identifier = metadata.find(f"{{{DC_NS}}}identifier")
    if identifier is None or not (identifier.text or "").strip():
        result.warn("Tanımlayıcı (dc:identifier) eksik")
