from pathlib import Path
import sys, hashlib, struct, zlib, plistlib, uuid, tarfile

sys.path.insert(0, "build/dmgtools")
import pycdlib

a = sys.argv[1]
arch = "arm64" if a == "aarch64" else a
d = Path("build")
runtime = d / f"{a}.tar.gz"
vendor = d / f"{a}-vendor.tgz"
with tarfile.open(runtime) as t:
    assert t.extractfile("python/bin/python3").read(8)[4:] == struct.pack(
        "<I", 0x100000C if arch == "arm64" else 0x1000007
    )
with tarfile.open(vendor) as t:
    for name in [
        "launch.py",
        "reader.html",
        "vendor/gradio/__init__.py",
        "vendor/pymupdf/__init__.py",
        "vendor/aiohttp/__init__.py",
    ]:
        assert t.extractfile(name).read(1)
key = hashlib.sha256(runtime.read_bytes() + vendor.read_bytes()).hexdigest()[:20]
script = d / "mac-start"
script.write_text(
    """#!/bin/sh
set -eu
cd "$(dirname "$0")/../Resources"
base="$HOME/Library/Application Support/PDF to EPUB"
mkdir -p "$base"
target="$base/KEY"
if [ ! -d "$target" ]; then
  tmp=$(mktemp -d "$base/setup.XXXXXX")
  tar -xzf python.tgz -C "$tmp"
  tar -xzf app.tgz -C "$tmp"
  mv "$tmp" "$target"
fi
cd "$target"
exec ./python/bin/python3 -I -B launch.py
""".replace("KEY", key),
    encoding="utf8",
    newline="\n",
)
info = d / "Info.plist"
info.write_bytes(
    plistlib.dumps(
        dict(
            CFBundleExecutable="start",
            CFBundleIdentifier="com.matrakx.pdfepub",
            CFBundleName="PDF to EPUB",
            CFBundlePackageType="APPL",
            CFBundleVersion="1",
            CFBundleShortVersionString="1.0.0",
        )
    )
)
i = pycdlib.PyCdlib()
i.new(interchange_level=3, rock_ridge="1.09", vol_ident="PDF_TO_EPUB")
for path, rr in [
    ("/PDF_APP", "PDF to EPUB.app"),
    ("/PDF_APP/CONTENTS", "Contents"),
    ("/PDF_APP/CONTENTS/MACOS", "MacOS"),
    ("/PDF_APP/CONTENTS/RESOURCES", "Resources"),
]:
    i.add_directory(iso_path=path, rr_name=rr)
for f, p, r in [
    (script, "MACOS/START", "start"),
    (info, "INFO.PLIST", "Info.plist"),
    (runtime, "RESOURCES/PYTHON.TGZ", "python.tgz"),
    (vendor, "RESOURCES/APP.TGZ", "app.tgz"),
]:
    i.add_file(
        str(f),
        iso_path="/PDF_APP/CONTENTS/" + p + ";1",
        rr_name=r,
        file_mode=0o100755 if r == "start" else 0o100644,
    )
i.add_symlink(
    symlink_path="/APPLICATIONS.;1",
    rr_symlink_name="Applications",
    rr_path="/Applications",
)
image = d / f"{arch}.iso"
i.write(str(image))
i.close()
raw = image.read_bytes()


def crc(b):
    return zlib.crc32(b)


def check(v):
    return struct.pack(">III", 2, 32, v) + bytes(124)


n = len(raw) // 512
table = (
    struct.pack(">4sIQQQII", b"mish", 1, 0, n, 0, 0x800, 0xFFFFFFFF)
    + bytes(24)
    + check(crc(raw))
)
runs = []
for off in range(0, len(raw), 1048576):
    size = min(len(raw) - off, 1048576)
    runs.append(struct.pack(">IIQQQQ", 1, 0, off // 512, size // 512, off, size))
runs.append(struct.pack(">IIQQQQ", 0xFFFFFFFF, 0, n, 0, len(raw), 0))
table += struct.pack(">I", len(runs)) + b"".join(runs)
xml = plistlib.dumps(
    {
        "resource-fork": {
            "blkx": [
                dict(
                    Attributes="0x0050",
                    CFName="whole disk (unknown partition : 0)",
                    Data=table,
                    ID="-1",
                    Name="whole disk (unknown partition : 0)",
                )
            ]
        }
    }
)
tail = (
    struct.pack(">4sIIIQQQQQII", b"koly", 4, 512, 1, 0, 0, len(raw), 0, 0, 1, 1)
    + uuid.uuid4().bytes
    + check(crc(raw))
)
tail += (
    struct.pack(">QQ", len(raw), len(xml))
    + bytes(120)
    + check(crc(struct.pack(">I", crc(raw))))
    + struct.pack(">IQ", 2, n)
    + bytes(12)
)
assert len(tail) == 512
out = Path("dist", f"PDF-to-EPUB-macOS-{arch}.dmg")
with out.open("wb") as f:
    f.write(raw)
    f.write(xml)
    f.write(tail)
i = pycdlib.PyCdlib()
i.open(str(out))
assert (
    i.get_record(
        rr_path="/PDF to EPUB.app/Contents/MacOS/start"
    ).rock_ridge.get_file_mode()
    & 0o111
)
i.close()
print(out)
