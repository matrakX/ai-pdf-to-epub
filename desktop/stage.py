"""Stage only application sources, licenses and isolated build dependencies."""
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

root = Path("build")
mac = sys.platform == "darwin"
bundle = root / "PDF to EPUB.app" / "Contents"
out = bundle / "Resources" if mac else root / "app"
out.mkdir(parents=True, exist_ok=True)
runtime, = (root / "runtime").glob("cpython-3.11.*-*")
shutil.copytree(runtime, out / "python", symlinks=True)
shutil.copytree(root / "vendor", out / "vendor", symlinks=True)
for item in ("app.py builder.py differ.py extractor.py jobs.py processor.py reader.py "
             "ui_text.py validator.py reader.html locale.js tracking.css LICENSE desktop/launch.py").split():
    shutil.copy2(item, out)
if mac:
    with (bundle / "Info.plist").open("wb") as f:
        plistlib.dump(dict(CFBundleExecutable="start", CFBundleIdentifier="com.matrakx.pdfepub",
                           CFBundleName="PDF to EPUB", CFBundlePackageType="APPL",
                           CFBundleVersion="1", CFBundleShortVersionString="1.0.0"), f)
    launcher = bundle / "MacOS" / "start"
    launcher.parent.mkdir()
    launcher.write_text("""#!/bin/sh
cd "$(dirname "$0")/../Resources" || exit 1
exec ./python/bin/python3 -I -B launch.py
""")
    launcher.chmod(0o755)
exe = out / "python" / ("bin/python3" if mac else "python.exe")
subprocess.run([exe.resolve(), "-I", "-B", out.resolve() / "launch.py", "--smoke"],
               check=True, timeout=150)
