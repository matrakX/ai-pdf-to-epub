import sys, tarfile
from pathlib import Path

a = sys.argv[1]
with tarfile.open(f"build/{a}-vendor.tgz", "w:gz", compresslevel=2) as t:
    for f in Path("build", a).rglob("*"):
        if f.is_file() and f.name != ".lock" and f.suffix != ".pyc":
            t.add(f, arcname="vendor/" + f.relative_to(Path("build", a)).as_posix())
    for name in "app.py builder.py differ.py extractor.py jobs.py processor.py reader.py ui_text.py validator.py reader.html locale.js tracking.css LICENSE desktop/launch.py".split():
        t.add(name, arcname=Path(name).name)
