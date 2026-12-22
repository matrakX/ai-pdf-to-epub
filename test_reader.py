import html
import json
import re
import builder
from reader import render_epub


def test_complete_reader(tmp_path):
    path = tmp_path / "test.epub"
    builder.build_epub("# Bir\n\n" + "Okuma metni. " * 500 + "\n\n# İki\n\nSon satır.", path)
    frame = render_epub(path)
    assert 'sandbox="allow-scripts"' in frame
    page = html.unescape(frame)
    parts = json.loads(re.search(r"const book=(.*?), \$=", page)[1])
    assert len(parts) >= 2
    assert "Son satır." in re.sub("<[^>]+>", "", parts[-1][1])


def test_open_prose_instead_of_symbol(tmp_path):
    path = tmp_path / "front.epub"
    builder.build_epub("# •\n\nÖn sayfa.\n\n# Hikâye\n\n" + "Uzun metin. " * 30, path)
    page = html.unescape(render_epub(path))
    parts = json.loads(re.search(r"const book=(.*?), \$=", page)[1])
    assert next(section[0] for section in parts if section[2]) == "Hikâye"
