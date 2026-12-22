import ui_text as ui


def test_status_keeps_source_and_includes_translation():
    html = ui.panel("<b>Tamamlandı.</b>")
    assert "<b>Tamamlandı.</b>" in html
    assert "<b>" + ui.english("Tamamlandı.") + "</b>" in html
    assert ui.english("Tamamlandı.") != "Tamamlandı."


def test_reports_escape_both_languages():
    html = ui.report("<script>abc</script> PDF yükleyin.")
    assert "<script>" not in html
    assert html.count("&lt;script&gt;") == 2
    assert "Upload a PDF." in html
