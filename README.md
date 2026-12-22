# PDF to EPUB Converter

[English](README.md) · [Türkçe](README.tr.md) · [Changelog](CHANGELOG.md)

[![Tests](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/tests.yml/badge.svg)](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/tests.yml) [![Desktop](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml/badge.svg)](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml)

Turn text-based PDFs into reflowable EPUB 3 books on your computer. Try five pages, check the text in the built-in reader, then convert the whole book. Basic conversion needs no account or API key.

**[Downloads](https://github.com/matrakX/ai-pdf-to-epub/releases) · [Report a problem](https://github.com/matrakX/ai-pdf-to-epub/issues/new)**

![English workspace with the Harbour Light sample in the EPUB reader](docs/en.png)

## Desktop

Choose the package for your computer from Releases, or use the artifacts from a successful [Desktop build](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml) while signed into GitHub. Extract the ZIP first if you downloaded an artifact.

- **Windows x64** — Run Setup.exe and open PDF to EPUB from Start.
- **Mac** — Check About This Mac. Choose arm64 for Apple silicon or x86_64 for Intel. Open the DMG and drag PDF to EPUB into Applications.

Builds are unsigned. Windows or macOS may block them. Use the source instructions below if you cannot run the installer. Keep the launcher open while converting. Download your files before choosing Quit.

## First book

1. Select **EN** or **TR**. Your browser remembers this preference. Choose the document language separately.
2. Drop a PDF with selectable text. Choose **Convert** and pick a page near the middle for **Test 5 pages**.
3. Check paragraph breaks, split words and missing lines in the reader and comparison tab. The reader counts screens across chapters. Font size and window width change that count.
4. Keep the same file and settings and choose **Approve and process entire book**. Watch progress, then download the EPUB or batch ZIP. You can also open an existing EPUB in the reader.

For Kindle, transfer the EPUB using Send to Kindle. Scans require OCR first. Check complex columns and tables manually. DRM-protected documents are unsupported.

## Run from source

Use Python 3.11. Substitute `python3` for `python` on systems that use that name.

```sh
git clone https://github.com/matrakX/ai-pdf-to-epub.git
cd ai-pdf-to-epub
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**macOS / Linux**

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open [localhost](http://127.0.0.1:7862) if the browser does not open. The source launcher accepts `GRADIO_SERVER_PORT` and `GRADIO_SERVER_NAME`. Keep the default loopback address for personal use.

## Privacy and optional AI

Leave the key blank and unset `OPENROUTER_API_KEY` for local conversion. With a key, conversion can send passages for cleanup. **Translate** and **Bilingual EPUB** send book text to OpenRouter and the selected provider and can incur charges. DeepSeek V4.1 Flash is the default. Check [model pricing](https://openrouter.ai/models) before processing a book. Use Advanced settings or, from source, a private `.env` based on `.env.example`.

Local temporary files and the unencrypted cache in `~/.epub-converter/cache` can contain book text. Retry with the same settings to reuse work. After closing the app you can remove the cache to discard saved progress.

## Development

Run `python -m pytest -q` in the activated environment. See [desktop builds](.github/workflows/desktop.yml) for packaging. Contributions are welcome. Include the OS, steps to reproduce, and a small invented example in bug reports. Keep private books and API keys out of issues.

**Erdoğan Matrak** · [MIT project license](LICENSE). Bundled dependencies retain their own licenses.
