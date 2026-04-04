<p align="center">
  <h1 align="center">📖 PDF to EPUB Converter</h1>
  <p align="center">
    <strong>AI-powered PDF to EPUB conversion with professional formatting</strong>
  </p>
  <p align="center">
    <a href="#features">Features</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#usage">Usage</a> •
    <a href="#how-it-works">How It Works</a> •
    <a href="#configuration">Configuration</a> •
    <a href="#supported-languages">Languages</a>
  </p>
</p>

---

Convert PDF books into beautifully formatted EPUB e-books using AI. Works with **any language**, supports custom AI models via [OpenRouter](https://openrouter.ai), and produces Kindle-ready EPUB3 files with semantic markup, popup footnotes, and professional typography.

## Features

- **AI-Powered Formatting** — Uses LLMs to intelligently format extracted text with proper headings, paragraphs, and structure
- **Word Boundary Repair** — AI fixes PDF extraction artifacts: broken words (`"imp ortant"` → `"important"`) and merged words (`"theworld"` → `"the world"`)
- **Any Language** — Auto-detects document language; supports 13+ languages including English, Turkish, German, French, Spanish, Chinese, Japanese, Korean, Arabic, and more
- **Choose Your Model** — Works with any OpenRouter model: Gemini, Claude, GPT-4o, DeepSeek, Llama, and more
- **Smart Extraction** — Font analysis, heading detection, table preservation, footnote detection, image extraction, cover detection
- **EPUB3 Standard** — Semantic markup (`epub:type`), Kindle popup footnotes, professional CSS, TOC generation
- **Batch Processing** — Convert multiple PDFs at once, get a ZIP of EPUBs
- **Quality Assurance** — Content validation (word ratio + sentence checks), structural validation, diff reports
- **Cost Tracking** — Real-time token usage and cost estimation per conversion
- **Web UI** — Clean Gradio interface with live progress, preview, and validation tabs

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/matrak/pdf-to-epub.git
cd pdf-to-epub
pip install -r requirements.txt
```

### 2. Get an API Key

Get a free API key from [OpenRouter](https://openrouter.ai/keys) (comes with free credits).

You can either:
- Enter the key directly in the web UI, or
- Create a `.env` file:

```bash
cp .env.example .env
# Edit .env and add your key
```

### 3. Run

```bash
python app.py
```

Open the URL shown in terminal (default: `http://localhost:7862`).

## Usage

### Web Interface

1. **Upload** one or more PDF files
2. **Enter** your OpenRouter API key (or set it in `.env`)
3. **Select** an AI model (default: Gemini 2.5 Flash Lite — fast & cheap)
4. **Choose** document language (Auto-detect works for most)
5. Click **Convert**

### Tabs

| Tab | Description |
|-----|-------------|
| **📦 Output** | Download EPUB file + view processing log with token/cost info |
| **👁️ Preview** | HTML preview of the converted content |
| **📊 Diff Report** | Word-level comparison between original and processed text |
| **✅ Validation** | EPUB structural validation results |

### Advanced Settings

- **Chunk size** (3-15 pages): Smaller chunks = higher accuracy, more API calls
- **Diff report**: Toggle original vs. processed text comparison

## How It Works

The conversion pipeline has 5 stages:

```
PDF → Extract → AI Format → Normalize → Build EPUB → Validate
```

### 1. Smart Extraction (`extractor.py`)
- Analyzes font sizes across the entire document to determine body text vs. headings
- Detects tables, footnotes (superscript refs + page-bottom text), images
- Identifies headers/footers/page numbers for removal
- Multi-column detection via X-coordinate clustering
- Cross-page hyphenation rejoining

### 2. AI Formatting (`processor.py`)
- **Complexity scoring**: Simple chunks (plain body text) skip AI entirely → direct fallback
- Sends annotated text to AI with a structured prompt containing rules, few-shot examples, and negative examples
- **Word boundary repair**: AI uses language knowledge to fix broken/merged words from PDF extraction
- **Cross-chunk context**: Each chunk receives context from the previous chunk for continuity
- **Content validation**: Word ratio + sentence spot-check ensures no content is lost
- **Auto-retry**: On content loss, retries with explicit warning to the model
- **Context caching**: System prompt cached for cost reduction on subsequent chunks

### 3. Post-Processing (`processor.py`)
- Heading hierarchy normalization (no H1→H3 jumps)
- Orphan markdown marker cleanup
- Table pipe consistency
- Structural validation (residual tags, footnote matching, heading jumps)

### 4. EPUB Building (`builder.py`)
- Professional CSS with drop caps, proper typography
- EPUB3 semantic markup (`epub:type` for chapters, footnotes, etc.)
- Kindle popup footnotes
- Cover image with format detection
- TOC generation from headings or PDF bookmarks
- Image optimization

### 5. Validation (`validator.py`)
- ZIP structure verification
- OPF/metadata validation
- XHTML well-formedness check

## Supported Languages

| Language | Code | Auto-detect |
|----------|------|-------------|
| English | `en` | ✅ |
| Türkçe | `tr` | ✅ |
| Deutsch | `de` | ✅ |
| Français | `fr` | ✅ |
| Español | `es` | ✅ |
| Italiano | `it` | ✅ |
| Português | `pt` | ✅ |
| Nederlands | `nl` | ✅ |
| Русский | `ru` | ✅ |
| 中文 | `zh` | ✅ |
| 日本語 | `ja` | ✅ |
| 한국어 | `ko` | ✅ |
| العربية | `ar` | ✅ |

Other languages work too — select "Auto-detect" or type the ISO 639-1 code.

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENROUTER_API_KEY` | Your OpenRouter API key | (none) |
| `OPENROUTER_MODEL` | Default AI model | `google/gemini-2.5-flash-lite` |
| `GRADIO_SERVER_PORT` | Web UI port | `7862` |

### Recommended Models

| Model | Speed | Quality | Cost |
|-------|-------|---------|------|
| `google/gemini-2.5-flash-lite` | ⚡⚡⚡ | ★★★★ | $0.10/M input |
| `google/gemini-2.5-flash` | ⚡⚡ | ★★★★★ | $0.15/M input |
| `deepseek/deepseek-chat-v3-0324` | ⚡⚡ | ★★★★ | $0.14/M input |
| `anthropic/claude-3.5-haiku` | ⚡⚡ | ★★★★★ | $0.80/M input |
| `openai/gpt-4o-mini` | ⚡⚡ | ★★★★ | $0.15/M input |
| `google/gemini-2.5-pro` | ⚡ | ★★★★★ | $1.25/M input |
| `anthropic/claude-sonnet-4` | ⚡ | ★★★★★ | $3.00/M input |

You can use any model available on [OpenRouter](https://openrouter.ai/models).

## Project Structure

```
pdf-to-epub/
├── app.py           # Gradio web UI and conversion pipeline
├── extractor.py     # PDF text/image/table/footnote extraction
├── processor.py     # AI processing engine with validation
├── builder.py       # EPUB3 builder with professional formatting
├── differ.py        # Word-level diff for quality comparison
├── validator.py     # EPUB structure validation
├── test_fixes.py    # Test suite (21 tests)
├── requirements.txt # Python dependencies
├── .env.example     # Environment variable template
└── LICENSE          # MIT License
```

## Running Tests

```bash
pytest test_fixes.py -v
```

## Limitations

- **Scanned PDFs**: Requires selectable text. Scanned/image-only PDFs are not supported (OCR preprocessing needed).
- **Complex layouts**: Multi-column detection works for simple 2-column layouts. Very complex magazine-style layouts may need manual adjustment.
- **DRM**: Cannot process DRM-protected PDFs.
- **API costs**: Each conversion uses AI tokens. Cost depends on document size and model choice. The UI shows real-time cost tracking.

## Contributing

Contributions are welcome! Please open an issue or pull request.

## Author

**Erdoğan Matrak** — [matrakim@gmail.com](mailto:matrakim@gmail.com)

## License

[MIT License](LICENSE)
