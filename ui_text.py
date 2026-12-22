"""Interface strings only. Never translate book content or provider responses."""
from html import escape
import re

LANGUAGES = {
    "auto": "Auto-detect", "en": "English", "tr": "Turkish", "de": "German",
    "fr": "French", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "nl": "Dutch", "ru": "Russian", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "ar": "Arabic",
}
MODES = {"Dönüştür": "Convert", "Çevir": "Translate", "Çift dilli EPUB": "Bilingual EPUB"}

MESSAGES = {
    "İşlem takibi": "Progress", "BEKLEMEDE": "IDLE", "PDF okuma": "Read PDF",
    "Metin işleme": "Process text", "EPUB oluşturma": "Build EPUB",
    "Doğrulama": "Validation", "Hazır": "Ready", "Yerel": "Local",
    "Kayıttan": "Cached", "Etkin istek": "Active requests", "Geçen": "Elapsed",
    "Kalan işlem": "Est. remaining", "API maliyeti": "API cost", "Bölünen": "Splits",
    "Son işlemler": "Recent activity", "Dosya": "File", "Bilinmiyor": "Unknown",
    "API yanıtı yok": "No API response yet", "Son API yanıtı": "Last API response",
    "API yanıtı bekleniyor": "Waiting for API", "API yanıtı": "API response",
    "için API isteği gönderildi.": "API request sent.", "sn önce": "s ago",
    "En uzun istek": "Longest wait", "saniyedir yanıt bekliyor.": "seconds.",
    "Sayfa": "Page", "sayfa": "pages", "okuma": "read", "metin": "text",
    "PDF açılıyor": "Opening PDF", "EPUB doğrulandı.": "EPUB validated.",
    "Okuyucu hazırlanıyor.": "Preparing reader.", "Doğrulama hatası.": "Validation failed.",
    "EPUB yapısı denetleniyor.": "Checking EPUB structure.",
    "Bölümler ve görseller paketleniyor.": "Packaging chapters and images.",
    "sayfa okundu.": "pages read.", "içerik sayfası işlenecek.": "pages to process.",
    "kayıttan alındı.": "restored from cache.", "Tamamlandı": "Complete",
    "çıktı sınırında bölündü.": "split at the output limit.",
    "Uyarı, işlem kaydını kontrol edin.": "Warning, check the log.",
    "İşlem sürüyor…": "Processing…", "Durduruluyor…": "Stopping…",
    "Etkin işlem yok.": "No active job.", "PDF seçmeniz bekleniyor.": "Choose a PDF to begin.",
    "Durduruldu. Aynı düğmeyle kaldığınız yerden devam edin.": "Stopped. Use the same button to resume.",
    "Durduruldu. Tamamlanan parçalar kaydedildi.": "Stopped. Completed chunks saved.",
    "Önizleme hazır. Tüm kitap için onay bekleniyor.": "Preview ready. Approve to process the full book.",
    "İşlem tamamlanamadı. İşlem kaydını kontrol edin.": "Could not finish. Check the processing log.",
    "PDF seçin.": "Choose a PDF.", "Bu oturumda işlem sürüyor.": "A job is already running.",
    "Önce aynı dosya ve ayarlarla 5 sayfalık testi tamamlayın.": "First run a five-page preview with the same file and settings.",
    "EPUB doğrulama BAŞARILI": "EPUB validation passed", "EPUB doğrulama BAŞARISIZ": "EPUB validation failed",
    "Hatalar": "Errors", "Uyarılar": "Warnings", "Bilgi": "Info", "ZIP içinde": "ZIP contains",
    "dosya": "files", "öğe": "items", "bölüm": "sections", "XHTML dosyaları": "XHTML files",
    "Metin, yazı tipleri, tablolar ve dipnotlar inceleniyor": "Inspecting text, fonts, tables and footnotes",
    "Metin boyutu": "Body font size", "Başlık boyutları": "Heading sizes", "görsel": "images",
    "dipnot": "footnotes", "Yazar": "Author", "Başlık": "Title", "Kapak bulundu": "Cover found",
    "Belge dili": "Document language", "İçindekiler": "Contents", "kayıt": "entries",
    "Metin düzenleniyor": "Formatting text", "Parça": "Chunk", "parça": "chunks",
    "İşlem sonuçları": "Results", "başarılı": "successful", "doğrulandı": "validated",
    "ortalama karakter oranı": "average character ratio", "yerelde işlendi": "processed locally",
    "EPUB oluşturuluyor": "Building EPUB", "EPUB yazıldı": "EPUB saved",
    "EPUB oluşturuldu": "EPUB created", "EPUB doğrulanıyor": "Validating EPUB",
    "Karşılaştırma hazırlanıyor": "Preparing comparison", "Metin korunumu": "Text preservation",
    "Kaynak": "Source", "Çıktı": "Output", "kelime": "words", "Dönüşüm tamamlandı.": "Conversion complete.",
    "Metin çıkarılıyor": "Extracting text", "Kaynak dil": "Source language", "Hedef dil": "Target language",
    "Çeviri yapılıyor.": "Translating.", "Çeviri sonuçları": "Translation results",
    "Çeviri tamamlandı.": "Translation complete.", "Çift dilli kitap hazırlanıyor.": "Preparing bilingual book.",
    "Çift dilli kitap sonuçları": "Bilingual results", "Çift dilli EPUB hazırlanıyor": "Building bilingual EPUB",
    "Çift dilli EPUB tamamlandı.": "Bilingual EPUB complete.", "Token kullanımı": "Token usage",
    "girdi": "input", "çıktı": "output", "önbellekte": "cached", "Sayfalar": "Pages",
    "yapı uyarıları": "structure warnings", "Dosya işlenemedi": "File failed",
    "Çeviri eksik. EPUB oluşturulmadı.": "Incomplete translation. No EPUB exported.",
    "Başlangıç sayfası PDF dışında.": "Start page outside the PDF.",
    "Çeviri için Gelişmiş ayarlar bölümüne OpenRouter anahtarınızı girin.": "Enter your OpenRouter key in Advanced settings to translate.",
    "Çift dilli kitap için Gelişmiş ayarlar bölümüne OpenRouter anahtarınızı girin.": "Enter your OpenRouter key in Advanced settings for bilingual mode.",
    "boş sayfa atlandı.": "blank pages skipped.", "OCR gerekebilir.": "OCR may be required.",
    "sn": "s", "Geçerli PDF bulunamadı.": "No valid PDF found.", "PDF yükleyin.": "Upload a PDF.",
}
_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(MESSAGES, key=len, reverse=True))) + r")(?!\w)")


def english(message):
    return _PATTERN.sub(lambda m: MESSAGES[m[0]], message)


def pair(tr, en):
    return f'<div class="ui-tr">{tr}</div><div class="ui-en">{en}</div>'


def panel(markup):
    return pair(markup, english(markup))


def report(message):
    def block(text):
        return f'<pre class="report">{escape(text)}</pre>'
    return pair(block(message), block(english(message)))
