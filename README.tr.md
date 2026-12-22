# PDF’den EPUB’a

[English](README.md) · [Türkçe](README.tr.md) · [Changelog](CHANGELOG.md)

[![Tests](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/tests.yml/badge.svg)](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/tests.yml) [![Desktop](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml/badge.svg)](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml)

Metni seçilebilen PDF’leri bilgisayarında EPUB 3’e dönüştür. Önce beş sayfayı dene, okuyucuda kontrol et ve ardından kitabın tamamını işle. Temel dönüşüm için hesap veya API anahtarı gerekmez.

**[İndir](https://github.com/matrakX/ai-pdf-to-epub/releases) · [Sorun bildir](https://github.com/matrakX/ai-pdf-to-epub/issues/new)**

![Türkçe arayüz ve örnek kitap](docs/tr.png)

## Kurulum

Sürümler sayfasından bilgisayarına uygun dosyayı seç. GitHub’a giriş yaptıysan başarılı bir [Desktop derlemesinin](https://github.com/matrakX/ai-pdf-to-epub/actions/workflows/desktop.yml) Artifacts bölümünden de indirebilirsin. ZIP indirdiysen önce arşivi aç.

- **Windows x64** — Setup.exe dosyasını çalıştır. Başlat menüsünden PDF to EPUB’ı aç.
- **Mac** — Bu Mac Hakkında bölümünde işlemciyi kontrol et. Apple Silicon için arm64, Intel için x86_64 seç. DMG dosyasını açıp uygulamayı Applications klasörüne sürükle.

Paketler imzasızdır. İşletim sistemi açılışı engellerse aşağıdaki kaynak kod kurulumu kullanılabilir. Dönüşüm boyunca başlatıcı penceresini açık tut. Kapatmadan önce çıktıyı indir.

## İlk kitap

1. **TR** veya **EN** seç. Tarayıcı tercihini hatırlar. Belge dilini ayrıca belirle.
2. PDF’yi bırak, **Dönüştür** seçeneğinde kitabın ortasından bir başlangıç sayfası belirle ve **5 sayfayı dene** düğmesine bas.
3. Okuyucuda ve karşılaştırma sekmesinde kelime aralarını ve eksik satırları kontrol et. Okuyucu sayfa sayısını tüm bölümlerin ekrana sığmasına göre hesaplar. Yazı boyutu ve pencere genişliği bu sayıyı değiştirir.
4. Dosya ve ayarları koruyarak **Onayla ve tüm kitabı işle** düğmesine bas. İşlemi canlı izle. EPUB’ı veya toplu işlem ZIP’ini indir. Mevcut bir EPUB’ı da okuyucuda açabilirsin.

Kindle’a aktarmak için Send to Kindle kullanılabilir. Taranmış sayfalarda önce OCR gerekir. Karmaşık sütun ve tabloları ayrıca kontrol et. DRM korumalı dosyalar desteklenmez.

## Kaynak koddan çalıştırma

Python 3.11 kullan. Gerekirse ilk komutlarda `python` yerine `python3` yaz.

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

Tarayıcı açılmazsa [yerel uygulamaya git](http://127.0.0.1:7862). Bağlantı noktası `GRADIO_SERVER_PORT` ile değiştirilebilir.

## Gizlilik ve isteğe bağlı yapay zekâ

Yerel dönüşüm için hem anahtar alanını hem de `OPENROUTER_API_KEY` değerini boş bırak. Anahtar girildiğinde bazı metinler düzeltme için gönderilebilir. Çeviri ve çift dilli kitap işlemleri metni OpenRouter’a ve seçili sağlayıcıya gönderir, ücret doğurabilir. Varsayılan model DeepSeek V4.1 Flash. [Fiyatları kontrol et](https://openrouter.ai/models). Anahtarı gelişmiş ayarlardan veya kaynak kurulumunda özel `.env` dosyasından tanımla.

Geçici dosyalar ve `~/.epub-converter/cache` altındaki şifresiz önbellek kitap metni içerebilir. Aynı ayarlarla tekrar başlatarak kayıtları kullanabilirsin. Kayıtları silmek için uygulamayı kapattıktan sonra önbelleği kaldır.

Sanal ortamda testler için `python -m pytest -q` çalıştır. Hata bildirirken özel kitap veya anahtar paylaşmadan küçük bir örnek ve işletim sistemi bilgisi ekle.

**Erdoğan Matrak** · [MIT proje lisansı](LICENSE). Bağımlılıkların kendi lisansları geçerlidir.
