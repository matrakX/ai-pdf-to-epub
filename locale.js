// Send only the interface locale to the sandboxed EPUB reader.
const root = document.documentElement
function syncReader(frame) {
  frame.contentWindow?.postMessage({epubUI: root.dataset.epubUi || 'TR'}, '*')
}
function setLocale(locale) {
  const lang = locale === 'EN' ? 'EN' : 'TR'
  root.dataset.epubUi = lang
  root.style.setProperty('--pdf-caption', JSON.stringify(lang === 'EN' ? 'Choose PDF or drop it here' : 'PDF seç veya buraya bırak'))
  root.lang = lang.toLowerCase()
  document.title = lang === 'EN' ? 'PDF → EPUB · Book conversion' : 'PDF → EPUB · Kitap dönüştürme'
  try { localStorage.setItem('epub.ui', lang) } catch {}
  document.querySelectorAll('#views iframe').forEach(syncReader)
}
window.addEventListener('epub-language', event => setLocale(event.detail))
window.addEventListener('message', event => {
  if (event.data !== 'epub-reader-ready') return
  for (const frame of document.querySelectorAll('#views iframe')) {
    if (frame.contentWindow === event.source) syncReader(frame)
  }
})
