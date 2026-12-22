"""Local desktop controller. Launched with the bundled interpreter in isolated mode."""
import os
import sys
from pathlib import Path
import queue
import threading
import tkinter as tk
import webbrowser

home = Path(__file__).resolve().parent
sys.path[:0] = [str(home), str(home / "vendor")]
os.environ.update(GRADIO_ANALYTICS_ENABLED="False", PYTHON_DOTENV_DISABLED="1")
os.chdir(home)
if sys.stdout is None:
    sys.stdout = sys.stderr = open(os.devnull, "w")


def start():
    import app
    server = app.create_ui()
    _, url, _ = server.launch(css=app.APP_CSS, server_name="127.0.0.1",
                              prevent_thread_lock=True, share=False, inbrowser=False)
    return server, url


def desktop():
    window = tk.Tk()
    window.title("PDF → EPUB")
    window.configure(bg="#f6f4ee")
    status = tk.Label(window, text="Başlatılıyor… / Starting…", bg="#f6f4ee",
                      fg="#174e45", padx=38, pady=24, wraplength=380)
    status.pack()
    launch = tk.Button(window, text="Tarayıcıda aç / Open browser", state="disabled")
    launch.pack(padx=28)
    tk.Button(window, text="Kapat / Quit", command=window.destroy).pack(pady=18)
    results = queue.Queue()

    def worker():
        try:
            results.put(start())
        except Exception as exc:
            results.put(str(exc))

    def poll():
        if results.empty():
            window.after(200, poll)
            return
        result = results.get()
        if isinstance(result, str):
            status.configure(text="Başlatılamadı / Startup failed\n" + result)
            return
        server, url = result
        status.configure(text=url + "\nBu pencereyi açık tutun. / Keep this window open.")
        launch.configure(state="normal", command=lambda: webbrowser.open(url))
        webbrowser.open(url)

    threading.Thread(target=worker, daemon=True).start()
    poll()
    window.mainloop()


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        import urllib.request
        tk.Tcl()
        server, url = start()
        try:
            with urllib.request.urlopen(url, timeout=12) as response:
                assert response.status == 200 and b"gradio" in response.read()
        finally:
            server.close()
    else:
        desktop()
