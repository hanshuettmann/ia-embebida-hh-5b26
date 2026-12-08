from errno import EACCES, EADDRINUSE
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import webbrowser


def iniciar_servidor():
    raiz = Path(__file__).resolve().parent
    handler = partial(SimpleHTTPRequestHandler, directory=str(raiz))
    for puerto in range(8000, 65536):
        try:
            return ThreadingHTTPServer(("127.0.0.1", puerto), handler)
        except OSError as error:
            if error.errno not in (EADDRINUSE, EACCES):
                raise
    raise RuntimeError("No se encontró un puerto libre a partir del 8000.")


def main():
    with iniciar_servidor() as servidor:
        url = f"http://127.0.0.1:{servidor.server_port}/clases/main.html"
        print(f"Presentación disponible en {url}", flush=True)
        print("Presioná Ctrl+C para detener el servidor.", flush=True)
        Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
