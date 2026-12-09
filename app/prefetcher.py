import queue
import threading
import time

# Préchargement : le lot suivant est préparé pendant que le GPU encode le lot courant
class Prefetcher:
    """
    Exécute `source()` (une fonction qui renvoie un générateur) dans un thread et garde au plus `size`
    éléments d'avance dans une file. L'itération renvoie les éléments dans l'ordre ; une erreur levée
    dans le thread est relevée côté consommateur. À utiliser avec `with` pour toujours arrêter le thread.
    """

    def __init__(self, source, size=1):
        self._q = queue.Queue(maxsize=max(1, size))
        self._stop = threading.Event()
        self.wait_seconds = 0.0
        self._thread = threading.Thread(target=self._run, args=(source,), daemon=True, name="prefetch")
        self._thread.start()

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, source):
        gen = None
        try:
            gen = source()
            for item in gen:
                if not self._put(("item", item)):
                    return
            self._put(("done", None))
        #Transmission de l'exception au consomateur
        except BaseException as exc:
            self._put(("error", exc))
        finally:
            if gen is not None:
                #Fin de la connexion du générateur
                gen.close()

    def __iter__(self):
        while True:
            t = time.monotonic()
            kind, payload = self._q.get()
            self.wait_seconds += time.monotonic() - t
            if kind == "item":
                yield payload
            elif kind == "error":
                raise payload
            else:
                return

    def close(self):
        self._stop.set()
        self._thread.join(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
