"""Background thread worker for mesh generation."""

import queue
import threading


class MeshWorker:
    """Runs dual contouring in a daemon thread, returns results via callback."""

    def __init__(self, root):
        self._root = root
        self._thread = None
        self._queue = queue.Queue()

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def generate(self, func, kwargs, callback):
        """Start mesh generation in a background thread.

        Parameters
        ----------
        func : callable
            ``dual_contour`` or ``dual_contour_tube``.
        kwargs : dict
            Keyword arguments for *func*.
        callback : callable(vertices, quads, error)
            Called on the main thread when done.
        """
        if self.is_running():
            return

        def _target():
            try:
                vertices, quads = func(**kwargs)
                self._queue.put((vertices, quads, None))
            except Exception as exc:
                self._queue.put((None, None, exc))

        self._thread = threading.Thread(target=_target, daemon=True)
        self._thread.start()
        self._poll(callback)

    def _poll(self, callback):
        """Poll the result queue from the main thread."""
        try:
            vertices, quads, error = self._queue.get_nowait()
            self._thread = None
            callback(vertices, quads, error)
        except queue.Empty:
            self._root.after(50, self._poll, callback)
