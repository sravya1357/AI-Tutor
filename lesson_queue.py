"""Serial lesson generation with priority for the learner's selected mode."""
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Condition
import os


class LessonExecutor:
    def __init__(self):
        self.condition = Condition()
        self.pending = []
        self.focus = None
        self.groups = {}
        self.closed = False
        self.limit = max(1, int(os.getenv("GENERATION_QUEUE_SIZE", "32")))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lessons")
        self.pool.submit(self.run)

    def prioritize(self, key):
        with self.condition:
            self.focus = key
            self.condition.notify()

    def submit_key(self, key, priority, fn, *args, focus_group=None, **kwargs):
        future = Future()
        with self.condition:
            if self.closed:
                raise RuntimeError("Lesson worker is unavailable.")
            self.pending = [item for item in self.pending if not item[2].cancelled()]
            for existing_key, _, pending, *_ in self.pending:
                if key is not None and existing_key == key and not pending.cancelled():
                    return pending
            if len(self.pending) >= self.limit:
                raise RuntimeError("The generation queue is full. Please try again shortly.")
            self.pending.append((key, priority, future, fn, args, kwargs))
            if focus_group is not None:
                self.groups[key] = focus_group
            self.condition.notify()
        return future

    def submit(self, fn, *args, **kwargs):
        return self.submit_key(None, 3, fn, *args, **kwargs)

    def run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                index = min(range(len(self.pending)), key=lambda i: (
                            0 if self.pending[i][0] is not None and self.groups.get(self.pending[i][0], self.pending[i][0]) == self.focus else 1,
                            self.pending[i][1]))
                key, _, future, fn, args, kwargs = self.pending.pop(index)
                self.groups.pop(key, None)
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args, **kwargs))
                except BaseException as exc:
                    future.set_exception(exc)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.pool.shutdown(wait=True)
