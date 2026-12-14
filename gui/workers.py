"""Chạy thuật toán trong QThread để giao diện không bị treo."""
from PySide6.QtCore import QThread, Signal


class Task(QThread):
    """job(report) chạy trong luồng riêng; report(value) gửi tiến độ về giao diện và trả True khi người dùng bấm Dừng."""

    progress = Signal(object)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self.stop_requested = False

    def stop(self):
        self.stop_requested = True

    def report(self, value):
        self.progress.emit(value)
        return self.stop_requested

    def run(self):
        try:
            self.done.emit(self.job(self.report))
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


def start_task(owner, job, on_done, on_progress=None, on_failed=None):
    """Tạo, nối tín hiệu và chạy Task; owner giữ tham chiếu để luồng không bị thu hồi khi đang chạy."""
    task = Task(job, owner)
    task.done.connect(on_done)
    if on_progress:
        task.progress.connect(on_progress)
    if on_failed:
        task.failed.connect(on_failed)
    owner.task = task
    task.start()
    return task
