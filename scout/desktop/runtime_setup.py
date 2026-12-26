"""Cancellable on-demand setup on every supported desktop."""
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from scout.processing_runtime import RuntimeStore, active_engine
from .update_ui import time_left


MEASURED_PHASES = {'Downloading setup tools', 'Downloading package batch', 'Installing packages'}


class SetupSignals(QObject):
    progress = Signal(str, float)
    ready = Signal(object)
    failed = Signal(str)


class SetupTask(QRunnable):
    def __init__(self, store, cancelled, *, repair=False):
        super().__init__()
        self.store, self.cancelled = store, cancelled
        self.repair = repair
        self.signals = SetupSignals()

    def run(self):
        try:
            if self.repair:
                self.store.repair_damaged(cancelled=self.cancelled, progress=self.signals.progress.emit)
            ready = self.store.prepare(cancelled=self.cancelled, progress=self.signals.progress.emit)
            self.signals.ready.emit(ready)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class RuntimeSetupDialog(QDialog):
    def __init__(self, parent=None, *, store=None):
        super().__init__(parent)
        self.store = store or RuntimeStore()
        self.busy = False
        self.ready_engine = None
        self.task = None
        # The dialog owns its workers so closing setup cannot leave runnable
        # wrappers behind for QApplication/interpreter shutdown to collect.
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.cancelled = Event()
        self.setWindowTitle('Set up Scout Studio')
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        self.title = QLabel('Preparing play detection')
        self.title.setObjectName('title')
        layout.addWidget(self.title)
        explanation = QLabel('Scout checks installed tools first. Only missing tools need a download. '
                             'You can review and export saved plays without setup.')
        explanation.setObjectName('muted')
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.status = QLabel('Checking your computer…')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName('Detection setup progress')
        layout.addWidget(self.progress)
        timing = QHBoxLayout()
        self.elapsed = QLabel()
        self.elapsed.setObjectName('muted')
        self.estimate = QLabel()
        self.estimate.setObjectName('instruction')
        timing.addWidget(self.elapsed)
        timing.addStretch()
        timing.addWidget(self.estimate)
        layout.addLayout(timing)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.refresh_time)
        buttons = QHBoxLayout()
        self.skip = QPushButton('Skip for now')
        self.skip.clicked.connect(self.reject)
        buttons.addWidget(self.skip)
        buttons.addStretch()
        self.retry = QPushButton('Retry setup')
        self.retry.setObjectName('primary')
        self.retry.clicked.connect(lambda: self.start(repair=True))
        self.retry.hide()
        buttons.addWidget(self.retry)
        layout.addLayout(buttons)
        QTimer.singleShot(0, self.start)

    def start(self, *, repair=False):
        if self.busy:
            return
        self.busy = True
        self.title.setText('Repairing play detection' if repair else 'Preparing play detection')
        self.status.setText('Checking your computer…')
        self.cancelled = Event()
        self.retry.hide()
        self.skip.setEnabled(True)
        self.skip.setText('Skip for now')
        self.progress.setRange(0, 0)
        self.started = monotonic()
        self.phase = None
        self.eta = None
        self.refresh_time()
        self.clock.start()
        self.task = SetupTask(self.store, self.cancelled, repair=repair)
        self.task.signals.progress.connect(self.report_progress)
        self.task.signals.ready.connect(self.complete)
        self.task.signals.failed.connect(self.failed)
        self.pool.start(self.task)

    def report_progress(self, message, percent):
        if self.cancelled.is_set() or not self.busy:
            return
        if message == 'Checking installed processing packages':
            self.title.setText('Checking installed tools')
        elif message.startswith(('Downloading', 'Installing')):
            self.title.setText('Setting up play detection')
        now = monotonic()
        measured = message in MEASURED_PHASES
        if message != self.phase:
            self.phase = message
            self.phase_started = now
            self.eta = None
        self.status.setText(f'{message} · {percent:g}%' if measured else message)
        self.progress.setRange(0, 100 if measured else 0)
        if measured:
            self.progress.setValue(int(percent))
            self.last_progress = now
            duration = now - self.phase_started
            self.eta = (now + duration * (100 - percent) / percent
                        if duration >= 0.75 and 0 < percent < 100 else None)
        self.refresh_time()

    def refresh_time(self):
        now = monotonic()
        self.elapsed.setText(f'Elapsed: {time_left(int(round(now - self.started, 3)))}')
        if self.cancelled.is_set() or self.phase not in MEASURED_PHASES:
            self.estimate.clear()
        elif now - self.last_progress > 30:
            self.estimate.setText('Waiting for progress…')
        elif self.eta and self.eta > now:
            self.estimate.setText(f'About {time_left(self.eta - now)} left in this step')
        elif self.progress.value() < 100:
            self.estimate.setText('Estimating time…')
        else:
            self.estimate.clear()

    def complete(self, ready):
        self.busy = False
        self.clock.stop()
        self.estimate.clear()
        if self.cancelled.is_set():
            super().reject()
            return
        self.ready_engine = ready
        self.accept()

    def failed(self, message):
        self.busy = False
        self.clock.stop()
        self.estimate.clear()
        if self.cancelled.is_set():
            super().reject()
            return
        self.progress.setRange(0, 100)
        self.progress.reset()
        self.title.setText('Play detection is not ready')
        self.status.setText(message + '\nYou can retry or use review and export without detection.')
        self.retry.setText('Repair and retry')
        self.retry.show()
        self.skip.setText('Use review and export')

    def reject(self):
        if self.busy:
            self.cancelled.set()
            self.estimate.clear()
            self.status.setText('Stopping setup…')
            self.skip.setEnabled(False)
        else:
            super().reject()

    def closeEvent(self, event):
        if self.busy:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


def ensure_setup(parent=None):
    from scout.runtime import profile
    if profile() != 'bootstrap' or active_engine() is not None:
        return True
    dialog = RuntimeSetupDialog(parent)
    if parent is not None:
        parent.runtime_setup_dialog = dialog
    try:
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        if accepted and parent is not None and hasattr(parent, 'statusBar'):
            devices = dialog.ready_engine.devices
            backend = 'NVIDIA graphics' if 'cuda' in devices else 'Metal graphics' if 'mps' in devices else 'CPU'
            parent.statusBar().showMessage(f'Scout is ready · {backend} processing', 15000)
        return accepted
    finally:
        if parent is not None:
            parent.runtime_setup_dialog = None
        dialog.deleteLater()
