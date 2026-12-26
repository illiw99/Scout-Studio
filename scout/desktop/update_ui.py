"""Non-blocking update discovery and explicit install consent for Studio."""
from collections import deque
from math import ceil
from pathlib import Path
from time import monotonic
import sys
from threading import Event, Thread

from PySide6.QtCore import QObject, QStandardPaths, QSysInfo, QTimer, QUrl, Qt, Signal, qVersion
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton

from scout import __version__, updates
from . import upgrade
from .widgets import ContentDialog, ProgressBar


def cache_folder():
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    if not location:
        raise ValueError('No local cache folder is available for updates.')
    return Path(location) / 'updates'


def time_left(seconds):
    # Subtracting monotonic timestamps can leave a tiny fractional remainder
    # at an exact second. Drop sub-millisecond noise before rounding up.
    minutes, seconds = divmod(ceil(round(seconds, 3)), 60)
    if minutes >= 60:
        return f'{minutes // 60} h {minutes % 60} min'
    if minutes:
        return f'{minutes} min {seconds} s'
    return f'{seconds} s'


class DownloadDialog(ContentDialog):
    # Python integers also cover packages larger than a signed Qt int.
    received = Signal(object, float)

    def __init__(self, parent, update, restart):
        super().__init__(parent, 510)
        self.total = update.size
        self.samples = deque()
        self.cancelled = Event()
        self.setWindowTitle(f'Scout Studio {update.version}')
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        layout = self.body
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)
        self.stage = QLabel('Preparing update…')
        self.stage.setObjectName('title')
        layout.addWidget(self.stage)
        self.bar = ProgressBar('Download progress')
        self.bar.setRange(0, 0)
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        self.amount = QLabel(f'{self.total / 1e6:.1f} MB')
        self.estimate = QLabel()
        self.estimate.setObjectName('instruction')
        row.addWidget(self.amount)
        row.addStretch()
        row.addWidget(self.estimate)
        layout.addLayout(row)
        self.rate = QLabel('Checking for a saved installer and connecting if needed…')
        self.rate.setObjectName('muted')
        self.rate.setWordWrap(True)
        layout.addWidget(self.rate)
        next_step = QLabel('After verification, Scout will close, install the update and restart.'
                           if restart else 'After verification, Scout will open the installer folder.')
        next_step.setWordWrap(True)
        layout.addWidget(next_step)
        self.cancel = QPushButton('Cancel')
        self.cancel.clicked.connect(self.reject)
        layout.addWidget(self.cancel, alignment=Qt.AlignmentFlag.AlignRight)
        self.stall = QTimer(self)
        self.stall.setSingleShot(True)
        self.stall.timeout.connect(self.waiting)
        self.received.connect(self.record)

    def reject(self):
        self.cancelled.set()
        self.stall.stop()
        self.cancel.setEnabled(False)
        self.stage.setText('Cancelling update…')
        self.rate.clear()
        self.estimate.clear()

    def waiting(self):
        self.samples.clear()
        self.rate.setText('Waiting for data…')
        self.estimate.clear()

    def record(self, count, now):
        if self.cancelled.is_set():
            return
        if count == self.total:
            self.stall.stop()
            self.stage.setText('Verifying installer…')
            self.bar.setRange(0, 0)
            self.amount.setText(f'{self.total / 1e6:.1f} MB')
            self.rate.setText('Checking the file against the published checksum.')
            self.estimate.clear()
            return
        self.stall.start(6000)
        self.stage.setText('Downloading Scout Studio')
        percent = count * 100 // self.total
        self.bar.setRange(0, 100)
        self.bar.setValue(percent)
        self.amount.setText(f'{percent}%  ·  {count / 1e6:.1f} / {self.total / 1e6:.1f} MB')
        self.samples.append((now, count))
        # Smooth network bursts without counting connection time or old stalls.
        while len(self.samples) > 2 and self.samples[1][0] <= now - 8:
            self.samples.popleft()
        start, previous = self.samples[0]
        if now - start < 0.75 or count <= previous:
            self.rate.setText('Measuring download speed…')
            self.estimate.clear()
            return
        speed = (count - previous) / (now - start)
        self.rate.setText(f'{speed / 1e6:.1f} MB/s' if speed >= 100000 else f'{speed / 1000:.1f} kB/s')
        self.estimate.setText(f'About {time_left((self.total - count) / speed)} left')


class UpdateController(QObject):
    checked = Signal(object, str)

    def __init__(self, window, menu):
        super().__init__(window)
        self.window = window
        self.available = None
        self.checking = False
        self.downloading = False
        self.manual = False
        self.checked.connect(self.finished, Qt.ConnectionType.QueuedConnection)
        self.action = menu.addAction('Check for updates…', self.check)
        self.automatic = menu.addAction('Check for updates at startup')
        self.automatic.setCheckable(True)
        self.automatic.setChecked(window.settings.value('checkUpdates', True, type=bool))
        self.automatic.toggled.connect(lambda enabled: window.settings.setValue('checkUpdates', enabled))
        self.automatic.setVisible(bool(getattr(sys, 'frozen', False)))
        self.notice = QPushButton()
        self.notice.clicked.connect(self.offer)
        window.statusBar().addPermanentWidget(self.notice)
        self.notice.hide()

        menu.addSeparator()
        self.about = ContentDialog(window, 420)
        self.about.setWindowTitle('About Scout Studio')
        menu.addAction('About Scout Studio', self.about.open)
        heading = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(window.windowIcon().pixmap(44, 44))
        heading.addWidget(logo)
        title = QLabel('Scout Studio')
        title.setObjectName('title')
        heading.addWidget(title, 1)
        self.about.body.addLayout(heading)
        version = QLabel(f'Version {__version__}')
        version.setObjectName('instruction')
        version.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.about.body.addWidget(version)
        build = QLabel(f'{QSysInfo.prettyProductName()} · {QSysInfo.buildCpuArchitecture()} · Qt {qVersion()}')
        build.setObjectName('muted')
        build.setWordWrap(True)
        self.about.body.addWidget(build)
        self.update_status = QLabel('Updates have not been checked this session.')
        self.update_status.setWordWrap(True)
        self.about.body.addWidget(self.update_status)
        close = QPushButton('Close')
        close.clicked.connect(self.about.accept)
        self.about.body.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)

    def startup(self):
        if self.automatic.isVisible() and self.automatic.isChecked():
            self.check(automatic=True)

    def check(self, *, automatic=False):
        if self.downloading:
            return
        if not automatic:
            self.manual = True
            self.window.statusBar().showMessage('Checking for updates…', 5000)
        if self.checking:
            return
        self.checking = True
        self.update_status.setText('Checking for updates…')
        # A slow network must not keep an otherwise idle Studio open on exit.
        Thread(target=self.lookup, daemon=True, name='Scout update check').start()

    def lookup(self):
        try:
            result = updates.check(__version__)
            message = ''
        except Exception as exc:
            result, message = None, str(exc) or 'Could not check for updates.'
        try:
            self.checked.emit(result, message)
        except RuntimeError:
            pass  # The window was closed during the network request.

    def finished(self, result, message):
        self.checking = False
        manual, self.manual = self.manual, False
        if not manual and not self.automatic.isChecked():
            self.update_status.setText('Automatic update checks are off.')
            return
        if message:
            self.update_status.setText('Could not check for updates. Try again from Help.')
            if manual:
                self.window.show_error(message)
            return
        self.available = result
        self.update_status.setText(f'Version {result.version} is available.' if result else 'Scout Studio is up to date.')
        self.notice.setVisible(result is not None)
        if result:
            self.notice.setText(f'Update to {result.version}…')
        if manual:
            self.window.statusBar().clearMessage()
            if result:
                self.offer()
            else:
                QMessageBox.information(self.window, 'Scout Studio', 'You are using the latest available version.')

    def busy(self):
        window = self.window
        setup = getattr(window, 'runtime_setup_dialog', None)
        return bool(window.jobs.current or window.jobs.pending or window.tasks or window.importing
                    or window.loading or window.ordering_matches or (setup and setup.busy))

    def offer(self):
        update = self.available
        if not update or self.downloading or self.checking:
            return
        prompt = ContentDialog(self.window, 520)
        prompt.setWindowTitle('Scout Studio update')
        layout = prompt.body
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        title = QLabel(f'Scout Studio {update.version} is available')
        title.setObjectName('title')
        layout.addWidget(title)
        details = QLabel()
        details.setObjectName('muted')
        details.setWordWrap(True)
        layout.addWidget(details)
        buttons = QHBoxLayout()
        later = QPushButton('Later')
        later.setDefault(True)
        later.clicked.connect(prompt.reject)
        buttons.addWidget(later)
        buttons.addStretch()
        download = QPushButton('Download only')
        download.clicked.connect(prompt.accept)
        buttons.addWidget(download)
        size = f'{update.size / 1e6:.0f} MB'
        if upgrade.supported_installation():
            text = f'Scout will verify the {size} download, close, install the update and reopen your library.'
            if sys.platform == 'linux':
                text += ' Linux will ask for administrator authentication.'
            install = QPushButton('Update && restart')
            install.setObjectName('primary')
            install.clicked.connect(lambda: prompt.done(2))
            buttons.addWidget(install)
            if self.busy():
                install.setEnabled(False)
                text = 'Finish active work before restarting. You can download the installer now.'
        else:
            text = f'Download the verified installer ({size}) and run it manually after closing Scout Studio.'
        details.setText(text)
        layout.addLayout(buttons)
        choice = prompt.exec()
        prompt.deleteLater()
        if choice:
            self.download(update, restart=choice == 2)

    def download(self, update, *, restart):
        self.downloading = True
        self.action.setEnabled(False)
        self.notice.setEnabled(False)
        dialog = DownloadDialog(self.window, update, restart)

        def finish():
            self.downloading = False
            self.action.setEnabled(True)
            self.notice.setEnabled(True)
            dialog.hide()
            dialog.deleteLater()

        def ready(path):
            finish()
            if dialog.cancelled.is_set():
                return
            if restart:
                self.install(update, path)
            else:
                self.reveal(path)

        def failed(message):
            finish()
            if not dialog.cancelled.is_set():
                self.window.show_error(message)

        def transfer(_progress):
            # Timestamp in the worker, not when Qt drains its event queue.
            # Limit paint requests on fast connections without losing phase changes.
            last = 0.0

            def report(count):
                nonlocal last
                now = monotonic()
                if count in (0, update.size) or now - last >= 0.2:
                    dialog.received.emit(count, now)
                    last = now

            return updates.stage(update, cache_folder(), cancelled=dialog.cancelled, transferred=report)

        self.window.task(transfer, ready, failed)
        dialog.show()

    def reveal(self, path):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
            self.window.show_error(f'Open the installer manually: {path}')

    def install(self, update, path):
        if self.busy():
            QMessageBox.information(self.window, 'Update ready',
                'Finish active work, then choose the update again. The verified download will be reused.')
            return
        # closeEvent owns the save/discard prompts and can veto this handoff.
        if not self.window.close():
            return
        self.window.settings.sync()
        try:
            upgrade.launch(update, path)
        except (OSError, ValueError) as exc:
            self.window.show_error(f'Could not start the updater: {exc}\nRun the downloaded installer manually.')
            self.reveal(path)

    def report_failure(self):
        QMessageBox.warning(self.window, 'Update not installed',
            'Installation failed or was cancelled. Check your permissions and close other Scout windows. '
            'Choose Help → Check for updates to retry or download the installer for manual installation.')
