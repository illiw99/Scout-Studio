"""Non-blocking update discovery and explicit install consent for Studio."""
from pathlib import Path
import sys
from threading import Event, Thread

from PySide6.QtCore import QObject, QStandardPaths, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
                               QPushButton, QVBoxLayout)

from scout import __version__, updates
from . import upgrade


def cache_folder():
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    if not location:
        raise ValueError('No local cache folder is available for updates.')
    return Path(location) / 'updates'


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
            return
        if message:
            if manual:
                self.window.show_error(message)
            return
        self.available = result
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
        prompt = QDialog(self.window)
        prompt.setWindowTitle('Scout Studio update')
        prompt.setMinimumWidth(490)
        layout = QVBoxLayout(prompt)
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
        size = f'{update.size / 1024**2:.0f} MB'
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
        cancelled = Event()
        dialog = QProgressDialog('Downloading and verifying Scout Studio…', 'Cancel', 0, 100, self.window)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(cancelled.set)

        def finish():
            self.downloading = False
            self.action.setEnabled(True)
            self.notice.setEnabled(True)
            dialog.reset()
            dialog.deleteLater()

        def ready(path):
            finish()
            if cancelled.is_set():
                return
            if restart:
                self.install(update, path)
            else:
                self.reveal(path)

        def failed(message):
            finish()
            if not cancelled.is_set():
                self.window.show_error(message)

        def transfer(progress):
            return updates.stage(update, cache_folder(), cancelled=cancelled, progress=progress)

        task = self.window.task(transfer, ready, failed)
        task.signals.progress.connect(dialog.setValue)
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
