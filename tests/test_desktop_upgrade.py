"""Upgrade tests never install real packages or replace the running app."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scout.desktop import upgrade
from scout.updates import Update

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


def candidate(data=b'package'):
    return Update('9.9.9', 'linux-x86_64', 'Scout-Studio-9.9.9-linux-x86_64.deb',
                  'https://github.com/example', hashlib.sha256(data).hexdigest(),
                  len(data), 'https://github.com/example', 'not-configured')


class HandoffTests(unittest.TestCase):
    def test_source_install_and_changed_package_never_start_helper(self):
        update = candidate()
        with tempfile.TemporaryDirectory() as folder, patch('subprocess.Popen') as start:
            path = Path(folder) / update.filename
            path.write_bytes(b'package')
            with self.assertRaisesRegex(ValueError, 'manual'):
                upgrade.launch(update, path)
            with patch.object(upgrade, 'supported_installation', return_value=True), \
                 patch.object(upgrade, 'target_platform', return_value=update.platform):
                path.write_bytes(b'incomplete')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    upgrade.launch(update, path)
            start.assert_not_called()

    @unittest.skipUnless(sys.platform == 'linux', 'Linux frozen restart')
    def test_detached_restart_gets_a_clean_loader_environment(self):
        update = candidate()
        with tempfile.TemporaryDirectory() as folder, patch('subprocess.Popen') as start, \
             patch.object(upgrade, 'supported_installation', return_value=True), \
             patch.object(sys, 'frozen', True, create=True), \
             patch.dict(os.environ, {'LD_LIBRARY_PATH': '/opt/Scout-Studio/_internal',
                                     'LD_LIBRARY_PATH_ORIG': '/usr/local/lib'}):
            path = Path(folder) / update.filename
            path.write_bytes(b'package')
            upgrade.launch(update, path)
            options = start.call_args.kwargs
            self.assertTrue(options['start_new_session'])
            self.assertEqual(options['env']['PYINSTALLER_RESET_ENVIRONMENT'], '1')
            self.assertEqual(options['env']['LD_LIBRARY_PATH'], '/usr/local/lib')
            self.assertNotIn('QT_QPA_PLATFORM_PLUGIN_PATH', options['env'])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux package handoff')
    def test_linux_handoff_restarts_on_success_and_reports_authentication_failure(self):
        with tempfile.TemporaryDirectory(prefix="Scout's game $ ") as folder:
            root = Path(folder)
            exe = root / 'Scout-Studio'
            exe.write_text('#!/bin/sh\necho "restart:$*"\n')
            exe.chmod(0o755)
            package = root / candidate().filename
            package.write_bytes(b'package')
            for status, expected in [(0, 'restart:'), (126, 'restart:--update-failed')]:
                # Replace only the policy prompt, not argument forwarding or restart.
                script = upgrade._LINUX.replace('/usr/bin/pkexec', 'mock_policy')
                policy = 'mock_policy() { cat; echo ":$*"; return ' + str(status) + '; }\n'
                result = subprocess.run(['/bin/sh', '-c', policy + script, 'test', '99999999',
                                         str(exe), str(package), 'digest', '9.9.9'],
                                        capture_output=True, text=True, timeout=10, check=True)
                self.assertEqual(result.stdout.splitlines(),
                                 ['package:/opt/Scout-Studio/install-update digest 9.9.9', expected])

    @unittest.skipUnless(sys.platform == 'linux', 'Debian package helper')
    def test_privileged_copy_rechecks_digest_package_and_version_before_apt(self):
        # Run in a private directory with stand-ins for every system mutation.
        source = (Path(__file__).resolve().parents[1] / 'scripts/install-update.sh').read_text()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tools = {
                'id': 'echo 0', 'dpkg-deb': 'if [ "$3" = Package ]; then echo scout-studio; else echo 9.9.9; fi',
                'dpkg-query': 'if [ -f installed ]; then echo "install ok installed 9.9.9"; else echo 1.0.4; fi',
                'apt-get': 'test "$2" = --no-remove && touch installed',
            }
            for name, body in tools.items():
                path = root / name
                path.write_text('#!/bin/sh\n' + body + '\n')
                path.chmod(0o755)
            source = source.replace('PATH=/usr/sbin:', 'PATH="$PWD":').replace('/var/tmp/', './')
            for data, version, ok in [(b'changed', '9.9.9', False), (b'package', '9.9.8', False),
                                      (b'package', '9.9.9', True)]:
                result = subprocess.run(['/bin/sh', '-c', source, 'test', candidate().sha256, version],
                                        cwd=root, input=data, timeout=10)
                self.assertEqual(result.returncode == 0, ok)
                self.assertEqual((root / 'installed').exists(), ok)
                self.assertFalse(list(root.glob('scout-upgrade.*')))

    @unittest.skipUnless(sys.platform == 'win32', 'Native Windows PowerShell')
    def test_windows_installer_lock_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "Scout's sample.exe"
            package.write_bytes(b'package')
            env = dict(os.environ, SCOUT_PARENT='99999999', SCOUT_PACKAGE=str(package),
                       SCOUT_EXE=str(Path(folder) / 'Scout-Studio.exe'))
            # Intercept process starts. Real PowerShell opens and hashes the fixture.
            stub = """
function Start-Process($FilePath, $ArgumentList, [switch]$PassThru, [switch]$Wait) {
    if ($PassThru) {
        [Console]::WriteLine('install:' + $ArgumentList)
        return @{ExitCode=0}
    }
    [Console]::WriteLine('restart:' + $ArgumentList)
}
"""
            for digest, valid in [(candidate().sha256, True), ('0'*64, False)]:
                env['SCOUT_DIGEST'] = digest
                result = subprocess.run([str(upgrade.powershell()), '-NoProfile', '-NonInteractive',
                                         '-Command', stub + upgrade._WINDOWS],
                                        env=env, capture_output=True, text=True, check=True, timeout=30)
                self.assertEqual('install:/SP-' in result.stdout, valid, (result.stdout, result.stderr))
                self.assertEqual('restart:--update-failed' in result.stdout, not valid, result.stderr)
                self.assertIn('restart:', result.stdout)

    @unittest.skipUnless(sys.platform == 'darwin', 'Native macOS image upgrade')
    def test_mac_install_and_rollback_on_launch_failure(self):
        import plistlib
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bundle = root / 'Scout Studio.app'
            image = root / 'test.dmg'
            contents = root / 'source/Scout Studio.app/Contents'
            (contents / 'MacOS').mkdir(parents=True)
            binary = contents / 'MacOS/Scout-Studio'
            binary.write_text('replacement')
            binary.chmod(0o755)
            (contents / 'Info.plist').write_bytes(plistlib.dumps(dict(
                CFBundleIdentifier='org.scoutstudio.studio', CFBundleShortVersionString='9.9.9')))
            subprocess.run(['hdiutil', 'create', '-srcfolder', str(root/'source'), str(image)], check=True)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            exe = bundle / 'Contents/MacOS/Scout-Studio'
            exe.parent.mkdir(parents=True)
            exe.write_text('original')
            for success in (False, True):
                script = upgrade._MAC.replace('/usr/bin/open', '/usr/bin/true' if success else '/usr/bin/false')
                result = subprocess.run(['/bin/sh', '-c', script, 'test', '99999999', str(exe),
                                         str(image), digest, '9.9.9'], timeout=90)
                self.assertEqual(result.returncode == 0, success)
                self.assertEqual(exe.read_text(), 'replacement' if success else 'original')


@unittest.skipUnless(importlib.util.find_spec('PySide6'), 'Desktop extra required')
class UpdateUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PySide6.QtCore import QSettings
        from scout.desktop.app import Studio
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        with patch.object(Studio, 'prepare_default_model'):
            self.window = Studio(root, settings=QSettings(str(root/'settings.ini'), QSettings.Format.IniFormat))
        self.window.show()
        self.app.processEvents()
        self.ui = self.window.updater
        self.addCleanup(self.window.close)

    def test_download_display_tracks_speed_stalls_verification_and_cancellation(self):
        from dataclasses import replace
        from scout.desktop.update_ui import DownloadDialog
        update = replace(candidate(), size=200_000_000)
        dialog = DownloadDialog(self.window, update, restart=True)
        dialog.show()
        dialog.record(0, 0)
        dialog.record(1_000_000, .1)
        self.assertFalse(dialog.estimate.text())
        dialog.record(64_000_000, 7.6)
        dialog.record(128_000_000, 15.2)
        self.assertEqual(dialog.bar.value(), 64)
        self.assertIn('128.0 / 200.0 MB', dialog.amount.text())
        self.assertEqual(dialog.rate.text(), '8.4 MB/s')
        self.assertEqual(dialog.estimate.text(), 'About 9 s left')
        dialog.stall.timeout.emit()
        self.assertFalse(dialog.estimate.text())
        self.assertNotIn('MB/s', dialog.rate.text())
        dialog.record(130_000_000, 25)
        self.assertFalse(dialog.estimate.text())
        dialog.record(131_000_000, 26)
        self.assertEqual(dialog.estimate.text(), 'About 1 min 9 s left')
        dialog.record(update.size, 27)
        self.assertFalse(dialog.estimate.text())
        self.assertFalse(dialog.stall.isActive())
        self.assertIn('Verifying', dialog.stage.text())
        dialog.cancel.click()
        self.assertTrue(dialog.cancelled.is_set())
        dialog.record(update.size, 28)
        self.assertIn('Cancelling', dialog.stage.text())
        dialog.hide()
        dialog.deleteLater()

    def test_about_shows_running_version_and_live_status_without_network(self):
        from PySide6.QtWidgets import QLabel
        from scout import __version__
        menu = next(a.menu() for a in self.window.menuBar().actions() if a.text() == 'Help')
        action = next(a for a in menu.actions() if a.text() == 'About Scout Studio')
        with patch('scout.updates.check') as lookup:
            action.trigger()
            self.app.processEvents()
            self.assertTrue(self.ui.about.isVisible())
            labels = [label.text() for label in self.ui.about.findChildren(QLabel)]
            self.assertIn(f'Version {__version__}', labels)
            self.assertTrue(any('Qt ' in label for label in labels))
            self.ui.finished(candidate(), '')
            self.assertIn(candidate().version, self.ui.update_status.text())
            self.ui.finished(None, '')
            self.assertIn('up to date', self.ui.update_status.text())
            self.ui.finished(None, 'offline')
            self.assertIn('Could not check', self.ui.update_status.text())
            lookup.assert_not_called()
            self.ui.about.close()

    def test_background_check_is_quiet_optional_and_nonblocking(self):
        self.ui.automatic.setVisible(True)
        self.ui.automatic.setChecked(False)
        with patch('scout.updates.check', return_value=candidate()) as check:
            self.ui.startup()
            check.assert_not_called()
            self.ui.automatic.setChecked(True)
            self.ui.startup()
            self.ui.startup()
            deadline = time.monotonic() + 3
            while self.ui.checking and time.monotonic() < deadline:
                self.app.processEvents()
            check.assert_called_once()
            self.assertTrue(self.ui.notice.isVisible())
            self.assertFalse(self.window.tasks)
        with patch.object(self.window, 'show_error') as report:
            self.ui.finished(None, 'offline')
            report.assert_not_called()

    def test_update_button_stages_before_handoff_and_download_only_never_quits(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QPushButton
        self.ui.available = candidate()
        path = Path('verified.deb')
        with patch.object(upgrade, 'supported_installation', return_value=True), \
             patch('scout.updates.stage', return_value=path) as stage, \
             patch.object(self.ui, 'reveal') as reveal, patch.object(upgrade, 'launch') as launch:
            for choice in ['Later', 'Download only', 'Update && restart']:
                def choose():
                    prompt = self.app.activeModalWidget()
                    for button in prompt.findChildren(QPushButton):
                        if button.text() == choice:
                            button.click()
                            return
                    prompt.reject()
                QTimer.singleShot(0, choose)
                self.ui.offer()
                deadline = time.monotonic() + 5
                while self.ui.downloading and time.monotonic() < deadline:
                    self.app.processEvents()
                self.assertFalse(self.ui.downloading)
                if choice == 'Later':
                    stage.assert_not_called()
                elif choice == 'Download only':
                    reveal.assert_called_once_with(path)
                    self.assertTrue(self.window.isVisible())
                    launch.assert_not_called()
                else:
                    launch.assert_called_once_with(self.ui.available, path)
                    self.assertFalse(self.window.isVisible())

    def test_pending_work_and_cancelled_save_veto_install(self):
        from PySide6.QtWidgets import QMessageBox
        with patch.object(upgrade, 'launch') as launch, patch.object(QMessageBox, 'information'), \
             patch.object(self.window, 'confirm_save', return_value=QMessageBox.StandardButton.Cancel):
            self.window.jobs.pending.append(('Match', 'cut'))
            self.ui.install(candidate(), Path('fixture'))
            self.window.jobs.pending.clear()
            self.window.dirty = True
            self.ui.install(candidate(), Path('fixture'))
            self.assertTrue(self.window.isVisible())
            self.assertTrue(self.window.dirty)
            self.window.dirty = False
            launch.assert_not_called()
            self.ui.install(candidate(), Path('fixture'))
            launch.assert_called_once()
            self.assertFalse(self.window.isVisible())
