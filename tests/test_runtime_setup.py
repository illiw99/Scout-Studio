"""Native first-launch setup stays responsive and cancellation never closes a live task."""
import importlib.util
import os
from pathlib import Path
from threading import Event
import time
import subprocess
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

@unittest.skipUnless(importlib.util.find_spec('PySide6'),'desktop extra required')
class RuntimeSetupTests(unittest.TestCase):
    def test_installed_startup_never_starts_setup_but_detection_still_requests_it(self):
        code = """
import tempfile
from pathlib import Path
from unittest.mock import patch
from PySide6.QtCore import QSettings
from scout.desktop import app

with tempfile.TemporaryDirectory() as directory:
    settings = QSettings(str(Path(directory) / 'prefs.ini'), QSettings.Format.IniFormat)
    with patch('scout.runtime.profile', return_value='bootstrap'), \\
         patch('scout.desktop.runtime_setup.ensure_setup', return_value=False) as setup, \\
         patch.object(app.Studio, 'prepare_default_model'), \\
         patch.object(app, 'QSettings', return_value=settings):
        def exercise():
            application = app.QApplication.instance()
            application.processEvents()
            setup.assert_not_called()
            window = next(w for w in application.topLevelWidgets() if isinstance(w, app.Studio))
            window.enqueue('run')
            setup.assert_called_once_with(window)
            assert window.jobs.current is None
            from scout.desktop.bundle import _dispose_smoke_window
            _dispose_smoke_window(window, application)

        with patch.object(app.QApplication, 'exec', side_effect=exercise):
            app.main(['--workspace', directory])
"""
        result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                                text=True, timeout=15, env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_setup_worker_and_dialog_support_natural_process_exit(self):
        code = '''
from pathlib import Path
from PySide6.QtWidgets import QApplication
from scout.processing_runtime import ReadyEngine
from scout.desktop.runtime_setup import RuntimeSetupDialog
from scout.desktop.bundle import _dispose_smoke_setup
class Store:
    def prepare(self, **kwargs):
        return ReadyEngine('linux-x86_64-cpu', Path('worker'), ('cpu',))
app = QApplication([])
dialog = RuntimeSetupDialog(store=Store())
assert dialog.exec() == 1
_dispose_smoke_setup(dialog, app)
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True,
            text=True, timeout=15, env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'})
        self.assertEqual(result.returncode, 0, result.stderr)
    def test_pipeline_import_probes_in_worker_instead_of_gui(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from scout.desktop.app import Studio
        state=SimpleNamespace(model_store=lambda:SimpleNamespace(root=Path('/private/model-packs')),
            task=Mock(),show_error=Mock())
        with patch('scout.desktop.app.QFileDialog.getOpenFileName',return_value=('/private/pipeline.json','')), \
             patch('scout.runtime.profile',return_value='bootstrap'), \
             patch('scout.desktop.runtime_setup.ensure_setup',return_value=True), \
             patch('scout.processing_runtime.pipeline_operation',return_value=Path('/private/play-pipelines/recipe/pipeline.json')) as operation, \
             patch('scout.play_approaches.install_pipeline',side_effect=AssertionError('GUI must not probe')):
            Studio.import_play_pipeline(state)
            state.task.call_args.args[0](None)
            operation.assert_called_once_with(Path('/private/play-pipelines'),Path('/private/pipeline.json'))
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])

    def wait_for(self,condition):
        from PySide6.QtTest import QTest
        end=time.monotonic()+5
        while not condition() and time.monotonic()<end:
            self.app.processEvents();QTest.qWait(10)
        self.assertTrue(condition())

    def test_setup_completes_with_automatic_engine_choice(self):
        from scout.desktop.runtime_setup import RuntimeSetupDialog
        from scout.processing_runtime import ReadyEngine
        ready=ReadyEngine('linux-x86_64-cpu',Path('worker'),('cpu',))
        class Store:
            def prepare(self,*,cancelled,progress):
                progress('Downloading processing engine',50)
                return ready
        dialog=RuntimeSetupDialog(store=Store());dialog.show()
        self.wait_for(lambda:dialog.ready_engine is not None)
        self.assertEqual(dialog.ready_engine,ready)
        self.assertEqual(dialog.result(),1)
        from scout.desktop.bundle import _dispose_smoke_setup
        import shiboken6
        self.assertIs(dialog.pool.parent(), dialog)
        _dispose_smoke_setup(dialog, self.app)
        self.assertFalse(shiboken6.isValid(dialog))

    def test_setup_estimates_reset_for_install_stall_and_verification(self):
        from scout.desktop.runtime_setup import RuntimeSetupDialog
        from scout.desktop.bundle import _dispose_smoke_setup
        class Store:
            def prepare(self, *, cancelled, progress):
                cancelled.wait(5)
                raise RuntimeError('cancelled')
        dialog = RuntimeSetupDialog(store=Store())
        dialog.show()
        self.wait_for(lambda: dialog.busy)
        try:
            with patch('scout.desktop.runtime_setup.monotonic') as clock:
                dialog.started = 23.123456789
                clock.return_value = dialog.started
                dialog.report_progress('Downloading package batch', 0)
                clock.return_value += 10
                dialog.report_progress('Downloading package batch', 25)
                self.assertIn('30 s left', dialog.estimate.text())
                dialog.report_progress('Installing packages', 0)
                self.assertNotIn('left', dialog.estimate.text())
                clock.return_value += 5
                dialog.report_progress('Installing packages', 10)
                self.assertIn('45 s left', dialog.estimate.text())
                clock.return_value += 31
                dialog.refresh_time()
                self.assertNotIn('left', dialog.estimate.text())
                dialog.report_progress('Checking processing compatibility', 85)
                self.assertEqual(dialog.estimate.text(), '')
                self.assertEqual(dialog.elapsed.text(), 'Elapsed: 46 s')
        finally:
            dialog.reject()
            self.wait_for(lambda: not dialog.busy)
            _dispose_smoke_setup(dialog, self.app)

    def test_setup_fits_wrapped_text_and_retry_buttons_on_small_screens(self):
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QLabel
        from scout.desktop.runtime_setup import RuntimeSetupDialog
        from scout.desktop.bundle import _dispose_smoke_setup
        class Store:
            def prepare(self, **kwargs):
                raise RuntimeError('Package unavailable. ' * 60)
        with patch('scout.desktop.widgets.available_size', return_value=QSize(500, 300)):
            dialog = RuntimeSetupDialog(store=Store())
            dialog.resize(500, 245)
            dialog.show()
            self.wait_for(lambda: not dialog.retry.isHidden())
            self.app.processEvents()
            try:
                self.assertEqual(dialog.minimumSize(), dialog.maximumSize())
                self.assertLessEqual(dialog.height(), 300)
                self.assertFalse(dialog.progress.isTextVisible())
                self.assertGreater(dialog.scroll.verticalScrollBar().maximum(), 0)
                for widget in dialog.findChildren(QLabel):
                    if widget.wordWrap():
                        self.assertGreaterEqual(widget.height(), widget.heightForWidth(widget.width()))
                for button in (dialog.skip, dialog.retry):
                    self.assertGreaterEqual(button.height(), button.sizeHint().height())
                    self.assertGreaterEqual(button.width(), button.sizeHint().width())
            finally:
                _dispose_smoke_setup(dialog, self.app)

    def test_skip_waits_for_worker_cancellation_without_blocking_ui(self):
        from scout.desktop.runtime_setup import RuntimeSetupDialog
        started=Event()
        class Store:
            def prepare(self,*,cancelled,progress):
                started.set()
                if not cancelled.wait(4):raise RuntimeError('test cancellation timed out')
                raise RuntimeError('Processing-engine setup cancelled')
        dialog=RuntimeSetupDialog(store=Store());dialog.show()
        self.wait_for(started.is_set)
        dialog.reject()
        self.assertTrue(dialog.cancelled.is_set())
        self.wait_for(lambda:not dialog.busy)
        self.assertEqual(dialog.result(),0)
        dialog.deleteLater();self.app.processEvents()

    def test_failed_setup_offers_retry_and_offline_review(self):
        from scout.desktop.runtime_setup import RuntimeSetupDialog
        class Store:
            def prepare(self,**kwargs):raise RuntimeError('No network connection')
        dialog=RuntimeSetupDialog(store=Store());dialog.show()
        self.wait_for(lambda:not dialog.retry.isHidden())
        self.assertIn('No network connection',dialog.status.text())
        self.assertEqual(dialog.skip.text(),'Use review and export')
        dialog.reject();dialog.deleteLater();self.app.processEvents()

    def test_model_pack_probes_run_in_prepared_engine_not_gui(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from scout.desktop.app import Studio
        store=Mock();state=SimpleNamespace(task=Mock(),show_error=Mock())
        with patch('scout.runtime.profile',return_value='bootstrap'), \
             patch('scout.desktop.runtime_setup.ensure_setup',return_value=True), \
             patch('scout.processing_runtime.model_operation',return_value='approved@1.0.0') as operation:
            Studio.model_operation(state,store,'activate','approved@1.0.0',Mock())
            self.assertEqual(state.task.call_args.args[0](None),'approved@1.0.0')
            operation.assert_called_once_with(store,'activate','approved@1.0.0')
            store.activate.assert_not_called()
