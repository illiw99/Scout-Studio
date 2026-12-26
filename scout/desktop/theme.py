"""Film Hub's shared theme tokens, adapted to native Qt widgets.

Source: flag-football-film-hub/frontend/app/globals.css, html[data-theme].
The sibling repository is a design reference, never a runtime dependency.
"""
from string import Template

DARK = dict(bg='#10141d', surface='#191f2c', raised='#252e40', input='#111722',
            text='#f1f4fb', muted='#b0bcd0', border='#39455c', art='#292f39',
            accent='#bac8ff', selected='#29375a', focus='#91aaff', hero='#1c202c', danger='#ffaaa6',
            primary='#b4c5ff', primary_text='#101c43', primary_hover='#cfdaff',
            video='#000000', cursor='#ffcf56')
LIGHT = dict(bg='#f4f6fb', surface='#ffffff', raised='#e9eef8', input='#ffffff',
             text='#142039', muted='#52617a', border='#c9d2e3', art='#e5e9f4',
             accent='#33499e', selected='#dfe7ff', focus='#465fb7', hero='#e9ecf7', danger='#a52626',
             primary='#354fa8', primary_text='#ffffff', primary_hover='#263e8c',
             video='#000000', cursor='#926000')


def active_colors():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    return LIGHT if app and app.property('studioTheme') == 'light' else DARK


_SHEET = Template('''
QWidget { background: $bg; color: $text; font-family: "Inter", "Segoe UI", "DejaVu Sans", "Helvetica Neue"; font-size: 13px; }
QFrame#sidebar { background: $surface; border-right: 1px solid $border; }
QFrame#card { background: $surface; border: 1px solid $border; border-radius: 14px; }
QFrame#summary { background: $surface; border: 1px solid $border; border-radius: 8px; }
QLabel#summaryValue { font-size: 18px; font-weight: 700; color: $accent; }
QSplitter#reviewWorkspace { background: transparent; border: none; }
QSplitter#reviewWorkspace::handle { background: transparent; width: 8px; }
QSplitter#reviewWorkspace::handle:hover { background: $focus; }
QWidget#playerPanel { background: transparent; }
QFrame#inspector, QFrame#transportBar { background: $surface; border: 1px solid $border; border-radius: 8px; }
QSlider#playSeek { background: transparent; }
QFrame#videoSurface, QFrame#videoPlaceholder { background: #000000; border-radius: 8px; }
QLabel#videoMessage { color: #cbd2dc; font-size: 16px; }
QSplitter::handle { background: transparent; width: 6px; }
QSplitter::handle:hover { background: $border; }
QLabel { background: transparent; }
QLabel#brand { font-size: 18px; font-weight: 700; color: $text; }
QLabel#title { font-size: 22px; font-weight: 700; }
QLabel#muted { color: $muted; }
QLabel#eyebrow { color: $accent; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
QLabel#metric { font-size: 26px; font-weight: 700; }
QPushButton { min-height: 16px; background: $raised; border: 1px solid $border; border-radius: 8px; padding: 9px 14px; font-weight: 600; }
QPushButton:hover { background: $selected; border-color: $focus; }
QPushButton:pressed, QPushButton:checked { background: $selected; color: $accent; border-color: $focus; }
QPushButton:disabled { color: $muted; background: $surface; border-color: $border; }
QPushButton#primary { background: $primary; color: $primary_text; border: 1px solid $primary; }
QPushButton#primary:hover { background: $primary_hover; }
QPushButton#primary:pressed { background: $selected; color: $accent; }
QPushButton#primary:disabled { background: $raised; color: $muted; border-color: $border; }
QPushButton#transportPlay { background: $accent; color: $bg; border: none; border-radius: 16px; }
QPushButton[iconOnly="true"] { min-height: 0; padding: 0; border-radius: 7px; }
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox { background: $input; border: 1px solid $border; border-radius: 7px; padding: 8px; selection-background-color: $selected; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border-color: $focus; }
QWidget#clipExport, QWidget#exportPadding, QScrollArea#exportScroll, QWidget#exportViewport { background: transparent; border: none; }
QFrame#inspector QLineEdit, QFrame#inspector QComboBox, QFrame#inspector QDoubleSpinBox { padding: 4px 6px; min-height: 20px; }
QComboBox[studioChevron="true"], QWidget#clipExport QComboBox[studioChevron="true"] { padding-right: 26px; }
QComboBox[studioChevron="true"]::drop-down { border: none; width: 0; }
QComboBox[studioChevron="true"]::down-arrow { image: none; width: 0; height: 0; }
QComboBox[studioChevron="true"] QAbstractItemView { background: $surface; color: $text; border: 1px solid $border; padding: 4px; outline: none; selection-background-color: $selected; selection-color: $accent; }
QComboBox[studioChevron="true"] QAbstractItemView::item { min-height: 26px; padding: 4px 8px; }
QLabel#formIndicator, QDoubleSpinBox QLineEdit#spinEditor, QFrame#inspector QLineEdit#spinEditor, QComboBox QLineEdit#comboEditor { background: transparent; border: none; padding: 0; min-height: 0; }
QToolButton#formStep { background: transparent; border: none; border-radius: 3px; padding: 0; }
QToolButton#formStep:hover { background: $selected; }
QToolButton#formStep:pressed { background: $raised; }
QPushButton#transportPlay[compact="true"] { border-radius: 13px; }
QLabel#transportTime { font-size: 11px; color: $muted; }
QComboBox#transportSpeed { padding: 1px 22px 1px 4px; min-height: 20px; font-size: 11px; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { padding: 12px; margin: 3px 0; border-radius: 8px; color: $text; }
QListWidget::item:hover { background: $raised; }
QListWidget::item:selected { background: $selected; color: $accent; }
QListWidget::item:selected:focus { border: 1px solid $focus; }
QListWidget#playList::item { padding: 7px 6px; margin: 1px 0; font-size: 12px; }
QDockWidget::title { background: $raised; color: $text; padding: 8px; }
QDockWidget#globalQueue { background: $surface; border: 1px solid $border; }
QFrame#queueHeader { background: $surface; border-bottom: 1px solid $border; }
QWidget#queuePage { background: $surface; }
QLabel#queueTitle { font-size: 17px; font-weight: 700; }
QLabel#queueState { color: $accent; background: $selected; border-radius: 10px; padding: 5px 10px; font-size: 11px; font-weight: 600; }
QLabel#queueSection { color: $muted; font-size: 10px; font-weight: 600; letter-spacing: 1px; }
QPushButton#queueControl { background: transparent; border: none; }
QPushButton#queueControl:hover { background: $raised; }
QPushButton#queueCancel { background: transparent; color: $danger; border-color: $border; }
QPushButton#queueCancel:disabled { color: $muted; }
QListWidget#queueJobs { background: $input; border: 1px solid $border; border-radius: 8px; }
QListWidget#queueJobs::item { padding: 8px 10px; margin: 1px 3px; }
QTabWidget::pane { border: none; }
QTabBar::tab { min-width: 126px; background: $surface; color: $muted; padding: 8px 12px; font-weight: 600; border-radius: 6px; margin-right: 6px; border: 1px solid $border; }
QTabBar::tab:hover { color: $text; background: $raised; }
QTabBar::tab:disabled { color: $muted; }
QTabBar::tab:selected { color: $accent; background: $selected; border-color: $focus; }
QProgressBar { background: $border; border: none; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: $focus; border-radius: 4px; }
QSlider::groove:horizontal { height: 4px; background: $border; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; }
QSlider::handle:horizontal { background: $accent; width: 12px; margin: -5px 0; border-radius: 6px; }
QPlainTextEdit { background: $input; color: $muted; border: 1px solid $border; border-radius: 8px; padding: 10px; font-family: "DejaVu Sans Mono"; font-size: 11px; }
QScrollBar:vertical { background: $bg; width: 8px; }
QScrollBar::handle:vertical { background: $border; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: $bg; height: 14px; }
QScrollBar::handle:horizontal:disabled { background: $border; }
QScrollBar::handle:horizontal { background: $focus; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QMenu { background: $surface; color: $text; border: 1px solid $border; border-radius: 6px; padding: 4px; }
QMenu::item { padding: 7px 12px; border-radius: 4px; }
QMenu::item:selected { background: $selected; color: $accent; }
QMenu::item:disabled { color: $muted; }
QMenu::separator { height: 1px; background: $border; margin: 4px 8px; }
QToolTip { background: $surface; color: $text; border: 1px solid $focus; padding: 6px; }
QStatusBar { color: $muted; border-top: 1px solid $border; }
QLabel#error { color: $danger; }
QLabel#instruction { color: $accent; font-weight: 600; }
QLabel#caption { color: $muted; font-size: 12px; }
QMenuBar { background: $surface; padding: 2px; }
QMenuBar::item { background: transparent; padding: 4px 10px; }
QMenuBar::item:selected { background: $selected; color: $accent; }
QPushButton:focus, QPushButton#queueControl:focus, QPushButton#queueCancel:focus,
QPushButton#transportPlay:focus, QPushButton#primary:focus { border: 2px solid $focus; }
QPushButton#primary:focus, QPushButton#transportPlay:focus { border-color: $primary_text; }
QSlider::handle:horizontal:focus { border: 2px solid $text; }
QTabBar::tab:selected:focus { border-color: $accent; }
QDialogButtonBox QPushButton { min-width: 75px; }
''')


def stylesheet(mode='dark'):
    return _SHEET.substitute(LIGHT if mode == 'light' else DARK)


STYLE = stylesheet()
