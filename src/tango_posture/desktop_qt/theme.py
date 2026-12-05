"""Design tokens and stylesheet for the TangoPosture Qt desktop application."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

COLOR_BASE = "#15191F"
COLOR_PANEL = "#272E38"
COLOR_ELEVATED = "#323B47"
COLOR_BORDER = "#3D4755"
COLOR_BURGUNDY = "#772D43"
COLOR_BURGUNDY_HOVER = "#8F3651"
COLOR_COPPER = "#C99572"
COLOR_COPPER_HOVER = "#D6A685"
COLOR_TEXT_PRIMARY = "#F2EFEA"
COLOR_TEXT_MUTED = "#9BA3AF"
COLOR_DANGER = "#D9534F"
COLOR_SUCCESS = "#4CAE4C"
COLOR_WARNING = "#F0AD4E"


def apply_theme(app: QApplication) -> None:
    # The native Windows widget style can paint light surfaces independently of the palette.
    if sys.platform == "win32":
        app.setStyle("Fusion")

    style_hints = app.styleHints()
    if (
        style_hints is not None
        and hasattr(style_hints, "setColorScheme")
        and hasattr(Qt, "ColorScheme")
    ):
        style_hints.setColorScheme(Qt.ColorScheme.Dark)

    palette = QPalette(QColor(COLOR_ELEVATED), QColor(COLOR_BASE))
    role = QPalette.ColorRole
    for color_role, color in {
        role.Window: COLOR_BASE,
        role.WindowText: COLOR_TEXT_PRIMARY,
        role.Base: COLOR_BASE,
        role.AlternateBase: COLOR_PANEL,
        role.Text: COLOR_TEXT_PRIMARY,
        role.BrightText: "#FFFFFF",
        role.Button: COLOR_ELEVATED,
        role.ButtonText: COLOR_TEXT_PRIMARY,
        role.Light: "#465262",
        role.Midlight: "#3B4554",
        role.Mid: "#2C3440",
        role.Dark: "#1B2028",
        role.Shadow: "#0E1116",
        role.Highlight: COLOR_BURGUNDY,
        role.HighlightedText: "#FFFFFF",
        role.ToolTipBase: COLOR_PANEL,
        role.ToolTipText: COLOR_TEXT_PRIMARY,
        role.PlaceholderText: COLOR_TEXT_MUTED,
        role.Link: COLOR_COPPER,
        role.LinkVisited: COLOR_COPPER_HOVER,
    }.items():
        palette.setColor(color_role, QColor(color))
    for color_role in (role.WindowText, role.Text, role.ButtonText, role.HighlightedText):
        palette.setColor(QPalette.ColorGroup.Disabled, color_role, QColor(COLOR_TEXT_MUTED))
    palette.setColor(QPalette.ColorGroup.Disabled, role.Highlight, QColor(COLOR_ELEVATED))
    app.setPalette(palette)


STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {COLOR_BASE};
    color: {COLOR_TEXT_PRIMARY};
}}

QWidget {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    color: {COLOR_TEXT_PRIMARY};
}}

/* Surface panels & cards */
QFrame.card, QFrame#navRail, QFrame#statusStrip {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
}}

QFrame#navRail {{
    border-radius: 0px;
    border-top: none;
    border-bottom: none;
    border-left: none;
    background-color: {COLOR_PANEL};
}}

QFrame#statusStrip {{
    border-radius: 0px;
    border-bottom: none;
    border-left: none;
    border-right: none;
    background-color: {COLOR_PANEL};
}}

QLabel {{
    background: transparent;
}}

QLabel.title {{
    font-size: 18px;
    font-weight: bold;
    color: {COLOR_TEXT_PRIMARY};
}}

QLabel.subtitle {{
    font-size: 12px;
    color: {COLOR_TEXT_MUTED};
}}

QLabel.badge {{
    background-color: {COLOR_ELEVATED};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 11px;
}}

/* Push Buttons */
QPushButton {{
    background-color: {COLOR_ELEVATED};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 6px 14px;
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {COLOR_BORDER};
    border-color: {COLOR_COPPER};
}}

QPushButton:pressed {{
    background-color: {COLOR_BASE};
}}

QPushButton:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

QPushButton:disabled {{
    background-color: {COLOR_PANEL};
    border-color: {COLOR_BORDER};
    color: #636B78;
}}

QPushButton.primary {{
    background-color: {COLOR_BURGUNDY};
    border-color: {COLOR_BURGUNDY};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton.primary:hover {{
    background-color: {COLOR_BURGUNDY_HOVER};
    border-color: {COLOR_BURGUNDY_HOVER};
}}

QPushButton.accent {{
    background-color: {COLOR_COPPER};
    border-color: {COLOR_COPPER};
    color: #1A1F26;
    font-weight: 600;
}}

QPushButton.accent:hover {{
    background-color: {COLOR_COPPER_HOVER};
    border-color: {COLOR_COPPER_HOVER};
}}

QPushButton.danger {{
    background-color: {COLOR_DANGER};
    border-color: {COLOR_DANGER};
    color: #FFFFFF;
}}

/* Navigation Rail Buttons */
QPushButton.nav-btn {{
    text-align: left;
    padding: 10px 12px;
    border: none;
    border-radius: 4px;
    background-color: transparent;
    font-size: 13px;
    font-weight: 500;
    color: {COLOR_TEXT_MUTED};
}}

QPushButton.nav-btn:hover {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
}}

QPushButton.nav-btn:checked {{
    background-color: {COLOR_BURGUNDY};
    border-left: 3px solid {COLOR_COPPER};
    padding-left: 11px;
    color: #FFFFFF;
    font-weight: 600;
}}

/* Input Fields */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {COLOR_BASE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 6px 10px;
    color: {COLOR_TEXT_PRIMARY};
    selection-background-color: {COLOR_BURGUNDY};
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {COLOR_COPPER};
}}

QComboBox {{
    background-color: {COLOR_BASE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 5px 10px;
    color: {COLOR_TEXT_PRIMARY};
}}

QComboBox:focus {{
    border: 1px solid {COLOR_COPPER};
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_BORDER};
    selection-background-color: {COLOR_BURGUNDY};
    selection-color: #FFFFFF;
    color: {COLOR_TEXT_PRIMARY};
}}

QMenu {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_BORDER};
    color: {COLOR_TEXT_PRIMARY};
}}

QMenu::item:selected {{
    background-color: {COLOR_BURGUNDY};
    color: #FFFFFF;
}}

QMenu::item:disabled {{
    color: {COLOR_TEXT_MUTED};
}}

/* Checkboxes */
QCheckBox {{
    spacing: 8px;
    color: {COLOR_TEXT_PRIMARY};
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid {COLOR_BORDER};
    background-color: {COLOR_BASE};
}}

QCheckBox::indicator:checked {{
    background-color: {COLOR_BURGUNDY};
    border-color: {COLOR_BURGUNDY};
}}

QCheckBox::indicator:focus {{
    border: 2px solid {COLOR_TEXT_PRIMARY};
}}

/* ScrollBars */
QScrollBar:vertical {{
    background-color: {COLOR_BASE};
    width: 10px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background-color: {COLOR_ELEVATED};
    border-radius: 4px;
    min-height: 24px;
    margin: 2px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {COLOR_COPPER};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    background-color: {COLOR_BASE};
    height: 10px;
    margin: 0px;
}}

QScrollBar::handle:horizontal {{
    background-color: {COLOR_ELEVATED};
    border-radius: 4px;
    min-width: 24px;
    margin: 2px;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* Tables and Trees */
QTableWidget, QTreeWidget, QListView {{
    background-color: {COLOR_BASE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    gridline-color: {COLOR_BORDER};
    color: {COLOR_TEXT_PRIMARY};
    selection-background-color: {COLOR_BURGUNDY};
    selection-color: #FFFFFF;
}}

QHeaderView::section {{
    background-color: {COLOR_PANEL};
    border: none;
    border-bottom: 1px solid {COLOR_BORDER};
    border-right: 1px solid {COLOR_BORDER};
    padding: 6px;
    font-weight: 600;
    color: {COLOR_TEXT_MUTED};
}}

/* Progress Bar */
QProgressBar {{
    background-color: {COLOR_BASE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    text-align: center;
    color: {COLOR_TEXT_PRIMARY};
}}

QProgressBar::chunk {{
    background-color: {COLOR_BURGUNDY};
    border-radius: 3px;
}}

/* Tabs & Scroll Areas */
QTabWidget::pane {{
    background-color: {COLOR_BASE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    top: -1px;
}}

QFrame.card QTabWidget::pane {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    top: -1px;
}}

QTabBar {{
    background-color: transparent;
}}

QTabBar::tab {{
    background-color: {COLOR_PANEL};
    color: #D0D6DF;
    border: 1px solid {COLOR_BORDER};
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 7px 14px;
    margin-right: 2px;
    font-weight: 500;
}}

QTabBar::tab:hover {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
    border-color: {COLOR_COPPER};
}}

QTabBar::tab:selected {{
    background-color: {COLOR_BURGUNDY};
    color: #FFFFFF;
    border: 1px solid {COLOR_BURGUNDY};
    border-bottom: 2px solid {COLOR_COPPER};
    font-weight: 600;
}}

QTabBar::tab:selected:hover {{
    background-color: {COLOR_BURGUNDY_HOVER};
    color: #FFFFFF;
    border-color: {COLOR_BURGUNDY_HOVER};
    border-bottom: 2px solid {COLOR_COPPER_HOVER};
}}

QTabBar::tab:disabled {{
    background-color: {COLOR_BASE};
    color: #7C8594;
    border-color: {COLOR_BORDER};
}}

QTabBar QToolButton {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 3px;
}}

QTabBar QToolButton:hover {{
    background-color: {COLOR_BORDER};
    border-color: {COLOR_COPPER};
}}

QTabBar QToolButton:disabled {{
    background-color: {COLOR_PANEL};
    color: #636B78;
    border-color: {COLOR_BORDER};
}}

QScrollArea {{
    background-color: transparent;
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}

/* Group Boxes, Radio Buttons, ToolButtons, Tooltips, Dialogs, Splitters, Sliders */
QGroupBox {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: {COLOR_COPPER};
    background-color: {COLOR_BASE};
}}

QRadioButton {{
    spacing: 8px;
    color: {COLOR_TEXT_PRIMARY};
}}

QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 8px;
    border: 1px solid {COLOR_BORDER};
    background-color: {COLOR_BASE};
}}

QRadioButton::indicator:checked {{
    background-color: {COLOR_BURGUNDY};
    border: 2px solid {COLOR_COPPER};
}}

QToolButton {{
    background-color: {COLOR_ELEVATED};
    border: 1px solid {COLOR_BORDER};
    border-radius: 4px;
    padding: 4px 8px;
    color: {COLOR_TEXT_PRIMARY};
}}

QToolButton:hover {{
    background-color: {COLOR_BORDER};
    border-color: {COLOR_COPPER};
}}

QToolTip {{
    background-color: {COLOR_PANEL};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_COPPER};
    padding: 4px 8px;
}}

QMessageBox {{
    background-color: {COLOR_BASE};
    color: {COLOR_TEXT_PRIMARY};
}}

QSplitter::handle {{
    background-color: {COLOR_BORDER};
}}

QSplitter::handle:hover {{
    background-color: {COLOR_COPPER};
}}

QSlider::groove:horizontal {{
    background-color: {COLOR_ELEVATED};
    height: 6px;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background-color: {COLOR_COPPER};
    border: 1px solid {COLOR_TEXT_PRIMARY};
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}

QSlider::sub-page:horizontal {{
    background-color: {COLOR_BURGUNDY};
    border-radius: 3px;
}}
"""
