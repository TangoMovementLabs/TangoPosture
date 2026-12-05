"""Theme palette, global stylesheet inheritance, and rendered tab-contrast regression tests."""

from __future__ import annotations

import sys

import pytest
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QMainWindow,
    QStyleFactory,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tango_posture.desktop_qt.theme import (
    COLOR_BASE,
    COLOR_BURGUNDY,
    COLOR_ELEVATED,
    COLOR_PANEL,
    COLOR_TEXT_PRIMARY,
    STYLESHEET,
    apply_theme,
)


def _channel_luminance(channel_255: int) -> float:
    srgb = channel_255 / 255.0
    return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4


def _relative_luminance(color: QColor) -> float:
    return (
        0.2126 * _channel_luminance(color.red())
        + 0.7152 * _channel_luminance(color.green())
        + 0.0722 * _channel_luminance(color.blue())
    )


def _contrast_ratio(first: QColor, second: QColor) -> float:
    lum_a = _relative_luminance(first)
    lum_b = _relative_luminance(second)
    bright, dark = max(lum_a, lum_b), min(lum_a, lum_b)
    return (bright + 0.05) / (dark + 0.05)


@pytest.fixture(scope="module")
def themed_qapp():
    app = QApplication.instance() or QApplication(["TangoPosture", "-platform", "offscreen"])
    assert isinstance(app, QApplication)
    apply_theme(app)
    return app


def test_apply_theme_sets_complete_dark_palette_and_fusion_style(themed_qapp: QApplication):
    palette = themed_qapp.palette()
    role = QPalette.ColorRole

    if sys.platform == "win32":
        assert themed_qapp.style().objectName().lower() == "fusion"

    assert palette.color(role.Window).name().lower() == COLOR_BASE.lower()
    assert palette.color(role.Base).name().lower() == COLOR_BASE.lower()
    assert palette.color(role.AlternateBase).name().lower() == COLOR_PANEL.lower()
    assert palette.color(role.Button).name().lower() == COLOR_ELEVATED.lower()
    assert palette.color(role.WindowText).name().lower() == COLOR_TEXT_PRIMARY.lower()
    assert palette.color(role.Text).name().lower() == COLOR_TEXT_PRIMARY.lower()
    assert palette.color(role.Highlight).name().lower() == COLOR_BURGUNDY.lower()

    # Windows default light-mode 3D bevels must never remain pale (#efefef/#ffffff).
    for bevel_role in (role.Light, role.Midlight, role.Mid, role.Dark, role.Shadow):
        bevel = palette.color(bevel_role)
        assert _relative_luminance(bevel) < 0.15, f"{bevel_role.name} remained light: {bevel.name()}"

    assert "QTabWidget::pane" in STYLESHEET
    assert "QTabBar::tab" in STYLESHEET
    assert "QTabBar::tab:selected" in STYLESHEET


@pytest.mark.parametrize("document_mode", [False, True])
def test_tabs_render_with_dark_surfaces_and_wcag_contrast(
    themed_qapp: QApplication, document_mode: bool
):
    candidate_styles = [
        name
        for name in QStyleFactory.keys()  # noqa: SIM118
        if name in ("Fusion", "windows11", "windowsvista")
    ] or [themed_qapp.style().objectName()]

    original_style = themed_qapp.style().objectName()
    try:
        for style_name in candidate_styles:
            themed_qapp.setStyle(style_name)
            apply_theme(themed_qapp) if style_name.lower() == "fusion" else None

            win = QMainWindow()
            win.setStyleSheet(STYLESHEET)
            tabs = QTabWidget()
            tabs.setDocumentMode(document_mode)
            tabs.addTab(QWidget(), "Insights")
            tabs.addTab(QWidget(), "Report")
            tabs.addTab(QWidget(), "Couple evidence")
            win.setCentralWidget(tabs)
            win.resize(520, 240)
            win.show()
            themed_qapp.processEvents()

            tab_bar = tabs.tabBar()
            img = tab_bar.grab().toImage()

            selected_bg = img.pixelColor(tab_bar.tabRect(0).left() + 6, tab_bar.tabRect(0).top() + 5)
            unselected_bg = img.pixelColor(
                tab_bar.tabRect(1).left() + 6, tab_bar.tabRect(1).top() + 5
            )
            assert selected_bg.name().lower() != unselected_bg.name().lower()

            for idx, bg_sample in ((0, selected_bg), (1, unselected_bg), (2, unselected_bg)):
                rect = tab_bar.tabRect(idx)
                assert _relative_luminance(bg_sample) < 0.12, (
                    f"{style_name} tab[{idx}] background too bright: {bg_sample.name()}"
                )
                interior = [
                    img.pixelColor(x, y)
                    for x in range(rect.left() + 6, rect.right() - 6)
                    for y in range(rect.top() + 4, rect.bottom() - 4)
                ]
                max_contrast = max(_contrast_ratio(px, bg_sample) for px in interior)
                assert max_contrast >= 4.5, (
                    f"{style_name} tab[{idx}] text contrast {max_contrast:.2f} < 4.5 "
                    f"(bg={bg_sample.name()})"
                )
            win.close()
    finally:
        themed_qapp.setStyle(original_style)
        apply_theme(themed_qapp)


def test_standalone_dialog_and_tabs_render_dark_under_palette(themed_qapp: QApplication):
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    label = QLabel("Dialog contrast check")
    tabs = QTabWidget()
    tabs.addTab(QWidget(), "Tab One")
    tabs.addTab(QWidget(), "Tab Two")
    layout.addWidget(label)
    layout.addWidget(tabs)
    dialog.resize(320, 180)
    dialog.show()
    themed_qapp.processEvents()

    img = dialog.grab().toImage()
    bg_px = img.pixelColor(4, 4)
    assert _relative_luminance(bg_px) < 0.05
    text_pixels = [img.pixelColor(x, y) for x in range(8, 280, 2) for y in range(8, 40, 2)]
    assert max(_contrast_ratio(px, bg_px) for px in text_pixels) >= 4.5

    tb = tabs.tabBar()
    tb_img = tb.grab().toImage()
    for idx in range(tabs.count()):
        rect = tb.tabRect(idx)
        t_bg = tb_img.pixelColor(rect.left() + 6, rect.top() + 5)
        assert _relative_luminance(t_bg) < 0.12, f"Unstyled tab[{idx}] too bright: {t_bg.name()}"
        t_pixels = [
            tb_img.pixelColor(x, y)
            for x in range(rect.left() + 6, rect.right() - 6)
            for y in range(rect.top() + 4, rect.bottom() - 4)
        ]
        assert max(_contrast_ratio(px, t_bg) for px in t_pixels) >= 4.5
    dialog.close()
