"""Theme palette, global stylesheet inheritance, and rendered tab-contrast regression tests."""

from __future__ import annotations

import sys
from collections import Counter

import pytest
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QGroupBox,
    QLabel,
    QMainWindow,
    QStyleFactory,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from tango_posture.desktop_qt.theme import (
    COLOR_BASE,
    COLOR_BURGUNDY,
    COLOR_ELEVATED,
    COLOR_PANEL,
    COLOR_TEXT_DISABLED,
    COLOR_TEXT_PRIMARY,
    STYLESHEET,
    apply_theme,
)
from tango_posture.tutorial_rendering import STYLE as TUTORIAL_STYLE
from tango_posture.tutorial_rendering import render_tutorial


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

    disabled = QPalette.ColorGroup.Disabled
    assert (
        _contrast_ratio(
            palette.color(disabled, role.HighlightedText),
            palette.color(disabled, role.Highlight),
        )
        >= 4.5
    )
    assert _contrast_ratio(QColor(COLOR_TEXT_DISABLED), QColor(COLOR_ELEVATED)) >= 4.5
    assert _contrast_ratio(QColor(COLOR_TEXT_DISABLED), QColor(COLOR_PANEL)) >= 4.5

    assert "QTabWidget::pane" in STYLESHEET
    assert "QTabBar::tab" in STYLESHEET
    assert "QTabBar::tab:selected" in STYLESHEET


def _tab_label_contrast(img, rect, bg_sample: QColor) -> float:
    cy = rect.center().y()
    label_band = [
        img.pixelColor(x, y)
        for x in range(rect.left() + 10, max(rect.left() + 11, rect.right() - 10))
        for y in range(max(rect.top() + 5, cy - 4), min(rect.bottom() - 5, cy + 5))
    ]
    return max(_contrast_ratio(px, bg_sample) for px in label_band)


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
                max_contrast = _tab_label_contrast(img, rect, bg_sample)
                assert max_contrast >= 4.5, (
                    f"{style_name} tab[{idx}] text contrast {max_contrast:.2f} < 4.5 "
                    f"(bg={bg_sample.name()})"
                )
            win.close()

            # Negative control per (style, document_mode): intentionally invisible label must fail.
            bad_win = QMainWindow()
            bad_win.setStyleSheet(
                "QTabBar::tab { background-color: #EFEFEF; color: #F2EFEA; padding: 7px 14px; }"
            )
            bad_tabs = QTabWidget()
            bad_tabs.setDocumentMode(document_mode)
            bad_tabs.addTab(QWidget(), "Invisible")
            bad_win.setCentralWidget(bad_tabs)
            bad_win.resize(320, 140)
            bad_win.show()
            themed_qapp.processEvents()
            bad_tb = bad_tabs.tabBar()
            bad_img = bad_tb.grab().toImage()
            bad_rect = bad_tb.tabRect(0)
            bad_bg = bad_img.pixelColor(bad_rect.left() + 6, bad_rect.top() + 5)
            assert _tab_label_contrast(bad_img, bad_rect, bad_bg) < 4.5
            bad_win.close()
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
        assert _tab_label_contrast(tb_img, rect, t_bg) >= 4.5
    dialog.close()


def test_checked_checkbox_draws_visible_tick_and_groupbox_renders_cleanly(themed_qapp: QApplication):
    win = QMainWindow()
    win.setStyleSheet(STYLESHEET)
    container = QWidget()
    layout = QVBoxLayout(container)
    box = QGroupBox("Overlay options")
    box_layout = QVBoxLayout(box)
    checked_cb = QCheckBox("Enabled overlay")
    checked_cb.setChecked(True)
    unchecked_cb = QCheckBox("Disabled overlay")
    unchecked_cb.setChecked(False)
    box_layout.addWidget(checked_cb)
    box_layout.addWidget(unchecked_cb)
    layout.addWidget(box)
    win.setCentralWidget(container)
    win.resize(320, 160)
    win.show()
    themed_qapp.processEvents()

    chk_img = checked_cb.grab().toImage()
    unchk_img = unchecked_cb.grab().toImage()
    ind_w = min(20, chk_img.width())
    ind_h = min(chk_img.height(), unchk_img.height())
    diff_pixels = [
        (chk_img.pixelColor(x, y), unchk_img.pixelColor(x, y))
        for x in range(2, ind_w)
        for y in range(2, ind_h - 2)
    ]
    assert any(c1 != c2 for c1, c2 in diff_pixels), "Checked box looks identical to unchecked"
    bg_ind = unchk_img.pixelColor(ind_w // 2, ind_h // 2)
    assert max(_contrast_ratio(c1, bg_ind) for c1, _ in diff_pixels) >= 4.5

    box_img = box.grab().toImage()
    panel_bg = box_img.pixelColor(box_img.width() - 10, box_img.height() - 10)
    assert _relative_luminance(panel_bg) < 0.10
    win.close()


def test_help_manual_viewer_uses_dark_theme_with_wcag_contrast(themed_qapp: QApplication):
    viewer = QTextBrowser()
    viewer.setStyleSheet(STYLESHEET)
    viewer.document().setDefaultStyleSheet(TUTORIAL_STYLE)
    html_doc, _, _ = render_tutorial("# Tango Posture Manual\n\nReadable dark manual body text.")
    viewer.setHtml(html_doc)
    viewer.resize(480, 260)
    viewer.show()
    themed_qapp.processEvents()

    vp_img = viewer.viewport().grab().toImage()
    w, h = vp_img.width(), vp_img.height()
    grid = [
        vp_img.pixelColor(x, y)
        for x in range(0, w, 4)
        for y in range(0, h, 4)
    ]
    dominant_rgb, _ = Counter(
        (px.red(), px.green(), px.blue()) for px in grid
    ).most_common(1)[0]
    bg_px = QColor(*dominant_rgb)
    assert _relative_luminance(bg_px) < 0.08, f"Help manual rendered too bright: {bg_px.name()}"

    margin_px = vp_img.pixelColor(w - 8, h - 8)
    assert _relative_luminance(margin_px) < 0.08, (
        f"Help manual margin rendered too bright: {margin_px.name()}"
    )

    sample_pixels = [
        vp_img.pixelColor(x, y)
        for x in range(10, max(11, w - 10), 2)
        for y in range(10, max(11, h - 10), 2)
    ]
    assert max(_contrast_ratio(px, bg_px) for px in sample_pixels) >= 4.5
    viewer.close()
