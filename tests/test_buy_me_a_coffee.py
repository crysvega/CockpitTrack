"""UI checks for the Buy me a coffee footer link."""

from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

import app


def _qt_app() -> QApplication:
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


def test_coffee_icon_is_drawn_in_amber() -> None:
    _qt_app()
    pixmap = app.coffee_cup_pixmap()
    assert not pixmap.isNull()
    image = pixmap.toImage()
    amber_pixels = 0
    target = QColor(app.COFFEE_ICON_COLOR)
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if color.alpha() < 40:
                continue
            if abs(color.red() - target.red()) < 40 and color.red() > color.blue():
                amber_pixels += 1
    assert amber_pixels > 20


def test_coffee_button_opens_support_page() -> None:
    _qt_app()
    button = app.BuyMeACoffeeButton()
    assert button.text() == "Buy me a coffee"
    assert button.cursor().shape() == Qt.PointingHandCursor
    assert not button.icon().isNull()

    with patch.object(app.QDesktopServices, "openUrl", return_value=True) as opener:
        button.click()
        opener.assert_called_once()
        opened = opener.call_args[0][0]
        assert isinstance(opened, QUrl)
        assert opened.toString() == "https://buymeacoffee.com/CrysVega"


def test_main_window_shows_coffee_link() -> None:
    qt = _qt_app()
    window = app.FaceTrackerWindow()
    window.show()
    qt.processEvents()
    try:
        button = window.coffee_button
        assert button.text() == "Buy me a coffee"
        assert button.isVisible()
        assert window.findChild(app.BuyMeACoffeeButton) is button
        assert button.toolTip() == "Support CockpitTrack on Buy Me a Coffee"
    finally:
        window.close()
        qt.processEvents()
