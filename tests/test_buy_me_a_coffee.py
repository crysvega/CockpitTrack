"""Lightweight checks for the in-app Buy me a coffee link."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import QApplication, QPushButton

import app


def _qt_app() -> QApplication:
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


class BuyMeACoffeeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qt = _qt_app()

    def test_support_url_and_icon_exist(self) -> None:
        self.assertEqual(app.BUY_ME_A_COFFEE_URL, "https://buymeacoffee.com/CrysVega")
        self.assertEqual(app.BUY_ME_A_COFFEE_LABEL, "Buy me a coffee")
        self.assertTrue(app.COFFEE_ICON_PATH.is_file())
        icon = app.coffee_cup_icon(16)
        self.assertFalse(icon.isNull())
        self.assertFalse(icon.pixmap(16, 16).isNull())

    def test_open_uses_default_browser(self) -> None:
        with patch("app.QDesktopServices.openUrl", return_value=True) as open_url:
            self.assertTrue(app.open_buy_me_a_coffee())
        open_url.assert_called_once()
        opened = open_url.call_args[0][0]
        self.assertIsInstance(opened, QUrl)
        self.assertEqual(opened.toString(), "https://buymeacoffee.com/CrysVega")

    def test_main_window_shows_footer_link(self) -> None:
        window = app.FaceTrackerWindow()
        try:
            button = window.coffee_button
            self.assertIsInstance(button, QPushButton)
            self.assertEqual(button.objectName(), "coffeeLink")
            self.assertEqual(button.text(), "Buy me a coffee")
            self.assertEqual(button.cursor().shape(), Qt.PointingHandCursor)
            self.assertFalse(button.icon().isNull())
            with patch("app.QDesktopServices.openUrl", return_value=True) as open_url:
                button.click()
            open_url.assert_called_once()
            self.assertEqual(open_url.call_args[0][0].toString(), app.BUY_ME_A_COFFEE_URL)
        finally:
            window.close()
            window.deleteLater()
            self.qt.processEvents()


if __name__ == "__main__":
    unittest.main()
