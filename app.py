"""CockpitTrack PySide6 desktop app."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from filters import AXES, PoseFilter
from opentrack_udp import OpenTrackUDP
from tracker import (
    IP_RESOLUTION_MODES,
    POSE_HOLD_S,
    RESOLUTION_MODES,
    FaceTracker,
    apply_ip_resolution,
    list_cameras,
    normalize_ip_resolution,
    pose_hold_active,
    validate_stream_url,
)

APP_NAME = "CockpitTrack"
APP_VERSION = "1.1.0"
FROZEN = bool(getattr(sys, "frozen", False))
BUY_ME_A_COFFEE_URL = "https://buymeacoffee.com/CrysVega"
COFFEE_ICON_COLOR = "#F0C14B"
COFFEE_ICON_HOVER = "#FFD978"


def resource_root() -> Path:
    """Folder that holds bundled data (models, icon)."""
    if FROZEN:
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def user_data_dir() -> Path:
    """Installed builds keep settings in %LOCALAPPDATA%\\CockpitTrack; source runs use the project folder."""
    if FROZEN:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(base) / APP_NAME
        path.mkdir(parents=True, exist_ok=True)
        return path
    return Path(__file__).resolve().parent


ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = resource_root()
CONFIG_PATH = user_data_dir() / "config.json"
LOG_PATH = (user_data_dir() / "cockpittrack.log") if FROZEN else (ROOT / "facetracker.log")
ICON_PATH = RESOURCE_ROOT / "CockpitTrack.ico"

VK_F9 = 0x78
PREVIEW_W = 640
PREVIEW_H = 480
RIGHT_W = 380

DEFAULT_CONFIG = {
    "camera_index": 0,
    "udp_host": "127.0.0.1",
    "udp_port": 4242,
    "smoothing": 25,
    "deadzone": 0.35,
    "sensitivity": {"yaw": 1.0, "pitch": 1.0, "roll": 1.0},
    "gain": {"x": 1.0, "y": 1.0, "z": 1.0, "yaw": 1.0, "pitch": 1.0, "roll": 1.0},
    "invert": {"x": False, "y": False, "z": False, "yaw": False, "pitch": False, "roll": False},
    "mirror_preview": True,
    "camera_tilt_deg": 0.0,
    "center_crop": 0.70,
    "resolution": [640, 480],
    "camera_source": "usb",
    "ip_camera_url": "",
    "ip_resolution": "auto",
}

STYLE = """
QWidget { background: #12151C; color: #E8EEF7; font-family: "Segoe UI"; font-size: 13px; }
QLabel { background: transparent; }
QFrame#card, QFrame#sidebar, QFrame#pill, QFrame#telemetry {
    background: #1B202B;
    border: 1px solid #283042;
    border-radius: 12px;
}
QFrame#preview {
    background: #0C0F14;
    border: 1px solid #283042;
    border-radius: 14px;
}
QTabWidget::pane { border: none; background: transparent; }
QTabBar::tab {
    background: #161B24;
    color: #9AA6B8;
    border: 1px solid #283042;
    padding: 8px 18px;
    margin-right: 4px;
    border-radius: 8px;
}
QTabBar::tab:selected {
    background: #12303A;
    color: #22D3EE;
    border: 1px solid #00B4D8;
}
QComboBox, QLineEdit {
    background: #12151C;
    border: 1px solid #283042;
    border-radius: 8px;
    padding: 6px 10px;
    color: #E8EEF7;
    min-height: 22px;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #1B202B;
    color: #E8EEF7;
    selection-background-color: #12303A;
    border: 1px solid #283042;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #2A3344;
    border-radius: 3px;
}
QSlider::sub-page:horizontal { background: #00B4D8; border-radius: 3px; }
QSlider::handle:horizontal {
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #22D3EE;
}
QPushButton#primary {
    background: #00B4D8;
    color: #041016;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-size: 15px;
    font-weight: 600;
}
QPushButton#primary:hover { background: #22D3EE; }
QPushButton#outline {
    background: transparent;
    color: #E8EEF7;
    border: 1px solid #3A465C;
    border-radius: 10px;
    padding: 10px;
    font-size: 14px;
}
QPushButton#ghost {
    background: #161B24;
    color: #E8EEF7;
    border: 1px solid #283042;
    border-radius: 8px;
    padding: 8px 12px;
}
QPushButton#coffeeLink {
    background: transparent;
    color: #C5CEDB;
    border: none;
    border-radius: 6px;
    padding: 3px 6px 3px 2px;
    font-size: 12px;
    font-weight: 500;
    text-align: left;
}
QPushButton#coffeeLink:hover {
    color: #F4F7FB;
    background: #1A2030;
}
QPushButton#coffeeLink:pressed {
    color: #FFD978;
}
QCheckBox { spacing: 8px; background: transparent; }
QCheckBox::indicator {
    width: 38px;
    height: 20px;
    border-radius: 10px;
    background: #2A3344;
}
QCheckBox::indicator:checked { background: #00B4D8; }
"""


def load_config() -> dict:
    data = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = {}
        if isinstance(saved, dict):
            for key, value in saved.items():
                if key in ("sensitivity", "gain", "invert") and isinstance(value, dict):
                    data[key].update(value)
                else:
                    data[key] = value
    return data


def save_config(data: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def coffee_cup_pixmap(size: int = 16, color: str = COFFEE_ICON_COLOR) -> QPixmap:
    """Draw a small outline coffee cup so the icon stays crisp without emoji fonts."""
    dpr = 2
    pixmap = QPixmap(size * dpr, size * dpr)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.scale(float(dpr), float(dpr))
    pen = QPen(QColor(color))
    pen.setWidthF(1.2)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    steam = QPainterPath()
    steam.moveTo(5.35, 4.35)
    steam.cubicTo(4.55, 3.45, 6.15, 2.85, 5.35, 1.7)
    steam.moveTo(8.15, 4.35)
    steam.cubicTo(7.35, 3.45, 8.95, 2.85, 8.15, 1.7)
    painter.drawPath(steam)

    cup = QPainterPath()
    cup.moveTo(3.05, 5.7)
    cup.lineTo(10.15, 5.7)
    cup.lineTo(9.55, 12.05)
    cup.quadTo(9.4, 13.25, 8.15, 13.25)
    cup.lineTo(5.05, 13.25)
    cup.quadTo(3.8, 13.25, 3.65, 12.05)
    cup.closeSubpath()
    painter.drawPath(cup)

    handle = QPainterPath()
    handle.moveTo(10.05, 7.15)
    handle.cubicTo(13.35, 7.15, 13.35, 11.15, 9.85, 11.15)
    painter.drawPath(handle)

    painter.end()
    pixmap.setDevicePixelRatio(dpr)
    return pixmap


def coffee_cup_icon(color: str = COFFEE_ICON_COLOR) -> QIcon:
    return QIcon(coffee_cup_pixmap(16, color))


def open_buy_me_a_coffee() -> bool:
    """Open the Buy Me a Coffee page in the user's default browser."""
    return bool(QDesktopServices.openUrl(QUrl(BUY_ME_A_COFFEE_URL)))


QUICK_GUIDE_HTML = r"""
<h2 style="color:#22D3EE; margin-top:0;">CockpitTrack 1.1.0 &mdash; Quick Start Guide</h2>
<p>CockpitTrack turns a standard USB webcam, or your phone over Wi-Fi, into 6DoF head tracking for flight simulators.
It sends your head position and rotation to OpenTrack, and OpenTrack passes it on to your simulator.</p>

<h3 style="color:#22D3EE;">1. Configure OpenTrack</h3>
<ul>
<li>Install and open OpenTrack.</li>
<li>Set <b>Input</b> to <b>UDP over network</b> (Port <b>4242</b>).</li>
<li>Set <b>Output</b> to <b>freetrack 2.0 Enhanced</b>.</li>
<li>Click <b>Start</b>.</li>
</ul>

<h3 style="color:#22D3EE;">2. Start CockpitTrack</h3>
<ul>
<li>Select your USB camera and a resolution. Any standard USB webcam works.</li>
<li>On 60 FPS cameras, startup (MSMF) and resolution changes take about 20&ndash;30 seconds. This is normal.</li>
<li>Click <b>Start Tracking</b>.</li>
</ul>

<h3 style="color:#22D3EE;">Using your phone over Wi-Fi (IP camera)</h3>
<ul>
<li>Install <b>DroidCam</b> (iPhone or Android) or <b>IP Webcam</b> (Android) on your phone and start its Wi-Fi / server mode.</li>
<li>In the <b>Camera</b> tab, set <b>Camera Source</b> to <b>IP / Wi-Fi Stream</b>.</li>
<li>Type the stream URL shown by the phone app in <b>Stream URL</b>:<br>
DroidCam: <code>http://&lt;phone-ip&gt;:4747/video</code><br>
IP Webcam: <code>http://&lt;phone-ip&gt;:8080/video</code></li>
<li><b>Stream Resolution</b>: with DroidCam, pick a size such as <b>640 × 480</b> and CockpitTrack adds
<code>?640x480</code> to the URL for you (for example <code>http://&lt;phone-ip&gt;:4747/video?640x480</code>).
<b>Auto (App / URL)</b> uses the URL exactly as typed. If tracking is running, changing it reconnects the stream.</li>
<li>Click <b>Start Tracking</b>. RTSP streams (<code>rtsp://...</code>) also work.</li>
<li>Use 5 GHz Wi-Fi and keep the phone and this PC on the same network for the lowest latency.</li>
</ul>

<h3 style="color:#22D3EE;">3. Recenter and Tune</h3>
<ul>
<li>Look straight at the center of your monitor and press <b>F9</b>, or click <b>Recenter (F9)</b>.
F9 is a global hotkey, so it also works while in-game.</li>
<li><b>OpenTrack tip</b>: In some setups you may also need to bind <b>F9</b> as the
<b>Center</b> shortcut in OpenTrack (<b>Options &rarr; Shortcuts &rarr; Center</b>) so both
CockpitTrack and OpenTrack recenter together.</li>
<li><b>Camera Tilt (&deg;)</b>: use this if your camera sits above (<b>+</b>) or below (<b>&minus;</b>) eye level.
It prevents the view from rolling when you turn your head.</li>
<li><b>Center Crop (%)</b>: narrows the image to focus on your face.</li>
<li><b>Tracking</b> tab: adjust smoothing and deadzone.</li>
<li><b>Axes</b> tab: adjust axis gains and invert axes.</li>
</ul>

<h3 style="color:#22D3EE;">4. Launch Your Sim</h3>
<ul>
<li>Supported sims include DCS World, MSFS, IL-2 and BMS.</li>
<li>Keep OpenTrack and CockpitTrack running before you launch the simulator.</li>
<li>Head tracking is detected automatically.</li>
</ul>

<h3 style="color:#22D3EE;">Settings and Troubleshooting</h3>
<ul>
<li>Installed settings are saved in <b>%LOCALAPPDATA%\CockpitTrack\config.json</b>.</li>
<li>If a camera does not support 60 FPS, Windows automatically uses its closest supported rate.</li>
</ul>
"""


class BuyMeACoffeeButton(QPushButton):
    """Subtle footer link with a drawn coffee-cup icon."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Buy me a coffee", parent)
        self.setObjectName("coffeeLink")
        self.setCursor(Qt.PointingHandCursor)
        self.setFlat(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setIconSize(QPixmap(16, 16).size())
        self.setIcon(coffee_cup_icon())
        self.setToolTip("Support CockpitTrack on Buy Me a Coffee")
        self.setAccessibleName("Buy me a coffee")
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.clicked.connect(open_buy_me_a_coffee)

    def enterEvent(self, event) -> None:
        self.setIcon(coffee_cup_icon(COFFEE_ICON_HOVER))
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.setIcon(coffee_cup_icon())
        super().leaveEvent(event)


class QuickGuideDialog(QDialog):
    """Dark-themed modal dialog showing the English quick start guide."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CockpitTrack Quick Guide")
        self.setModal(True)
        if ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.resize(680, 620)
        self.setMinimumSize(520, 420)
        self.setStyleSheet(
            "QDialog { background: #12151C; }"
            "QTextBrowser { background: #1B202B; color: #E8EEF7; border: 1px solid #283042;"
            " border-radius: 12px; padding: 14px; font-family: 'Segoe UI'; font-size: 14px; }"
            "QScrollBar:vertical { background: #161B24; width: 10px; margin: 2px; border-radius: 5px; }"
            "QScrollBar::handle:vertical { background: #3A465C; min-height: 30px; border-radius: 4px; }"
            "QScrollBar::handle:vertical:hover { background: #22D3EE; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)
        self.guide_view = QTextBrowser()
        self.guide_view.setOpenExternalLinks(False)
        self.guide_view.setHtml(QUICK_GUIDE_HTML)
        lay.addWidget(self.guide_view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("outline")
        close_btn.setMinimumWidth(120)
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)


class TrackingWorker(threading.Thread):
    def __init__(self, app: "FaceTrackerWindow") -> None:
        super().__init__(daemon=True)
        self.app = app
        self.stop_event = threading.Event()

    def run(self) -> None:
        tracker = self.app.tracker
        fps_t = time.perf_counter()
        frames = 0
        fps = 0.0
        last_valid_time = None
        last_valid_pose = None
        last_preview = 0.0
        preview_interval = 1.0 / 25.0
        try:
            while not self.stop_event.is_set():
                now_preview = time.perf_counter()
                want_preview = (now_preview - last_preview) >= preview_interval
                sample = tracker.read(draw_overlay=want_preview)
                now = time.perf_counter()
                frames += 1
                if now - fps_t >= 0.5:
                    fps = frames / (now - fps_t)
                    frames = 0
                    fps_t = now
                pose = None
                holding = False
                if sample.face_found:
                    raw = sample.as_dict()
                    with self.app.lock:
                        pose = self.app.pose_filter.apply(raw, now, sample.rotation)
                        self.app.last_pose = pose
                    self.app.udp.send((pose["x"], pose["y"], pose["z"], pose["yaw"], pose["pitch"], pose["roll"]))
                    last_valid_pose = pose
                    last_valid_time = now
                elif last_valid_pose is not None and pose_hold_active(False, last_valid_time, now, POSE_HOLD_S):
                    pose = last_valid_pose
                    holding = True
                    self.app.udp.send((pose["x"], pose["y"], pose["z"], pose["yaw"], pose["pitch"], pose["roll"]))
                with self.app.lock:
                    if want_preview and sample.frame is not None:
                        self.app.latest_frame = sample.frame
                        last_preview = now
                    self.app.face_found = sample.face_found
                    self.app.pose_holding = holding
                    self.app.fps = fps
                    if pose is not None:
                        self.app.display_pose = pose
        except Exception:
            logging.exception("Tracking thread failed")
            with self.app.lock:
                self.app.worker_error = traceback.format_exc()


class BalanceBar(QWidget):
    def __init__(self, color: str) -> None:
        super().__init__()
        self.color = QColor(color)
        self.value = 0.0
        self.span = 30.0
        self.setFixedHeight(8)
        self.setMinimumWidth(70)

    def set_value(self, value: float, span: float) -> None:
        self.value = float(value)
        self.span = max(span, 1e-6)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0, 2, self.width(), 4)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#2A3344"))
        painter.drawRoundedRect(rect, 2, 2)
        mid = self.width() / 2
        ratio = max(-1.0, min(1.0, self.value / self.span))
        painter.setBrush(self.color)
        if ratio >= 0:
            painter.drawRoundedRect(QRectF(mid, 2, mid * ratio, 4), 2, 2)
        else:
            painter.drawRoundedRect(QRectF(mid + mid * ratio, 2, -mid * ratio, 4), 2, 2)
        painter.setBrush(QColor("#E8EEF7"))
        painter.drawEllipse(QPoint(int(mid), 4), 2, 2)


class FaceTrackerWindow(QWidget):
    cameras_ready = Signal(object)
    tracking_opened = Signal(object)
    resolution_done = Signal(int, int, object)
    ip_resolution_done = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        if ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.setStyleSheet(STYLE)
        self.resize(1100, 760)
        self.setMinimumSize(1080, 740)

        self.config_data = load_config()
        self.lock = threading.Lock()
        self.tracker = FaceTracker(int(self.config_data.get("camera_index", 0)))
        self.pose_filter = PoseFilter()
        self.udp = OpenTrackUDP(
            str(self.config_data.get("udp_host", "127.0.0.1")),
            int(self.config_data.get("udp_port", 4242)),
        )
        self._apply_filter_config()

        self.worker: TrackingWorker | None = None
        self.latest_frame = None
        self.face_found = False
        self.pose_holding = False
        self.fps = 0.0
        self.display_pose = {axis: 0.0 for axis in AXES}
        self.last_pose = None
        self.worker_error = None
        self.cameras: list[tuple[int, str]] = []
        self._f9_down = False
        self.tracking = False
        self._resolution_switching = False
        self._ready_to_save = False
        self.badge_text = "Stopped"

        self.cameras_ready.connect(self._on_cameras_ready)
        self.tracking_opened.connect(self._on_tracking_opened)
        self.resolution_done.connect(self._finish_resolution_switch)
        self.ip_resolution_done.connect(self._finish_ip_resolution_switch)

        self._build_ui()
        self._ready_to_save = True
        self._dirty = False
        QTimer.singleShot(150, self.refresh_cameras)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._ui_tick)
        self.timer.start(33)

    def _apply_filter_config(self) -> None:
        cfg = self.config_data
        self.pose_filter.set_smoothing(float(cfg.get("smoothing", 25)))
        deadzone = float(cfg.get("deadzone", 0.35))
        self.pose_filter.deadzone_deg = deadzone
        self.pose_filter.deadzone_cm = max(0.0, deadzone * 0.35)
        gain = dict(cfg.get("gain", {}))
        sensitivity = cfg.get("sensitivity", {})
        for axis in ("yaw", "pitch", "roll"):
            if axis in sensitivity:
                gain[axis] = float(sensitivity.get(axis, gain.get(axis, 1.0)))
        self.pose_filter.gain = {axis: float(gain.get(axis, 1.0)) for axis in AXES}
        invert = cfg.get("invert", {})
        self.pose_filter.invert = {axis: bool(invert.get(axis, False)) for axis in AXES}
        self.pose_filter.camera_tilt_deg = float(cfg.get("camera_tilt_deg", 0.0))
        self.tracker.camera_tilt_deg = self.pose_filter.camera_tilt_deg
        self.tracker.center_crop = float(cfg.get("center_crop", 0.70))
        self.tracker.resolution = self._config_resolution(cfg)

    def _config_resolution(self, cfg: dict) -> tuple[int, int]:
        value = cfg.get("resolution", [640, 480])
        try:
            width, height = int(value[0]), int(value[1])
        except (TypeError, ValueError, IndexError):
            return (640, 480)
        if (width, height) not in RESOLUTION_MODES:
            return (640, 480)
        return (width, height)

    def _pill(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("pill")
        label.setStyleSheet(
            "QLabel#pill { background: #1B202B; border: 1px solid #283042; border-radius: 12px; padding: 6px 12px; color: #D5DEEA; }"
        )
        return label

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel(APP_NAME)
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #F4F7FB;")
        header.addWidget(title)
        header.addStretch(1)
        self.guide_button = QPushButton("Quick Guide")
        self.guide_button.setObjectName("ghost")
        self.guide_button.setCursor(Qt.PointingHandCursor)
        self.guide_button.setToolTip("Show the CockpitTrack quick start guide")
        self.guide_button.clicked.connect(self._show_quick_guide)
        header.addWidget(self.guide_button)
        self.fps_pill = self._pill("Idle")
        self.udp_pill = self._pill(f"UDP {self.udp.host}:{self.udp.port}")
        self.badge = self._pill("Stopped")
        header.addWidget(self.fps_pill)
        header.addWidget(self.udp_pill)
        header.addWidget(self.badge)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(10)
        self.preview = QLabel("Preview stopped")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedSize(PREVIEW_W, PREVIEW_H)
        self.preview.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        left.addWidget(self.preview, 0, Qt.AlignLeft)

        cards = QHBoxLayout()
        cards.setSpacing(8)
        self.telemetry_value = {}
        self.telemetry_bar = {}
        colors = {
            "yaw": "#22D3EE",
            "pitch": "#34D399",
            "roll": "#A78BFA",
            "x": "#F87171",
            "y": "#4ADE80",
            "z": "#60A5FA",
        }
        for axis, title in (("yaw", "Yaw"), ("pitch", "Pitch"), ("roll", "Roll"), ("x", "X"), ("y", "Y"), ("z", "Z")):
            card = QFrame()
            card.setObjectName("telemetry")
            card.setFixedHeight(86)
            lay = QVBoxLayout(card)
            lay.setContentsMargins(10, 8, 10, 8)
            name = QLabel(title)
            name.setStyleSheet("color: #9AA6B8; font-size: 12px;")
            value = QLabel("0.0")
            value.setStyleSheet(f"color: {colors[axis]}; font-size: 18px; font-weight: 700;")
            bar = BalanceBar(colors[axis])
            lay.addWidget(name)
            lay.addWidget(value)
            lay.addWidget(bar)
            cards.addWidget(card)
            self.telemetry_value[axis] = value
            self.telemetry_bar[axis] = bar
        left.addLayout(cards)
        left.addStretch(1)
        body.addLayout(left, 1)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(RIGHT_W)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(12, 12, 12, 12)
        side.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._camera_tab(), "Camera")
        self.tabs.addTab(self._tracking_tab(), "Tracking")
        self.tabs.addTab(self._axes_tab(), "Axes")
        side.addWidget(self.tabs, 1)

        self.start_btn = QPushButton("Start Tracking")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.toggle_tracking)
        self.recenter_btn = QPushButton("Recenter (F9)")
        self.recenter_btn.setObjectName("outline")
        self.recenter_btn.clicked.connect(self.recenter)
        side.addWidget(self.start_btn)
        side.addWidget(self.recenter_btn)
        body.addWidget(sidebar, 0)
        root.addLayout(body, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(2, 0, 2, 0)
        footer.setSpacing(8)
        self.coffee_button = BuyMeACoffeeButton(self)
        footer.addWidget(self.coffee_button, 0, Qt.AlignLeft | Qt.AlignVCenter)
        footer.addStretch(1)
        root.addLayout(footer)

    def _slider_row(self, title: str, minimum: int, maximum: int, value: int, suffix: str, on_change):
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(4)
        head = QHBoxLayout()
        label = QLabel(title)
        readout = QLabel("")
        readout.setAlignment(Qt.AlignCenter)
        readout.setFixedWidth(62)
        readout.setStyleSheet("background: #12151C; border: 1px solid #283042; border-radius: 6px; padding: 3px;")
        head.addWidget(label)
        head.addStretch(1)
        head.addWidget(readout)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        lay.addLayout(head)
        lay.addWidget(slider)

        def changed(v: int) -> None:
            readout.setText(f"{v}{suffix}" if suffix != "deg" else f"{v:+d}°")
            on_change(v)

        slider.valueChanged.connect(changed)
        changed(value)
        return wrap, slider, readout

    def _camera_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 10, 4, 4)
        lay.setSpacing(8)

        lay.addWidget(QLabel("Camera Source"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("USB Webcam", "usb")
        self.source_combo.addItem("IP / Wi-Fi Stream", "ip")
        saved_source = str(self.config_data.get("camera_source", "usb")).strip().lower()
        self.source_combo.setCurrentIndex(1 if saved_source == "ip" else 0)
        lay.addWidget(self.source_combo)

        # USB-only rows (hidden while the IP / Wi-Fi source is selected).
        self.usb_box = QWidget()
        usb_lay = QVBoxLayout(self.usb_box)
        usb_lay.setContentsMargins(0, 0, 0, 0)
        usb_lay.setSpacing(8)
        usb_lay.addWidget(QLabel("Camera Device"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItem("0: Camera 0", 0)
        usb_lay.addWidget(self.camera_combo)

        usb_lay.addWidget(QLabel("Resolution (60 FPS)"))
        self.resolution_combo = QComboBox()
        current = self._config_resolution(self.config_data)
        for width, height in RESOLUTION_MODES:
            self.resolution_combo.addItem(f"{width} × {height} (60 FPS)", (width, height))
        idx = 0
        for i in range(self.resolution_combo.count()):
            data = self.resolution_combo.itemData(i)
            if data and tuple(data) == tuple(current):
                idx = i
                break
        self.resolution_combo.setCurrentIndex(idx)
        self.resolution_combo.currentIndexChanged.connect(self._on_resolution)
        usb_lay.addWidget(self.resolution_combo)
        lay.addWidget(self.usb_box)

        # IP / Wi-Fi rows (hidden while the USB source is selected).
        self.ip_box = QWidget()
        ip_lay = QVBoxLayout(self.ip_box)
        ip_lay.setContentsMargins(0, 0, 0, 0)
        ip_lay.setSpacing(8)
        ip_lay.addWidget(QLabel("Stream URL"))
        self.ip_url_edit = QLineEdit(str(self.config_data.get("ip_camera_url", "") or ""))
        self.ip_url_edit.setPlaceholderText("http://192.168.1.50:4747/video")
        self.ip_url_edit.setClearButtonEnabled(True)
        self.ip_url_edit.editingFinished.connect(self._on_ip_url)
        self.ip_url_edit.textEdited.connect(lambda _text: self._save_soon())
        self.ip_url_edit.textChanged.connect(self._clear_camera_status)
        ip_lay.addWidget(self.ip_url_edit)
        ip_hint = QLabel("DroidCam: http://<ip>:4747/video\nIP Webcam: http://<ip>:8080/video")
        ip_hint.setWordWrap(True)
        ip_hint.setStyleSheet("color: #8B97A8; font-size: 11px;")
        ip_lay.addWidget(ip_hint)

        ip_lay.addWidget(QLabel("Stream Resolution"))
        self.ip_resolution_combo = QComboBox()
        for key in IP_RESOLUTION_MODES:
            label = "Auto (App / URL)" if key == "auto" else key.replace("x", " × ")
            self.ip_resolution_combo.addItem(label, key)
        saved_ip_res = normalize_ip_resolution(self.config_data.get("ip_resolution", "auto"))
        self.ip_resolution_combo.setCurrentIndex(max(0, self.ip_resolution_combo.findData(saved_ip_res)))
        self.ip_resolution_combo.setToolTip(
            "DroidCam: the selected size is added to the stream URL as ?WxH (for example ?640x480)."
        )
        ip_lay.addWidget(self.ip_resolution_combo)
        self.ip_effective_label = QLabel("")
        self.ip_effective_label.setWordWrap(True)
        self.ip_effective_label.setStyleSheet("color: #8B97A8; font-size: 11px;")
        self.ip_effective_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ip_lay.addWidget(self.ip_effective_label)
        self.ip_url_edit.textChanged.connect(lambda _text: self._update_ip_effective_label())
        self.ip_resolution_combo.currentIndexChanged.connect(self._on_ip_resolution)
        self._update_ip_effective_label()
        lay.addWidget(self.ip_box)

        self.camera_status = QLabel("")
        self.camera_status.setWordWrap(True)
        self.camera_status.setStyleSheet("color: #F87171; font-size: 11px;")
        self.camera_status.hide()
        lay.addWidget(self.camera_status)

        tilt = int(round(float(self.config_data.get("camera_tilt_deg", 0.0))))
        row, self.tilt_slider, _ = self._slider_row("Camera Tilt (°)", -35, 35, tilt, "deg", self._on_tilt)
        lay.addWidget(row)
        hint = QLabel("+ above / - below")
        hint.setStyleSheet("color: #8B97A8; font-size: 11px;")
        lay.addWidget(hint)

        crop = int(round(float(self.config_data.get("center_crop", 0.70)) * 100))
        row, self.crop_slider, _ = self._slider_row("Center Crop (%)", 50, 100, crop, "%", self._on_crop)
        lay.addWidget(row)

        mirror_row = QHBoxLayout()
        mirror_row.addWidget(QLabel("Mirror Preview"))
        mirror_row.addStretch(1)
        self.mirror_check = QCheckBox()
        self.mirror_check.setChecked(bool(self.config_data.get("mirror_preview", True)))
        self.mirror_check.toggled.connect(self._on_mirror)
        mirror_row.addWidget(self.mirror_check)
        lay.addLayout(mirror_row)
        lay.addStretch(1)
        self.source_combo.currentIndexChanged.connect(self._on_camera_source)
        self._update_source_visibility()
        return tab

    def _tracking_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 10, 4, 4)
        lay.setSpacing(8)
        smoothing = int(round(float(self.config_data.get("smoothing", 25))))
        row, self.smooth_slider, self.smooth_readout = self._slider_row("Smoothing", 0, 100, smoothing, "", self._on_smoothing)
        # Show one decimal when the saved value is fractional.
        self.smooth_readout.setText(f"{float(self.config_data.get('smoothing', 25)):.1f}")
        lay.addWidget(row)

        dead = float(self.config_data.get("deadzone", 0.35))
        row, self.dead_slider, self.dead_readout = self._slider_row("Deadzone", 0, 300, int(round(dead * 100)), "", self._on_deadzone)
        self.dead_readout.setText(f"{dead:.2f}")
        lay.addWidget(row)

        lay.addWidget(QLabel("UDP Host"))
        self.host_edit = QLineEdit(str(self.config_data.get("udp_host", "127.0.0.1")))
        self.host_edit.editingFinished.connect(self._on_udp)
        lay.addWidget(self.host_edit)
        lay.addWidget(QLabel("UDP Port"))
        self.port_edit = QLineEdit(str(self.config_data.get("udp_port", 4242)))
        self.port_edit.editingFinished.connect(self._on_udp)
        lay.addWidget(self.port_edit)

        reset = QPushButton("Reset Defaults")
        reset.setObjectName("ghost")
        reset.clicked.connect(self.reset_defaults)
        lay.addWidget(reset)
        lay.addStretch(1)
        return tab

    def _axes_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 8, 4, 4)
        lay.setSpacing(4)
        self.gain_sliders = {}
        self.invert_checks = {}
        gain = dict(self.config_data.get("gain", {}))
        sensitivity = self.config_data.get("sensitivity", {})
        invert = self.config_data.get("invert", {})
        for axis in AXES:
            value = float(gain.get(axis, 1.0))
            if axis in ("yaw", "pitch", "roll") and axis in sensitivity:
                value = float(sensitivity[axis])
            row_box = QWidget()
            row = QHBoxLayout(row_box)
            row.setContentsMargins(0, 0, 0, 0)
            name = QLabel(axis.upper() if len(axis) == 1 else axis.capitalize())
            name.setFixedWidth(46)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(20, 300)
            slider.setValue(int(round(value * 100)))
            readout = QLabel(f"{value:.2f}")
            readout.setFixedWidth(40)
            invert_box = QCheckBox("Invert")
            invert_box.setChecked(bool(invert.get(axis, False)))
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(readout)
            row.addWidget(invert_box)
            lay.addWidget(row_box)
            self.gain_sliders[axis] = (slider, readout)
            self.invert_checks[axis] = invert_box
            slider.valueChanged.connect(lambda v, a=axis, r=readout: self._on_gain(a, v, r))
            invert_box.toggled.connect(lambda checked, a=axis: self._on_invert(a, checked))
        lay.addStretch(1)
        return tab

    def refresh_cameras(self) -> None:
        def work() -> None:
            try:
                cameras = list_cameras()
            except Exception:
                logging.exception("Could not list cameras")
                cameras = []
            self.cameras_ready.emit(cameras)

        threading.Thread(target=work, daemon=True).start()

    def _on_cameras_ready(self, cameras) -> None:
        self.cameras = list(cameras or [])
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        chosen = 0
        for pos, (index, name) in enumerate(self.cameras):
            self.camera_combo.addItem(name if name else f"Camera {index}", index)
            if index == 0:
                chosen = pos
        if not self.cameras:
            self.camera_combo.addItem("Camera 0", 0)
        self.camera_combo.setCurrentIndex(chosen)
        self.camera_combo.blockSignals(False)

    def _selected_camera_index(self) -> int:
        data = self.camera_combo.currentData()
        if data is None:
            return int(self.config_data.get("camera_index", 0))
        return int(data)

    def _selected_resolution(self) -> tuple[int, int]:
        data = self.resolution_combo.currentData()
        if not data:
            return self._config_resolution(self.config_data)
        return (int(data[0]), int(data[1]))

    def _selected_source(self) -> str:
        return "ip" if self.source_combo.currentData() == "ip" else "usb"

    def _update_source_visibility(self) -> None:
        ip_mode = self._selected_source() == "ip"
        self.usb_box.setVisible(not ip_mode)
        self.ip_box.setVisible(ip_mode)

    def _on_camera_source(self, _index=None) -> None:
        self._update_source_visibility()
        self._clear_camera_status()
        self._save_soon()

    def _selected_ip_resolution(self) -> str:
        return normalize_ip_resolution(self.ip_resolution_combo.currentData())

    def _effective_ip_url(self) -> str | None:
        try:
            return apply_ip_resolution(self.ip_url_edit.text(), self._selected_ip_resolution())
        except ValueError:
            return None

    def _update_ip_effective_label(self) -> None:
        if not hasattr(self, "ip_effective_label"):
            return
        typed = self.ip_url_edit.text().strip()
        if not typed:
            self.ip_effective_label.setText("DroidCam: a selected resolution is added to the URL as ?WxH.")
            return
        effective = self._effective_ip_url()
        if effective is None:
            self.ip_effective_label.setText("")
            return
        note = ""
        if self._selected_ip_resolution() != "auto" and effective == typed:
            lowered = typed.lower()
            if lowered.startswith(("rtsp://", "rtsps://")):
                note = " (RTSP streams keep the URL as typed)"
            elif "?" in typed and not re.fullmatch(r"\d+x\d+", typed.split("?", 1)[1], re.IGNORECASE):
                note = " (custom URL parameters kept as typed)"
        self.ip_effective_label.setText(f"Opens: {effective}{note}")

    def _on_ip_resolution(self, _index=None) -> None:
        self._update_ip_effective_label()
        self._save_soon()
        if not self.tracking or self._resolution_switching or self.tracker.source_type != "ip":
            return
        try:
            url = validate_stream_url(self.ip_url_edit.text())
        except ValueError as exc:
            self._set_camera_status(str(exc))
            return
        self.tracker.ip_url = url
        self.tracker.ip_resolution = self._selected_ip_resolution()
        self._resolution_switching = True
        self.badge.setText("Switching resolution...")
        self.badge_text = "Switching resolution..."
        if self.worker is not None:
            self.worker.stop_event.set()
            self.worker.join(timeout=2.0)
            self.worker = None

        def work() -> None:
            error = None
            try:
                self.tracker.open()
            except Exception as exc:
                logging.exception("Could not reconnect the IP stream")
                error = exc
            self.ip_resolution_done.emit(error)

        threading.Thread(target=work, daemon=True).start()

    def _finish_ip_resolution_switch(self, error) -> None:
        self._resolution_switching = False
        if error is not None:
            self.tracker.close_camera()
            self.tracking = False
            self.start_btn.setText("Start Tracking")
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Preview stopped")
            self.fps_pill.setText("Idle")
            self._opening_source = "ip"
            message = str(error) if isinstance(error, (ValueError, RuntimeError)) else "Could not reconnect the IP / Wi-Fi stream."
            self._set_camera_status(message)
            self.badge.setText("Stream error")
            self.badge_text = "Stream error"
            return
        if not self.tracking:
            return
        self.worker_error = None
        self.worker = TrackingWorker(self)
        self.worker.start()

    def _on_ip_url(self) -> None:
        self.ip_url_edit.setText(self.ip_url_edit.text().strip())
        self._save_soon()

    def _set_camera_status(self, message: str) -> None:
        self.camera_status.setText(message)
        self.camera_status.setVisible(bool(message))

    def _clear_camera_status(self, *_args) -> None:
        if hasattr(self, "camera_status") and self.camera_status.text():
            self._set_camera_status("")

    def toggle_tracking(self) -> None:
        if self.tracking:
            self.stop_tracking()
        else:
            self.start_tracking()

    def start_tracking(self) -> None:
        if self.tracking or self._resolution_switching:
            return
        source = self._selected_source()
        self._set_camera_status("")
        if source == "ip":
            self._save_soon()
            try:
                url = validate_stream_url(self.ip_url_edit.text())
            except ValueError as exc:
                self.ip_url_edit.setFocus()
                self._set_camera_status(str(exc))
                self.badge.setText("Invalid URL")
                self.badge_text = "Invalid URL"
                return
            self.ip_url_edit.setText(url)
            self.tracker.ip_url = url
            self.tracker.ip_resolution = self._selected_ip_resolution()
        self.tracker.source_type = source
        self.tracker.camera_index = self._selected_camera_index()
        self.tracker.resolution = self._selected_resolution()
        self._sync_udp()
        self._opening_source = source
        self.start_btn.setEnabled(False)
        self.badge.setText("Starting...")
        self.badge_text = "Starting..."

        def work() -> None:
            error = None
            try:
                self.tracker.open()
            except Exception as exc:
                logging.exception("Could not start tracking")
                error = exc
            self.tracking_opened.emit(error)

        threading.Thread(target=work, daemon=True).start()

    def _on_tracking_opened(self, error) -> None:
        self.start_btn.setEnabled(True)
        if error is not None:
            self.tracker.close_camera()
            if getattr(self, "_opening_source", "usb") == "ip":
                if isinstance(error, ValueError):
                    message = str(error)
                else:
                    message = (
                        f"Could not open the IP / Wi-Fi stream {self.tracker.ip_url}. "
                        "Check that the phone app is streaming, the URL is correct, and both devices "
                        "are on the same Wi-Fi network."
                    )
                self._set_camera_status(message)
                self.tabs.setCurrentIndex(0)
                self.badge.setText("Stream error")
                self.badge_text = "Stream error"
            else:
                self._set_camera_status(f"Could not open camera {self.tracker.camera_index}. "
                                        "Check that it is connected and not used by another app.")
                self.badge.setText("Camera error")
                self.badge_text = "Camera error"
            return
        self.pose_filter.reset_filters()
        self.pose_filter.request_recenter()
        self.worker_error = None
        self.worker = TrackingWorker(self)
        self.tracking = True
        self.worker.start()
        self.start_btn.setText("Stop Tracking")

    def stop_tracking(self) -> None:
        if self.worker is not None:
            self.worker.stop_event.set()
            self.worker.join(timeout=2.0)
            self.worker = None
        self.tracker.close_camera()
        self.tracking = False
        self.start_btn.setText("Start Tracking")
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Preview stopped")
        self.badge.setText("Stopped")
        self.badge_text = "Stopped"
        self.fps_pill.setText("Idle")

    def recenter(self) -> None:
        with self.lock:
            self.pose_filter.request_recenter()

    def _on_resolution(self, _index=None) -> None:
        width, height = self._selected_resolution()
        self.config_data["resolution"] = [width, height]
        self.tracker.resolution = (width, height)
        self._save_soon()
        if not self.tracking or self._resolution_switching or self.tracker.source_type == "ip":
            return
        self._resolution_switching = True
        self.badge.setText("Switching resolution...")
        self.badge_text = "Switching resolution..."
        if self.worker is not None:
            self.worker.stop_event.set()
            self.worker.join(timeout=2.0)
            self.worker = None

        def work() -> None:
            error = None
            try:
                self.tracker.set_resolution(width, height)
            except Exception as exc:
                logging.exception("Could not change resolution")
                error = exc
            self.resolution_done.emit(width, height, error)

        threading.Thread(target=work, daemon=True).start()

    def _finish_resolution_switch(self, width: int, height: int, error) -> None:
        self._resolution_switching = False
        if error is not None:
            self.tracking = False
            self.start_btn.setText("Start Tracking")
            self.badge.setText("Stopped")
            return
        if not self.tracking:
            return
        self.worker_error = None
        self.worker = TrackingWorker(self)
        self.worker.start()

    def _sync_udp(self) -> None:
        host = self.host_edit.text().strip() or "127.0.0.1"
        try:
            port = int(self.port_edit.text().strip())
        except ValueError:
            port = 4242
            self.port_edit.setText("4242")
        self.udp.configure(host, port)
        self.udp_pill.setText(f"UDP {self.udp.host}:{self.udp.port}")

    def _on_udp(self) -> None:
        self._sync_udp()
        self._save_soon()

    def _on_smoothing(self, value: int) -> None:
        if self._ready_to_save:
            self._smoothing_moved = True
        with self.lock:
            self.pose_filter.set_smoothing(float(value) if getattr(self, "_smoothing_moved", False) else float(self.config_data.get("smoothing", value)))
        if hasattr(self, "smooth_readout"):
            self.smooth_readout.setText(str(value))
        self._save_soon()

    def _on_deadzone(self, value: int) -> None:
        deadzone = value / 100.0
        with self.lock:
            self.pose_filter.deadzone_deg = deadzone
            self.pose_filter.deadzone_cm = max(0.0, deadzone * 0.35)
        if hasattr(self, "dead_readout"):
            self.dead_readout.setText(f"{deadzone:.2f}")
        self._save_soon()

    def _on_tilt(self, value: int) -> None:
        with self.lock:
            self.pose_filter.camera_tilt_deg = float(value)
            self.tracker.camera_tilt_deg = float(value)
        self._save_soon()

    def _on_crop(self, value: int) -> None:
        self.tracker.center_crop = min(100, max(50, int(value))) / 100.0
        self._save_soon()

    def _on_mirror(self, _checked: bool) -> None:
        self._save_soon()

    def _on_gain(self, axis: str, value: int, readout: QLabel) -> None:
        gain = value / 100.0
        readout.setText(f"{gain:.2f}")
        with self.lock:
            self.pose_filter.gain[axis] = gain
        self._save_soon()

    def _on_invert(self, axis: str, checked: bool) -> None:
        with self.lock:
            self.pose_filter.invert[axis] = bool(checked)
        self._save_soon()

    def reset_defaults(self) -> None:
        self.smooth_slider.setValue(25)
        self.dead_slider.setValue(35)
        self.host_edit.setText("127.0.0.1")
        self.port_edit.setText("4242")
        self._sync_udp()
        self._save_soon()

    def _save_soon(self) -> None:
        if not self._ready_to_save:
            return
        self._dirty = True
        self.save_settings()

    def save_settings(self) -> None:
        if not self._ready_to_save or not getattr(self, "_dirty", False):
            return
        self._sync_udp()
        data = self.config_data
        data["camera_index"] = self._selected_camera_index()
        data["udp_host"] = self.udp.host
        data["udp_port"] = self.udp.port
        saved_smoothing = float(self.config_data.get("smoothing", 25))
        if int(round(saved_smoothing)) == int(self.smooth_slider.value()) and not getattr(self, "_smoothing_moved", False):
            data["smoothing"] = saved_smoothing
        else:
            data["smoothing"] = float(self.smooth_slider.value())
        data["deadzone"] = round(self.dead_slider.value() / 100.0, 3)
        data["mirror_preview"] = bool(self.mirror_check.isChecked())
        data["camera_tilt_deg"] = float(self.tilt_slider.value())
        data["center_crop"] = round(self.crop_slider.value() / 100.0, 2)
        data["resolution"] = list(self._selected_resolution())
        data["camera_source"] = self._selected_source()
        data["ip_camera_url"] = self.ip_url_edit.text().strip()
        data["ip_resolution"] = self._selected_ip_resolution()
        gain = dict(data.get("gain", {}))
        sensitivity = dict(data.get("sensitivity", {}))
        invert = dict(data.get("invert", {}))
        for axis, (slider, _readout) in self.gain_sliders.items():
            previous = float(gain.get(axis, 1.0))
            if axis in ("yaw", "pitch", "roll") and axis in sensitivity:
                previous = float(sensitivity.get(axis, previous))
            if int(round(previous * 100)) == int(slider.value()):
                gain[axis] = previous
            else:
                gain[axis] = round(slider.value() / 100.0, 3)
            if axis in ("yaw", "pitch", "roll"):
                sensitivity[axis] = gain[axis]
        for axis, box in self.invert_checks.items():
            invert[axis] = bool(box.isChecked())
        data["gain"] = gain
        data["sensitivity"] = sensitivity
        data["invert"] = invert
        try:
            save_config(data)
        except OSError:
            logging.exception("Could not save settings")

    def _poll_f9(self) -> None:
        if sys.platform != "win32":
            return
        state = ctypes.windll.user32.GetAsyncKeyState(VK_F9)
        down = bool(state & 0x8000)
        if down and not self._f9_down:
            self.recenter()
        self._f9_down = down

    def show_frame(self, frame) -> None:
        if self.mirror_check.isChecked():
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fitted = fit_preview(rgb)
        h, w, ch = fitted.shape
        image = QImage(fitted.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(image))
        self.preview.setText("")

    def _ui_tick(self) -> None:
        self._poll_f9()
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            face = self.face_found
            holding = self.pose_holding
            fps = self.fps
            pose = dict(self.display_pose)
            error = self.worker_error
        if error:
            self.worker_error = None
            self.stop_tracking()
            self.badge.setText("Stopped")
        elif self.tracking and frame is not None:
            if holding:
                cv2.putText(frame, "Holding pose...", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 200, 255), 2, cv2.LINE_AA)
            self.show_frame(frame)
        if self.tracking and not self._resolution_switching:
            units = {"yaw": "°", "pitch": "°", "roll": "°", "x": " cm", "y": " cm", "z": " cm"}
            spans = {"yaw": 45.0, "pitch": 30.0, "roll": 30.0, "x": 10.0, "y": 10.0, "z": 10.0}
            for axis in AXES:
                value = float(pose.get(axis, 0.0))
                self.telemetry_value[axis].setText(f"{value:+.1f}{units[axis]}")
                self.telemetry_bar[axis].set_value(value, spans[axis])
            self.fps_pill.setText(f"{fps:.1f} FPS")
            if holding:
                self.badge.setText("Holding pose")
            elif face:
                self.badge.setText("Tracking")
            else:
                self.badge.setText("Tracking")

    def _show_quick_guide(self) -> None:
        dialog = QuickGuideDialog(self)
        dialog.exec()

    def closeEvent(self, event) -> None:
        self.save_settings()
        self.stop_tracking()
        self.tracker.close()
        self.udp.close()
        event.accept()


def fit_preview(rgb: np.ndarray) -> np.ndarray:
    box_w, box_h = PREVIEW_W, PREVIEW_H
    frame_h, frame_w = rgb.shape[:2]
    scale = min(box_w / float(frame_w), box_h / float(frame_h))
    new_w = max(1, int(round(frame_w * scale)))
    new_h = max(1, int(round(frame_h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((box_h, box_w, 3), dtype=resized.dtype)
    x0 = (box_w - new_w) // 2
    y0 = (box_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return np.ascontiguousarray(canvas)


def main() -> None:
    logging.basicConfig(filename=str(LOG_PATH), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CockpitTrack.Desktop")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    if ICON_PATH.is_file():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    window = FaceTrackerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
