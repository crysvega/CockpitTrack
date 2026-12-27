"""Webcam capture and MediaPipe FaceLandmarker 6DoF head pose."""

from __future__ import annotations

import subprocess
import threading
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from filters import compensate_camera_tilt, rotation_matrix_to_euler

ROOT = Path(__file__).resolve().parent


def _model_root() -> Path:
    """PyInstaller onedir/onefile bundles unpack data under sys._MEIPASS."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


MODEL_PATH = _model_root() / "models" / "face_landmarker.task"

# Stable landmarks used only if the transformation matrix is missing.
# Nose tip, chin, left eye outer, right eye outer, left mouth, right mouth.
PNP_IDS = (1, 152, 33, 263, 61, 291)
PNP_MODEL = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -6.3, -1.2),
        (-4.3, 3.2, -2.6),
        (4.3, 3.2, -2.6),
        (-2.9, -2.9, -2.4),
        (2.9, -2.9, -2.4),
    ],
    dtype=np.float64,
)

# Sparse overlay points: face oval subset plus eyes and nose.
OVERLAY_IDS = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 33, 263, 1, 61, 291)




def center_crop_frame(frame, fraction: float):
    """Crop to the central fraction of width and height. 1.0 keeps the full frame."""
    fraction = min(1.0, max(0.5, float(fraction)))
    if fraction >= 0.999:
        return frame
    height, width = frame.shape[:2]
    crop_w = max(2, int(round(width * fraction)))
    crop_h = max(2, int(round(height * fraction)))
    x0 = (width - crop_w) // 2
    y0 = (height - crop_h) // 2
    return frame[y0:y0 + crop_h, x0:x0 + crop_w]


POSE_HOLD_S = 0.5


def pose_hold_active(face_found: bool, last_valid_time: float | None, now: float, hold_s: float = POSE_HOLD_S) -> bool:
    """True when the face dropped out but the last valid pose is still within hold_s."""
    if face_found or last_valid_time is None:
        return False
    return (now - last_valid_time) <= hold_s


@dataclass
class PoseSample:
    face_found: bool
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    rotation: np.ndarray | None = None
    frame: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
        }


def _pnp_camera_names() -> list[str]:
    if sys.platform != "win32":
        return []
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | "
        "Where-Object { $_.Status -eq 'OK' } | Select-Object -ExpandProperty FriendlyName",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    names = []
    for line in completed.stdout.splitlines():
        name = line.strip()
        if name and name not in names:
            names.append(name)
    return names


def list_cameras(max_index: int = 6) -> list[tuple[int, str]]:
    """Return openable DirectShow camera indexes and a friendly name."""
    friendly = _pnp_camera_names()
    found: list[tuple[int, str]] = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        opened = bool(cap.isOpened())
        cap.release()
        if not opened:
            continue
        if len(friendly) == 1 and not found:
            label = friendly[0]
        elif index < len(friendly):
            label = friendly[index]
        else:
            label = f"Camera {index}"
        found.append((index, label))
    return found



# StreamCam modes measured at about 60 FPS with MSMF.
RESOLUTION_MODES = (
    (320, 240),
    (640, 360),
    (640, 480),
    (848, 480),
    (960, 540),
    (1280, 720),
    (1920, 1080),
)
DEFAULT_RESOLUTION = (640, 480)
INFER_MAX_WIDTH = 480


class LatestFrameCapture:
    """Drain the camera on its own thread and keep only the newest frame."""

    def __init__(self, cap) -> None:
        self.cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                time.sleep(0.01)
                continue
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1

    def alive(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def read_new(self, last_seq: int, timeout: float = 0.25):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline and not self._stop.is_set():
            with self._lock:
                if self._frame is not None and self._seq != last_seq:
                    return True, self._frame, self._seq
            time.sleep(0.001)
        return False, None, last_seq

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)


class FaceTracker:
    def __init__(self, camera_index: int = 0, model_path: Path | None = None) -> None:
        self.camera_index = int(camera_index)
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self._cap: cv2.VideoCapture | None = None
        self._landmarker = None
        self._timestamp_ms = 0
        self.camera_name = f"Camera {self.camera_index}"
        self.camera_tilt_deg = 0.0
        self.center_crop = 0.70
        self.capture_info = {}
        self.resolution = DEFAULT_RESOLUTION
        self._grabber = None
        self._last_seq = 0
        self.capture_backend = ""

    def open(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"No está el modelo: {self.model_path}")
        self.close_camera()
        # DirectShow on this StreamCam stays on YUY2 at about 15 FPS even when
        # MJPG and 60 FPS are requested. Media Foundation delivers about 60 FPS.
        cap = None
        backend_name = ""
        for backend, name in ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")):
            candidate = cv2.VideoCapture(self.camera_index, backend)
            if candidate.isOpened():
                cap = candidate
                backend_name = name
                break
            candidate.release()
        if cap is None:
            raise RuntimeError(f"Could not open camera {self.camera_index}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        width, height = self.resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Some drivers only accept FOURCC after the frame size is set.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 60)
        self._cap = cap
        self.capture_backend = backend_name
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_text = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
        self.capture_info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": fourcc_text,
            "backend": backend_name,
        }
        self._start_grabber()
        if self._landmarker is None:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
                min_tracking_confidence=0.3,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def _start_grabber(self) -> None:
        self._stop_grabber()
        if self._cap is not None:
            self._grabber = LatestFrameCapture(self._cap)
            self._last_seq = 0

    def _stop_grabber(self) -> None:
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None

    def set_resolution(self, width: int, height: int) -> None:
        """Change resolution, keeping the camera open when the driver allows it."""
        self.resolution = (int(width), int(height))
        if self._cap is None:
            return
        self._stop_grabber()
        cap = self._cap
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 60)
        # Changing the size on an open MSMF capture can report the new size
        # but then stop delivering frames. Reopen so the new mode actually streams.
        self.open()

    def _record_capture_info(self) -> None:
        cap = self._cap
        if cap is None:
            return
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_text = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
        self.capture_info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": fourcc_text,
            "backend": getattr(self, "capture_backend", ""),
        }

    def close_camera(self) -> None:
        self._stop_grabber()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def close(self) -> None:
        self.close_camera()
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def read(self, draw_overlay: bool = True) -> PoseSample:
        if self._cap is None or self._landmarker is None:
            raise RuntimeError("The camera is not open")
        if self._grabber is None or not self._grabber.alive():
            self._start_grabber()
        if self._grabber is None:
            ok, frame = self._cap.read()
        else:
            ok, frame, seq = self._grabber.read_new(self._last_seq)
            if ok:
                self._last_seq = seq
        if not ok or frame is None:
            return PoseSample(face_found=False, frame=None)

        # Crop before inference so MediaPipe, solvePnP and the preview share one frame.
        frame = center_crop_frame(frame, self.center_crop)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        infer = frame
        if infer.shape[1] > INFER_MAX_WIDTH:
            scale = INFER_MAX_WIDTH / float(infer.shape[1])
            infer = cv2.resize(
                infer,
                (INFER_MAX_WIDTH, max(2, int(round(infer.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(infer, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._timestamp_ms:
            now_ms = self._timestamp_ms + 1
        self._timestamp_ms = now_ms
        result = self._landmarker.detect_for_video(image, now_ms)

        if not result.face_landmarks:
            return PoseSample(face_found=False, frame=frame if draw_overlay else None)

        landmarks = result.face_landmarks[0]
        rotation = None
        translation = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if matrix.shape == (4, 4):
                rotation = matrix[:3, :3].copy()
                translation = matrix[:3, 3].copy()

        if rotation is None or translation is None:
            rotation, translation = self._solve_pnp(landmarks, frame.shape[1], frame.shape[0])
            if rotation is None or translation is None:
                return PoseSample(face_found=False, frame=frame)

        # sample.rotation stays the raw camera rotation. PoseFilter applies the
        # live camera tilt before Euler extraction and before recenter.
        leveled = compensate_camera_tilt(rotation, self.camera_tilt_deg)
        yaw, pitch, roll = rotation_matrix_to_euler(leveled)
        # MediaPipe face geometry uses centimeters. Keep the camera-space translation.
        x, y, z = (float(translation[0]), float(translation[1]), float(translation[2]))
        # Image Y grows downward; OpenTrack Y grows upward.
        y = -y

        if draw_overlay:
            self._draw_overlay(frame, landmarks, rotation, translation)
        return PoseSample(
            face_found=True,
            x=x,
            y=y,
            z=z,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            rotation=rotation,
            frame=frame if draw_overlay else None,
        )

    def _solve_pnp(self, landmarks, width: int, height: int):
        image_points = []
        for idx in PNP_IDS:
            if idx >= len(landmarks):
                return None, None
            lm = landmarks[idx]
            image_points.append((lm.x * width, lm.y * height))
        image_points = np.asarray(image_points, dtype=np.float64)
        focal = float(width)
        camera = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ok, rvec, tvec = cv2.solvePnP(
            PNP_MODEL,
            image_points,
            camera,
            np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None, None
        rotation, _ = cv2.Rodrigues(rvec)
        return rotation, tvec.reshape(3)

    def _draw_overlay(self, frame, landmarks, rotation, translation) -> None:
        height, width = frame.shape[:2]
        for idx in OVERLAY_IDS:
            if idx >= len(landmarks):
                continue
            lm = landmarks[idx]
            px = int(lm.x * width)
            py = int(lm.y * height)
            cv2.circle(frame, (px, py), 1, (80, 220, 180), -1, lineType=cv2.LINE_AA)

        nose = landmarks[1]
        origin = np.array([nose.x * width, nose.y * height], dtype=np.float64)
        axis_len = 6.0
        axes = np.array(
            [[axis_len, 0.0, 0.0], [0.0, axis_len, 0.0], [0.0, 0.0, axis_len]],
            dtype=np.float64,
        )
        projected = []
        rot = np.asarray(rotation, dtype=np.float64)
        for axis in axes:
            direction = rot @ axis
            # Weak perspective around the nose, enough for a clean orientation cue.
            projected.append(origin + np.array([direction[0], -direction[1]]) * (width / 90.0))
        colors = ((60, 60, 240), (80, 220, 80), (240, 180, 40))
        for point, color in zip(projected, colors):
            end = (int(point[0]), int(point[1]))
            cv2.line(frame, (int(origin[0]), int(origin[1])), end, color, 2, cv2.LINE_AA)
