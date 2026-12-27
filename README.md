# CockpitTrack

**Lightweight 6DoF webcam head tracker for DCS World, MSFS, IL-2, BMS & OpenTrack.**

CockpitTrack turns a standard USB webcam into a 6 degrees-of-freedom head tracker. It estimates your head position and rotation with MediaPipe FaceLandmarker and sends it over UDP to [OpenTrack](https://github.com/opentrack/opentrack), which passes it on to your flight simulator.

![CockpitTrack UI](assets/cockpittrack-ui.png)

## Features

- **Smooth 60 FPS capture** through Windows Media Foundation (MSMF), with automatic DirectShow fallback.
- **Works with any standard USB webcam** (UVC) or built-in laptop camera on Windows 10/11. If a camera does not support a chosen resolution or 60 FPS, Windows uses the closest mode it supports.
- **MediaPipe FaceLandmarker 6DoF** tracking: yaw, pitch, roll, X, Y and Z.
- **Resolution selector** with 60 FPS modes from 320x240 up to 1920x1080.
- **3D camera tilt compensation** from `-35°` to `+35°`, so a camera mounted above or below eye level does not make the view roll when you turn your head.
- **Live center crop** (50% to 100%) to focus detection on your face.
- **0.5 s pose hold** so tracking stays steady if the face is lost for an instant.
- **Global F9 recenter** that also works while the simulator is in the foreground.
- **One Euro smoothing**, deadzone, per-axis gain and axis inversion.
- **Modern dark PySide6 interface** in English, with a fixed-size preview and live axis readouts.
- **Built-in Quick Guide**.
- Sends the standard OpenTrack UDP protocol (6 little-endian doubles on port 4242).

## Download & Install

1. Open the [**Releases**](https://github.com/crysvega/CockpitTrack/releases) page and download **`CockpitTrack-Setup.exe`**.
2. Run the installer. It installs per user (no administrator rights needed) and creates Start Menu and Desktop shortcuts.
3. Launch **CockpitTrack** from the Start Menu or Desktop.

The installer is standalone: it bundles Python, PySide6, OpenCV, NumPy, MediaPipe and the face model, so **no Python installation is required**. OpenTrack is a separate program and is not included.

> ### ⚠️ Windows SmartScreen / Security Notice
>
> `CockpitTrack-Setup.exe` is an independent open-source build and is **not signed with a paid code-signing certificate**. Because of this, Windows Defender SmartScreen may show a blue **"Windows protected your PC"** dialog when you run it.
>
> To continue, click **More info** and then **Run anyway**.
>
> The full source code and the build scripts (`CockpitTrack.spec` for PyInstaller and `CockpitTrack.iss` for Inno Setup) are public in this repository, so anyone can audit the code or build the installer from source.

## Quick Setup (OpenTrack + DCS World)

1. Install and open [OpenTrack](https://github.com/opentrack/opentrack/releases).
2. In OpenTrack, set **Input** to **UDP over network**, port **4242**.
3. Set **Output** to **freetrack 2.0 Enhanced**.
4. Click **Start** in OpenTrack.
5. Open CockpitTrack, choose your camera and resolution, and click **Start Tracking**.
   - On 60 FPS cameras, startup (MSMF) and resolution changes can take about 20-30 seconds. This is normal.
6. Look straight at the center of your monitor and press **F9** (or click **Recenter (F9)**).
7. Launch DCS World. In **Options > Controls**, head tracking is available through TrackIR / freetrack, which is what OpenTrack exposes. The same setup works for MSFS, IL-2 and BMS.

**Camera Tilt (°) tip:** if your webcam sits **above** the monitor looking down, move the slider toward **+**; if it sits **below** looking up, move it toward **-**. Adjust it until turning your head left and right no longer makes the view tilt sideways.

Settings of the installed app are saved in `%LOCALAPPDATA%\CockpitTrack\config.json`.

## Run from Source

Requires Windows 10/11 and Python 3.10 or newer.

```bat
git clone https://github.com/crysvega/CockpitTrack.git
cd CockpitTrack
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## Build from Source

1. Install the build tools in the virtual environment:

   ```bat
   pip install pyinstaller
   ```

2. Build the standalone application with PyInstaller:

   ```bat
   pyinstaller --noconfirm CockpitTrack.spec
   ```

   The result is `dist\CockpitTrack\CockpitTrack.exe`.

3. Install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and compile the installer:

   ```bat
   "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" CockpitTrack.iss
   ```

   The installer is written to `installer\CockpitTrack-Setup.exe`.

## Project Files

| File | Description |
| --- | --- |
| `app.py` | PySide6 desktop interface |
| `tracker.py` | Camera capture and MediaPipe FaceLandmarker 6DoF pose |
| `filters.py` | One Euro smoothing, deadzone, gain, centering and camera tilt compensation |
| `opentrack_udp.py` | OpenTrack UDP output (x, y, z, yaw, pitch, roll) |
| `models/face_landmarker.task` | MediaPipe face landmark model |
| `CockpitTrack.spec` | PyInstaller build script |
| `CockpitTrack.iss` | Inno Setup installer script |
| `QuickStart.txt` | Quick start guide shown by the installer and in the app |

## License

CockpitTrack is released under the [MIT License](LICENSE).

The bundled MediaPipe face landmark model (`models/face_landmarker.task`) is provided by Google under the Apache License 2.0.
