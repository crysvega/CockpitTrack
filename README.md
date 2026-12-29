# CockpitTrack

**Lightweight 6DoF webcam head tracker for DCS World, MSFS, IL-2, BMS & OpenTrack.**

CockpitTrack turns a standard USB webcam into a 6 degrees-of-freedom head tracker. It estimates your head position and rotation with MediaPipe FaceLandmarker and sends it over UDP to [OpenTrack](https://github.com/opentrack/opentrack), which passes it on to your flight simulator.

![CockpitTrack UI](assets/cockpittrack-ui.png)

## Features

- **Use your phone over Wi-Fi as an IP camera** (DroidCam, IP Webcam, or any HTTP/RTSP stream), with no virtual camera driver needed on the PC.
- **Works with any standard USB webcam** (UVC) or built-in laptop camera on Windows 10/11. If a camera does not support a chosen resolution or 60 FPS, Windows uses the closest mode it supports.
- **3D camera tilt compensation** from `-35°` to `+35°`, so a camera mounted above or below eye level does not make the view roll when you turn your head.
- **Live center crop** (50% to 100%) to focus detection on your face.
- **Built-in Quick Guide**.
- Sends the standard OpenTrack UDP protocol (6 little-endian doubles on port 4242).

## Download & Install

1. Open the [**Releases**](https://github.com/crysvega/CockpitTrack/releases) page and download **`CockpitTrack-1.1.0-Setup.exe`**.
2. Run the installer. It installs per user (no administrator rights needed) and creates Start Menu and Desktop shortcuts.
3. Launch **CockpitTrack** from the Start Menu or Desktop.

The installer is standalone: it bundles Python, PySide6, OpenCV, NumPy, MediaPipe and the face model, so **no Python installation is required**. OpenTrack is a separate program and is not included.

> ### ⚠️ Windows SmartScreen / Security Notice
>
> `CockpitTrack-1.1.0-Setup.exe` is an independent open-source build and is **not signed with a paid code-signing certificate**. Because of this, Windows Defender SmartScreen may show a blue **"Windows protected your PC"** dialog when you run it.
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
6. Look straight at the center of your monitor and press **F9** (or click **Recenter (F9)**). In some setups you may also need to bind **F9** as the **Center** shortcut in OpenTrack (**Options → Shortcuts → Center**) so both CockpitTrack and OpenTrack recenter together.
7. Launch DCS World. In **Options > Controls**, head tracking is available through TrackIR / freetrack, which is what OpenTrack exposes. The same setup works for MSFS, IL-2 and BMS.

**Camera Tilt (°) tip:** if your webcam sits **above** the monitor looking down, move the slider toward **+**; if it sits **below** looking up, move it toward **-**. Adjust it until turning your head left and right no longer makes the view tilt sideways.

Settings of the installed app are saved in `%LOCALAPPDATA%\CockpitTrack\config.json`.

## Using Your Phone over Wi-Fi (IP Camera)

CockpitTrack 1.1.0 can read a video stream from your phone directly over Wi-Fi, so you can use the phone's camera for head tracking without installing a virtual camera driver on Windows.

1. In CockpitTrack, open the **Camera** tab and set **Camera Source** to **IP / Wi-Fi Stream**.
2. Enter the stream URL in **Stream URL** and click **Start Tracking**.

**DroidCam (iPhone and Android)**

1. Install [DroidCam](https://www.dev47apps.com/) on your phone and open it.
2. Start **Wi-Fi** mode. The app shows the phone's IP address and port (4747).
3. In CockpitTrack, enter `http://<phone-ip>:4747/video`, for example `http://192.168.1.50:4747/video`.

**IP Webcam (Android)**

1. Install IP Webcam on your Android phone and open it.
2. Scroll down and tap **Start server**. The app shows an address such as `http://192.168.1.50:8080`.
3. In CockpitTrack, enter `http://<phone-ip>:8080/video`.

**Tips**

- Use **5 GHz Wi-Fi** and keep the phone and the PC on the **same network** for the lowest latency.
- RTSP streams (`rtsp://...`) are also supported, as well as `https://` and `rtsps://`.
- Mount the phone so it faces you, like a webcam. **Camera Tilt (°)**, **Center Crop (%)** and **Mirror Preview** work the same as with a USB webcam.
- **Stream Resolution** (IP / Wi-Fi Stream only): with DroidCam, choose a size such as **640 × 480** and CockpitTrack appends `?640x480` to the stream URL for you, for example `http://<phone-ip>:4747/video?640x480`. If the URL already ends in `?WxH`, the new size replaces it. **Auto (App / URL)** uses the URL exactly as typed, and RTSP URLs are left unchanged. Changing it while tracking reconnects the stream. The **Resolution (60 FPS)** setting only applies to USB webcams.
- If the stream cannot be opened, CockpitTrack shows a message under the URL field. Check that the phone app is streaming and that the URL is correct.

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

   The installer is written to `installer\CockpitTrack-<version>-Setup.exe`.

## Project Files

| File | Description |
| --- | --- |
| `app.py` | PySide6 desktop interface |
| `tests/test_buy_me_a_coffee.py` | UI checks for the Buy me a coffee link |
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

## Support

CockpitTrack is free and open source. If it improved your time in the cockpit and you'd like to support future updates and new sim tools, you can buy me a coffee:

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-CrysVega-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/CrysVega)

The same link is available in the CockpitTrack window from the **Buy me a coffee** control in the lower-left corner.
