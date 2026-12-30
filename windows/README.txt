MOV.3D 0.5.0 · Build 6 | Windows 11 x64 with .NET Framework 4.8 or later (system component)

What it is: finds out how the camera moved in a video on this computer and takes the 3D camera, the points, the objects and the people to After Effects, Blender or Fusion. Everything is processed here; no video is uploaded.

Installation: open MOV3D-Setup.exe. Choose the install folder; the default is C:\Program Files\MOV3D, and the files go in the Build6 subfolder. For the default folder, Windows asks for administrator permission; in a folder of your own user, it does not. Then choose whether you want shortcuts in the Start menu and on the Desktop. A small window shows the progress and, at the end, a completion screen with the buttons "Open MOV.3D" or "Close". The app does not open by itself and nothing is downloaded. An old install in %LOCALAPPDATA%\MOV3D\Build6 is removed when the new one finishes in another folder; your preferences and the depth AI stay.

Reinstalling: open the installer again. If the files are right it only checks them; if one is missing or changed it replaces the Build6 folder with a new one. MOV.3D has to be closed for that.

To remove it: open Settings > Apps > Installed apps, find MOV.3D and choose Uninstall. The downloaded depth AI, your preferences and the recent videos are in %LOCALAPPDATA%\MOV3D; delete that whole folder to remove everything.

How to open: Start menu > MOV.3D, or "Open with" on a video. Open only videos from a source you trust.

The manual is in the app: press F1 or click Help > How to use.

The only thing ever downloaded, and only if you ask, is the depth AI (117 MB, from Hugging Face; model Video Depth Anything Small, Apache 2.0).

Licenses
MOV.3D GPL-3.0-or-later. Application sources and build.cmd included. Node.js 22.22.0 x64 and OpenCV.js @techstark/opencv-js 5.0.0-release.1 with local licenses.
Local AI: D-FINE M and SAM 2.1 Tiny, video version with memory (Apache 2.0), MediaPipe models (Apache 2.0) and ONNX Runtime 1.31.1 (MIT).
Uses FFmpeg 8.1.4, unmodified, as a separate program under LGPL 2.1 or later. https://ffmpeg.org/releases/ffmpeg-8.1.4.tar.xz
Source code, signature, license and build-ffmpeg.sh included. Built with LLVM-MinGW 20261215 UCRT. FFmpeg was built without networking and with few codecs. In an empty folder, copy the included sources and dependencies and run build.cmd on Windows to recreate the installer.

Support is optional. The help button has Licenses, Support MOV.3D and LETR Pro (the last two open in the browser). Processing does not require support.
