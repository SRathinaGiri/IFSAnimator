# IFS Animator

> **This project has moved.** It is replaced by a faster version written in Rust, with
> many more shapes, nested objects and a light theme:
> **[3DIFSAnimator](https://github.com/SRathinaGiri/3DIFSAnimator)**
> ([download](https://github.com/SRathinaGiri/3DIFSAnimator/releases/latest)). It opens
> projects made with this one. This repository is kept for reference and no longer changes.

IFS Animator is a desktop application for building and animating iterative 3D forms with mono and stereo workflows. It is designed around a simple idea: start with a base shape, apply iterative transforms over time, preview the result quickly, and export stills, image sequences, or video.

## Highlights

- Iterative transform animation with visible base and keyframe workflow
- Mono, cross-view, parallel-view, and anaglyph stereo preview/rendering
- Stereo window adjustment with border and outline controls
- Material presets, gradients, and scene lighting controls
- Preview gizmos for move, rotate, and scale
- PNG, image sequence, and MP4 export
- Optional audio muxing for MP4 through `ffmpeg`
- Windows packaging support through PyInstaller and Inno Setup

## Screens

- `Scene Properties`: shape, material, gradient, lights, and base camera
- `Animator`: base/keyframe editing, transform and camera motion, segment preview
- `View / Render`: preview and final render settings, stereo controls, export options

## Requirements

- Windows
- Python 3.12 recommended
- `ffmpeg` available in `PATH` if you want MP4 audio muxing

## Run From Source

```powershell
pip install -r requirements.txt
python main.py
```

## Build Executable

This repository includes a PyInstaller spec and a PowerShell build script.

```powershell
pip install pyinstaller
.\build.ps1
```

Build output:

- `dist/IFS Animator/`
- `dist/IFS Animator/IFS Animator.exe`

Note: the packaged app is a `onedir` build. Distribute the entire `dist/IFS Animator/` folder, not only the `.exe`.

## Create Installer

1. Install Inno Setup.
2. Build the app first with `.\build.ps1`.
3. Open `installer.iss` in Inno Setup.
4. Click `Build`.

Installer output will be written to the `installer/` folder.

## Project Files

Project files are saved as JSON and include schema version metadata so older files can be migrated safely as the app evolves.

## Repository Layout

```text
assets/          App assets such as the icon
ifs_animator/    Core geometry and preview/render modules
main.py          Main desktop application entry point
build.ps1        PyInstaller build helper
IFSAnimator.spec PyInstaller spec
installer.iss    Inno Setup installer script
```

## Notes

- Stereo MP4/PNG output follows the current render settings.
- If `Crop Stereo Window` is enabled, stereo window adjustment reduces visible width instead of adding matte.
- The app currently uses `assets/app_icon.png`; for the best Windows result, replace it later with a multi-size `.ico` file.

## License

This project is released under the MIT License. See `LICENSE`.
