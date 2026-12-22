# HairStrands

SKSE plugin for Vanilla Hair Remake Strands. The plugin simulates individual hair strands, adjusts hair length and checks for contact with the head, helmets, armor and capes.

## Build the DLL

Use Windows x64, MSVC with C++23 support, CMake 3.25 or later, Ninja and vcpkg. Set `VCPKG_ROOT` to your vcpkg checkout. From an x64 Visual Studio developer prompt in the repository root, run

```bat
git clone --recurse-submodules https://github.com/alandtse/CommonLibSSE-NG.git extern/CommonLibSSE-NG
"%VCPKG_ROOT%\vcpkg.exe" install spdlog fmt directxtk directxmath rapidcsv --triplet x64-windows-static-md
build.cmd
```

The reference build uses CommonLibSSE-NG 16.7.0 with OpenVR. To use an existing checkout, set `HS_COMMONLIB_DIR` to its root and skip the clone.

The output is `build\HairStrands.dll`. Install the DLL and settings in `SKSE\Plugins` alongside the matching converted hair, length marks, extension mesh and drip mesh. Hair assets are distributed separately.

Settings are in seven tabs in Mod Control Panel > Hair Strands > Settings. The five character sliders stay in the game save. Save settings writes the other controls to HairStrands.ini. Reload discards unsaved changes to those controls.

| Detail preset | Long strand limit | NPC limit | Full detail | NPC distance |
| --- | ---: | ---: | ---: | ---: |
| Performance | 1,280 | 3 | 1 | 600 |
| Default | 2,560 | 6 | 3 | 1,000 |
| Quality | 2,560 | 8 | 4 | 1,400 |

Performance turns off moving highlights and extra layers. Quality keeps extra layers visible farther away. The presets leave motion, collisions and character sliders alone. Changing a preset value shows Custom.

## Older scalp meshes

The `tools/bind_scalp.py` converter is for the original 0.13.23 meshes. Current converted meshes already have the scalp weights. The tool checks each input against `tools/bindings.sha256` and writes overrides to a new directory.

## Runtime

Skyrim SE and AE require the matching SKSE and Address Library. Skyrim VR: built in, never run. VR requires SKSEVR and VR Address Library for SKSEVR. The custom renderer hook stays off on VR and Skyrim 1.7 or later. Please report VR issues. The renderer hook at SE 99938 / AE 106583 checks its call site at installation and still needs an SE test.

## License

Copyright (C) 2026 Saruzoru

The plugin source is licensed under [GPL-3.0-or-later](LICENSE). It links CommonLibSSE-NG under the same license. Hair assets have separate permissions.

