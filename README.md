# Saru Hair Strands

Hair Strands moves individual strands on converted Skyrim hairstyles. The player and nearby NPCs can use GPU or Classic rendering. Wind, movement, contact, headgear and water affect the hair.

Install Core and Vanilla Hairstyles from Nexus Mods. Keep Faster HDT-SMP enabled. The optional Unlocked Hairstyles pack needs the original Vanilla Hair Remake Unlocked ESP and BSA. The meshes have separate permissions and are distributed on Nexus Mods.

## Settings

With SKSE Menu Framework, press F1 and open Hair Strands. General settings also live in `SKSE/Plugins/HairStrands.ini`.

- **Hair** selects the renderer, quality, length, curl, grain and reflections. GPU hair uses up to 12 followers per guide with the Author preset. Unsupported draws use Classic.
- **Movement** sets the hair’s response to turns, movement and impacts. The two Author buttons restore their respective groups of settings.
- **Wind and water** adjusts wind, soaking, drying and drips.
- **Helmets and clothes** controls fit and contact. Hoods can hide hair, show bangs or leave the hair visible.
- **NPCs and speed** sets actor limits and can restrict the system to followers.
- **NPC hair** previews hairstyles on the selected head, edits individual styles and can turn off strands for one NPC. Save the game to keep character changes.
- **Help** includes a hair report for bug reports.

Loose hair settles when an actor rests on their side during an OStim scene. OStim is optional.

## Compatibility

Use SKSE and Address Library for your game version. Tested on Skyrim AE 1.6.1170. The renderer still needs an SE 1.5.97 test.

Skyrim VR: built in, never run. VR uses Classic and requires VR Address Library for SKSEVR. The render hook, motion vectors and wet film are disabled in VR. Please report VR results.

## Build

Use Windows x64, Visual Studio with the C++ desktop workload and C++23 support, CMake 3.25 or later, Ninja and vcpkg.

1. Clone [CommonLibSSE-NG](https://github.com/alandtse/CommonLibSSE-NG) v16.7.0 with submodules into `extern/CommonLibSSE-NG`, or set `HS_COMMONLIB_DIR` to a checkout with OpenVR.
2. Set `VCPKG_ROOT` to your vcpkg checkout.
3. In an x64 developer prompt, run the following commands.

```bat
"%VCPKG_ROOT%\vcpkg.exe" install spdlog fmt directxtk directxtex directxmath rapidcsv --triplet x64-windows-static-md
build.cmd
```

The build produces `build/HairStrands.dll`. Install it and `HairStrands.ini` in `SKSE/Plugins` alongside the Core runtime assets.

## Source

- `strand_sim`, `solver_pool`, `strand_hang` and `ext_game` handle strand movement and added length.
- `gpu_game`, `gpu_fibers`, `gpu_shaders`, `render` and `layers_game` draw the hair.
- `helmet`, `head_sdf`, `torso_shell` and `cape_link` handle contact.
- `npc_catalog`, `npc_portrait`, `npc_style_io`, `menu` and `length_ui` handle previews, controls and saved styles.

## License

Copyright (C) 2026 Saruzoru

GPL-3.0-or-later. See [LICENSE](LICENSE). This program is distributed without any warranty.
The plugin links CommonLibSSE-NG, DirectX Tool Kit, DirectXTex, fmt and spdlog.
