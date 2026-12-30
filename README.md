# Saru Hair Strands

SKSE plugin for Skyrim SE/AE (Skyrim VR built in, never run). Moves hair made of single strands: wind, running, hits,
contact with the head, body, headgear, armour and capes, rain and water. Close to the camera it draws two more
layers of strands. Loose hair can grow longer on the player and selected NPCs. Settings in `SKSE/Plugins/HairStrands.ini` or, with SKSE
Menu Framework, in game (F1).

**NPC hair length (experimental)** starts with an empty list. Open Hair Strands in F1 and add a nearby NPC.
Set length, uneven ends, thin ends, curl and grease for that NPC. Save the game to keep the list.
Up to 16 selected NPCs use separate slots. Visible NPCs keep priority outside the usual count and distance limits.
Use the matching Core package for the four NPC extension templates.

During OStim scenes, loose strands settle when the actor rests with their head sideways. Turning the head or getting up restores normal movement.

The plugin moves hair whose mesh carries its strand tag. Those meshes are part of the mod's download and are not in
this repository.

Skyrim VR: the build includes it (`ENABLE_SKYRIM_VR=ON`) but it has never been run. It needs VR Address Library for
SKSEVR. The render hook (motion vectors and the water film on wet hair) is off in VR.

## Build

Requirements: Windows x64, Visual Studio with the C++ desktop workload (C++23), CMake 3.25+, Ninja and vcpkg.

1. Clone [CommonLibSSE-NG](https://github.com/alandtse/CommonLibSSE-NG) v16.7.0 with its submodules (OpenVR, for Skyrim VR)
   into `extern/CommonLibSSE-NG`, or set `HS_COMMONLIB_DIR` to an existing checkout.
2. Set `VCPKG_ROOT` and install the packages:

```
"%VCPKG_ROOT%\vcpkg.exe" install spdlog fmt directxtk directxmath rapidcsv --triplet x64-windows-static-md
```

3. From a VS x64 developer prompt:

```
build.cmd
```

Output: `build/HairStrands.dll`. Install layout:

```
SKSE/Plugins/HairStrands.dll
SKSE/Plugins/HairStrands.ini        (from HairStrands.ini)
```

## Source layout

- `src/strand_sim.*`, `src/solver_pool.h`: strand solver, on worker threads.
- `src/strand_hang.*`, `src/ext_game.*`: added hair length.
- `src/layers.*`, `src/layers_game.*`: the close-up strands.
- `src/head_sdf.*`, `src/helmet.*`, `src/helmet_shell.*`, `src/torso_shell.*`, `src/shell_game.*`, `src/pad_field.h`: head, headgear and armour contact.
- `src/cape_link.*`: contact with capes moved by Dynamic Cloaks.
- `src/world.*`, `src/wet_rules.h`: wind, rain, water, wetness.
- `src/render.*`, `src/hair_mv.*`, `src/tan_gpu.*`: motion vectors, wet film, highlights.
- `src/npc_hair_override.*`: hairstyle overrides.
- `src/npc_length.h`: priority for saved NPCs.
- `src/menu.*`, `src/length_ui.*`, `src/config.*`: settings, RaceMenu sliders.
- `src/hair_report.*`: the hair report for bug reports.

## License

Copyright (C) 2026 Saruzoru

GPL-3.0-or-later. See [LICENSE](LICENSE). This program is distributed without any warranty.
Statically links CommonLibSSE-NG (GPL-3.0-or-later). The hair meshes have their own permissions.
