cmake_minimum_required(VERSION 3.25)
project(HairStrands VERSION 0.14.11.8 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

set(HS_COMMONLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/CommonLibSSE-NG" CACHE PATH "CommonLibSSE-NG checkout")

if(MSVC)
  if(DEFINED ENV{VCPKG_ROOT})
    file(TO_CMAKE_PATH "$ENV{VCPKG_ROOT}" HS_VCPKG)
    file(TO_NATIVE_PATH "${HS_VCPKG}" HS_VCPKG_NATIVE)
    add_compile_options("/d1trimfile:${HS_VCPKG_NATIVE}\\" "/d1trimfile:${HS_VCPKG}/")
  endif()
  file(TO_NATIVE_PATH "${HS_COMMONLIB_DIR}" HS_CLIB_NATIVE)
  file(TO_NATIVE_PATH "${CMAKE_CURRENT_SOURCE_DIR}" HS_SRC_NATIVE)
  add_compile_options(
    "/d1trimfile:${HS_CLIB_NATIVE}\\"
    "/d1trimfile:${HS_COMMONLIB_DIR}/"
    "/d1trimfile:${HS_SRC_NATIVE}\\"
    "/d1trimfile:${CMAKE_CURRENT_SOURCE_DIR}/"
  )
endif()

add_library(strand_sim STATIC src/strand_sim.cpp src/wisp_rig.cpp src/layers.cpp src/head_sdf.cpp src/tan_handoff.cpp
            src/helmet_shell.cpp src/strand_hang.cpp src/torso_shell.cpp src/fine_ribbons.cpp
            src/split_rules.cpp src/split_draw.cpp src/split_sim.cpp src/split_hair.cpp)
target_include_directories(strand_sim PUBLIC src)

option(HS_BUILD_PLUGIN "Build the SKSE plugin (needs CommonLibSSE-NG)" ON)
if(HS_BUILD_PLUGIN)
  set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(ENABLE_SKYRIM_SE ON CACHE BOOL "" FORCE)
  set(ENABLE_SKYRIM_AE ON CACHE BOOL "" FORCE)
  set(ENABLE_SKYRIM_VR ON CACHE BOOL "" FORCE)
  set(COMMONLIB_ENABLE_IPO OFF CACHE BOOL "" FORCE)
  set(SKSE_SUPPORT_PATCH_SAFETY OFF CACHE BOOL "" FORCE)
  add_subdirectory("${HS_COMMONLIB_DIR}" CommonLib EXCLUDE_FROM_ALL)

  add_library(HairStrands SHARED src/main.cpp src/config.cpp src/menu.cpp src/world.cpp src/render.cpp src/helmet.cpp src/hair_mv.cpp
              src/layers_game.cpp
              src/tan_gpu.cpp
              src/npc_hair_override.cpp
              src/ext_game.cpp
              src/length_ui.cpp
              src/shell_game.cpp
              src/cape_link.cpp
              src/hair_report.cpp
              src/npc_catalog.cpp src/npc_portrait_mesh.cpp src/npc_portrait_dds.cpp src/npc_portrait.cpp
              src/gpu_fibers.cpp src/gpu_game.cpp)
  find_library(HS_TEX_LIB NAMES DirectXTex REQUIRED)
  target_link_libraries(HairStrands PRIVATE strand_sim CommonLibSSE::CommonLibSSE version d3d11 d3dcompiler "${HS_TEX_LIB}")
  target_precompile_headers(HairStrands PRIVATE src/pch.h)
  target_compile_definitions(HairStrands PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  if(MSVC)
    target_link_options(HairStrands PRIVATE "/PDBALTPATH:HairStrands.pdb")
  endif()
endif()
