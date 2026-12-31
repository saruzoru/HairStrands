// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hsp::render {
void ObserveCall();

void Install();

void Submit(const std::vector<float>& xyz, std::uint32_t strands, std::uint32_t points, const std::vector<float>& mobility,
            const std::vector<float>& coat);

struct CoatSettings {
    bool on = true;
    float intensity = 1.0f;
    float gloss = 60.0f;
    float sky = 0.4f;
    float darkenVanilla = 0.35f;
    float extraAmbient = 0.f;
    float rootWidth = 0.22f, tipWidth = 0.10f;
};
void SetCoat(const CoatSettings& c);

struct CoatMesh {
    std::uint32_t strands = 0, points = 0;
    std::vector<float> uv;
    std::vector<std::uint32_t> boneIdx;
    std::vector<float> weights;
    void* diffuse = nullptr;
    float alphaRef = 0.3f;
    float hue[3] = {1, 1, 1};
};
void SetCoatMesh(const CoatMesh& m, std::uintptr_t key = 0);

void SubmitCoatFrame(const float* verts, std::size_t vertFloats, const float* bones, std::size_t boneFloats,
                     const float tintNow[3] = nullptr);
bool WantsPoints();

struct MotionVectorSettings {
    bool on = true;
    bool debug = false;
};
void SetMotionVectors(const MotionVectorSettings& s);

bool SetHairMesh(std::uintptr_t key, const CoatMesh& m, bool player);

bool SetHairUV(std::uintptr_t key, const std::vector<float>& uv);
void RemoveHairMesh(std::uintptr_t key);

bool WantsHairFrames();

bool HairFramesForMotion();

bool SubmitHairFrame(std::uintptr_t key, const float* drawnVerts, std::size_t vertexCount, const float* bones, std::size_t boneCount);

bool SubmitHairCoat(std::uintptr_t key, const float* coat, std::size_t strands, const float tint[3], const float hue[3],
                    const float head[3], const float* glintId = nullptr);

bool HairCoatDrawn(std::uintptr_t key);

void SetNpcCoat(bool on);

void SetPlayerHairCoat(bool wanted);

bool HairFramesForPlayerCoat();

void ClearSubmitted();

float RenderFocalPx();

bool CommunityShadersLoaded();

RE::NiColor ShadeAmbient();
void MirrorShade(RE::BSGeometry* from, RE::BSGeometry* to);
float SceneLight(float shade);

bool OwnSideNormals(int setting);

void SetTestLines(bool on);

void SetFrameCallback(void (*fn)());

void SetHookGate(bool (*fn)());

std::string StatusLine();

}
