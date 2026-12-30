// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "config.h"
#include "strand_sim.h"

namespace hsp::world {
void RegisterEvents();

struct Frame {
    std::vector<hs::Capsule> colliders;
    std::vector<hs::Plane> planes;
    float waterZ = -1e30f;
    float wetness = 0;
    hs::V3 kick{};
    bool raining = false;
    float rainIntensity = 0;
    float heat = 0;
    float exposure = 1;
    int gear = 0;
    float armourPad = 0;
    float timescale = 20;
    double skippedHours = 0;
};

struct HairZone { hs::V3 lo, hi; };
inline constexpr float kHandRigReach = 30.0f;

void Gather(RE::PlayerCharacter* player, float dt, float underwaterShare, const Config& cfg, Frame& out,
            const std::vector<HairZone>* zones = nullptr);
void ResetCaches();
void ForgetGameClock();

struct BodyCache {
    const void* root = nullptr;
    std::unordered_map<std::string, RE::NiPointer<RE::NiAVObject>> bones;
};
void GatherBody(RE::Actor* actor, BodyCache& cache, float pad, const Config& cfg, std::vector<hs::Capsule>& out, bool external = false,
                const std::vector<HairZone>* zones = nullptr);
void AppendExternalFace(RE::Actor* actor, BodyCache& cache, const Config& cfg, std::vector<hs::Capsule>& out);
void AppendPlayerExternalFace(RE::Actor* player, const Config& cfg, std::vector<hs::Capsule>& out);

void GatherWorldPlanes(RE::Actor* actor, const Config& cfg, std::vector<hs::Plane>& out);

void GatherSceneBed(RE::Actor* actor, std::vector<hs::Plane>& out);
float ArmourFactor(RE::Actor* actor);

}
