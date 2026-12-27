// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "config.h"
#include "head_sdf.h"
#include "strand_sim.h"

#include <chrono>
#include <memory>
#include <vector>

namespace hsp::helmet {
void RegisterEvents();

RE::TESObjectARMO* WornArmor(RE::Actor* actor, RE::BGSBipedObjectForm::BipedObjectSlot slot);
bool VisibleHairHelmet(RE::Actor* actor, const Config& cfg);
bool HasOpenHeadgear(RE::Actor* actor, const Config& cfg);
int HeadgearShelterClass(RE::Actor* actor);

bool HeadgearHidesHair(RE::Actor* actor);

bool HoodHidesHair(RE::Actor* actor, const Config& cfg);

bool HairShapeHidden(RE::BSGeometry* shape, bool sharedParent = false);

std::uint32_t HideLikeHeadgear(RE::Actor* actor, RE::NiAVObject* piece);

void SetGpuReadThread(unsigned long tid);
void SyncActor(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim& sim,
               const Config& cfg, bool forceRebuild = false);

void RestoreActor(RE::FormID id, RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim* sim, bool mayRehide);
void MarkAllDirty();

void ResetAll(bool mayRehide);

std::uint32_t PlayerHeadEquipSerial();

struct HeadSdfState {
    std::shared_ptr<hs::SdfBakeJob> job;
    hs::M34 jobToSkin;
    std::uint64_t jobKey = 0;
    std::uint64_t key = 0;
    std::uint64_t failKey = 0;
    int fails = 0;
    std::chrono::steady_clock::time_point retryAt{};
    std::chrono::steady_clock::time_point lastBakeAt{};
    std::vector<std::uint32_t> probe;
    std::vector<hs::V3> probePos;
    std::uint32_t calls = 0;
    float extractMs = 0.0f;
    bool menuOpen = false;
    bool loggedOff = false;

    std::vector<std::uint8_t> dumpRaw;
    std::string dumpJson;
    int dumpStage = 0;
    int dumpBig = 0;
    std::chrono::steady_clock::time_point dumpLateAt{};
};

void SyncHeadSdf(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim& sim, const Config& cfg, HeadSdfState& st,
                 bool d3dOk);

void SetAddedHairShapes(RE::FormID id, const std::vector<RE::BSDynamicTriShape*>& shapes);

struct CapFit {
    std::uint32_t verts = 0, inside = 0, lifted = 0, left = 0, skipped = 0, faceTris = 0;
    float deepest = 0.0f;
    float maxMove = 0.0f;
    float ms = 0.0f;
};
bool FitCapToHead(RE::Actor* actor, RE::BSDynamicTriShape* cap, float clearance, bool d3dOk, CapFit& out, std::string& why);

bool ReportHeadTris(RE::Actor* actor, std::vector<float>& worldTris, std::string& what);

}
