// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "strand_hang.h"
#include "strand_sim.h"

#include <map>
#include <string>

namespace hsp {
struct Config {
    bool enabled = true;
    bool evenFrames = true;
    bool async = true;
    bool debugLog = false;
    int logEverySeconds = 10;

    int hairReportKey = 0;
    float indoorBreeze = 0.0f;

    bool collisionsOn = true;

    bool playerRigidBones = false;

    bool raceMenuHair = true;
    float colliderScale = 1.0f;
    float armourPadding = 1.0f;
    bool gearColliders = true;
    float gearColliderSize = 5.0f;

    bool bodyShell = true;
    float bodyShellMargin = 0.2f;

    bool shoulderPads = true;

    bool capeCollision = true;
    bool worldColliders = false;

    bool headSdfDump = false;

    bool helmetDump = false;

    bool wetnessOn = true;
    float rainSoakTime = 120.0f;
    float dryTime = 180.0f;
    float dryGameHours = 1.0f;

    float rainMaxWet = 0.85f;
    float fireDryBoost = 8.0f;
    float fireRadius = 450.0f;

    bool wetLook = true;
    float wetDarken = 0.3f;
    float wetDeepen = 1.5f;

    float wetDarkenVanilla = 0.35f;

    float wetGloss = 0.0f;

    float wetShine = 1.5f;

    float wetCoat = 0.7f;
    bool drips = true;
    float dripRate = 8.0f;
    float dripScale = 1.0f;

    bool coatPass = true;
    float coatIntensity = 1.0f;
    float coatGloss = 60.0f;
    float shadeLight = 0.0f;
    float coatSky = 0.4f;

    bool castShadows = true;
    bool receiveShadows = true;
    bool gpuHair = false;
    static constexpr int kGpuFollowerCounts[] = {2, 4, 8, 12};
    int gpuFollowers = 4;
    bool gpuSmooth = true;
    bool gpuTaper = true;
    bool gpuDensity = true;
    bool gpuStrandMaterial = true;
    float gpuCoarseness = .55f;
    float gpuGrain = 1.f;
    bool gpuReflections = true;
    float gpuSheen = 1.f;
    float gpuHighlight = 1.f;
    float gpuLuster = 1.f;
    float gpuRimLight = 1.f;
    bool gpuNpcs = true;
    bool gpuAdaptive = true;

    bool testLines = false;

    bool hairMotionVectors = true;
    bool hairMVDebug = false;

    bool liveTangents = true;
    int guideCount = 512;
    int physicsHz = 60;
    float layerDensity = 0.5f;
    int tangentInterval = 3;

    float faceCamera = 1.0f;
    float minPixelWidth = 0.75f;

    int shadingNormals = -1;

    float strandAlphaCutoff = 0.15f;

    bool hairLayers = true;
    float layerDistance = 260.0f;
    bool hairLayersNPCs = false;

    float layerWidth = 0.4f;

    float layerMinPixels = 2.0f;

    float layerMinPixelsPlayer = 1.0f;

    static constexpr bool kSplitEndsReady = false;
    bool splitEnds = kSplitEndsReady;
    int splitParts = 2;
    float splitDistance = 200.0f;
    float splitShare = 1.0f;
    bool splitAuto = true;

    bool hairLength = true;
    float hairLengthDefault = 0.0f;

    float hairLengthVariationDefault = 0.0f;
    float hairLengthTaperDefault = 0.0f;

    float hairCurlDefault = 0.0f;
    float hairGreaseDefault = 0.0f;
    std::string hairLengthOff;

    int hairLengthSlots = 4;

    bool hairLengthLively = false;

    bool hairLengthDebugTint = false;
    bool hairLayersWithLength = true;
    bool raceMenuRows = true;
    hs::HangParams hang;

    bool npcs = true;
    bool npcFollowersOnly = false;
    bool seranaHair = true;
    float npcMax = 6.0f;
    float npcDistance = 1000.0f;
    float npcFullRate = 3.0f;

    bool npcScenes = true;
    float npcCloseFirst = 300.0f;
    float npcFade = 0.25f;
    float npcSceneRange = 250.0f;
    bool npcWetLook = true;
    bool npcCollisions = true;

    bool helmetHair = true;
    bool helmetHairNPCs = true;

    bool helmetIgnoreFsmp = true;

    bool sceneIgnoreFsmp = true;

    int helmetHoodMode = 0;
    int fineStrands = 1365;
    float helmetMargin = 0.75f;
    float helmetRimFeather = 1.8f;
    float helmetRimSlope = 1.8f;
    bool helmetShell = true;

    std::map<std::string, float> boneMobility, boneBend;
    hs::Params p;
};

Config& Cfg();
const Config& NormalConfig();
Config DefaultConfig();
bool LoadConfig(Config& out);

bool SaveConfig(const Config& now, const Config& last);

enum class Preset { Subtle, Natural, Lively, Free };
void ApplyPreset(Preset p, hs::Params& out);

bool HairLengthOffHas(const std::string& list, const std::string& hair);
void HairLengthOffSet(std::string& list, const std::string& hair, bool off);

}
