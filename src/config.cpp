// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "config.h"

#include <cctype>

namespace hsp {
namespace {
constexpr const char* kIniPath = "Data/SKSE/Plugins/HairStrands.ini";

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}
}

namespace {
bool SameName(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return true;
}
template <class Fn>
void EachName(const std::string& list, Fn&& fn) {
    std::size_t at = 0;
    while (at <= list.size()) {
        std::size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        const std::string name = trim(list.substr(at, end - at));
        if (!name.empty()) fn(name);
        at = end + 1;
    }
}
}

bool HairLengthOffHas(const std::string& list, const std::string& hair) {
    if (list.empty() || hair.empty()) return false;
    bool hit = false;
    EachName(list, [&](const std::string& n) { hit = hit || SameName(n, hair); });
    return hit;
}
void HairLengthOffSet(std::string& list, const std::string& hair, bool off) {
    if (hair.empty() || hair.find(',') != std::string::npos) return;
    std::string out;
    EachName(list, [&](const std::string& n) {
        if (SameName(n, hair)) return;
        if (!out.empty()) out += ",";
        out += n;
    });
    if (off) {
        if (!out.empty()) out += ",";
        out += hair;
    }
    list = std::move(out);
}

Config& Cfg() {
    static Config c = DefaultConfig();
    return c;
}

static hs::Params NormalMotion() {
    hs::Params p;
    p.freedomTip = 2.28f;
    p.freedomGamma = 1.41f;
    p.fillFreedomScale = 1.0f;
    p.stiffness = 24.0f;
    p.damping = 4.2f;
    p.inertia = 0.4f;
    p.limitSoftness = 12.0f;
    p.bend = 0.45f;
    p.variation = 1.0f;
    p.cardFollow = 0.0f;
    p.keepWaves = 0.3f;
    p.weight = 1.0f;
    p.windResponse = hs::Params::kMenuWind;
    p.windTurbulence = 1.0f;
    p.gustSpeed = 0.88f;
    p.messiness = 0.71f;
    p.messSpeed = 0.75f;
    p.moveWind = hs::Params::kMenuMoveWind;
    p.maxAirSpeed = 403.0f;
    p.clumping = 0.0f;
    p.lockClumping = 0.5f;
    p.lockVariation = 0.0f;
    p.lockSpeed = 1.0f;
    p.guideBend = 3.0f;
    p.guideStiffness = 0.0f;
    p.guideDamping = 4.5f;
    p.guideInertia = 1.0f;
    p.guideWeight = 0.0f;
    return p;
}

bool LoadConfig(Config& cfg) {
    cfg = DefaultConfig();
    std::ifstream f(kIniPath);
    if (!f) {
        spdlog::warn("Cannot read HairStrands.ini");
        return false;
    }
    std::unordered_map<std::string, std::string> kv;
    std::string line, section;
    cfg.boneMobility.clear();
    cfg.boneBend.clear();
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        if (line[0] == '[') { section = line; continue; }
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq)), v = line.substr(eq + 1);
        const auto c = v.find(';');
        if (c != std::string::npos) v = v.substr(0, c);
        v = trim(v);
        if (section == "[BoneMobility]" || section == "[BoneBend]") {
            try {
                const float x = std::clamp(std::stof(v), 0.0f, 1.0f);
                (section == "[BoneMobility]" ? cfg.boneMobility : cfg.boneBend)[k] = x;
            } catch (...) {}
            continue;
        }
        kv[k] = v;
    }
    if (f.bad()) return false;
    auto F = [&](const char* k, float& out, float lo, float hi) {
        auto it = kv.find(k);
        if (it == kv.end()) return;
        try { const float v = std::stof(it->second); if (std::isfinite(v)) out = std::clamp(v, lo, hi); } catch (...) {}
    };
    auto B = [&](const char* k, bool& out) { auto it = kv.find(k); if (it != kv.end()) out = it->second != "0"; };
    auto I = [&](const char* k, int& out, int lo, int hi) {
        auto it = kv.find(k);
        if (it == kv.end()) return;
        try { out = std::clamp(std::stoi(it->second), lo, hi); } catch (...) {}
    };
    B("bEnabled", cfg.enabled);
    B("bAsync", cfg.async);
    B("bEvenLateFrames", cfg.evenFrames);
    B("bDebugLog", cfg.debugLog);
    B("bRaceMenuHair", cfg.raceMenuHair);
    B("bTestLines", cfg.testLines);
    B("bHairMotionVectors", cfg.hairMotionVectors);
    B("bHairMVDebug", cfg.hairMVDebug);
    const auto gpuSwitch = [&](const char* key, bool& value) {
        const auto it = kv.find(key);
        if (it != kv.end() && (it->second == "0" || it->second == "1")) value = it->second == "1";
    };
    gpuSwitch("bGPUHair", cfg.gpuHair);
    if (auto it = kv.find("iGPUFollowers"); it != kv.end()) {
        for (int n : Config::kGpuFollowerCounts)
            if (it->second == std::to_string(n)) cfg.gpuFollowers = n;
    }
    gpuSwitch("bGPUSmooth", cfg.gpuSmooth);
    gpuSwitch("bGPUTaper", cfg.gpuTaper);
    gpuSwitch("bGPUDensity", cfg.gpuDensity);
    gpuSwitch("bGPUStrandMaterial", cfg.gpuStrandMaterial);
    F("fGPUCoarseness", cfg.gpuCoarseness, 0.f, 1.f);
    F("fGPUGrain", cfg.gpuGrain, 0.f, 1.5f);
    gpuSwitch("bGPUReflections", cfg.gpuReflections);
    F("fGPUSheen", cfg.gpuSheen, 0.f, 2.f);
    F("fGPUHighlight", cfg.gpuHighlight, 0.f, 2.f);
    F("fGPULuster", cfg.gpuLuster, 0.f, 2.f);
    F("fGPURimLight", cfg.gpuRimLight, 0.f, 2.f);
    gpuSwitch("bGPUNPCs", cfg.gpuNpcs);
    gpuSwitch("bGPUAdaptive", cfg.gpuAdaptive);
    I("iLogEverySeconds", cfg.logEverySeconds, 0, 3600);
    if (auto it = kv.find("iHairReportKey"); it != kv.end()) {
        try { cfg.hairReportKey = std::clamp(std::stoi(it->second, nullptr, 0), 0, 255); } catch (...) {}
    }
    auto& p = cfg.p;
    F("fFreedomTip", p.freedomTip, 0.0f, 20.0f);
    F("fFreedomGamma", p.freedomGamma, 0.2f, 5.0f);
    F("fFillFreedomScale", p.fillFreedomScale, 0.0f, 1.0f);
    F("fStiffness", p.stiffness, 0.0f, 2000.0f);
    F("fDamping", p.damping, 0.0f, 100.0f);
    B("bMotionPreview", p.motionPreview);
    F("fTurnSwing", p.turnSwing, 0.0f, 1.25f);
    F("fInertia", p.inertia, 0.0f, 1.0f);
    F("fLimitSoftness", p.limitSoftness, 0.0f, 20.0f);
    F("fBend", p.bend, 0.0f, 1.0f);
    F("fVariation", p.variation, 0.0f, 1.0f);
    F("fHeadMargin", p.headMargin, 0.0f, 5.0f);
    F("fTeleportDistance", p.teleportDistance, 5.0f, 10000.0f);

    F("fFixedStep", p.fixedStep, 0.0f, 0.05f);
    F("fCardFollow", p.cardFollow, 0.0f, 1.0f);
    F("fKeepWaves", p.keepWaves, 0.0f, 1.0f);
    F("fWeight", p.weight, 0.0f, 2.0f);
    F("fWindResponse", p.windResponse, 0.0f, 20.25f);
    F("fWindTurbulence", p.windTurbulence, 0.0f, 1.0f);
    F("fGustSpeed", p.gustSpeed, 0.05f, 5.0f);
    F("fWindOwnGusts", p.windOwn, 0.0f, 1.0f);
    F("fMessiness", p.messiness, 0.0f, 1.0f);
    F("fMessSpeed", p.messSpeed, 0.0f, 2.0f);
    F("fMessStillAir", p.messStillAir, 0.0f, 1.0f);
    F("fIndoorBreeze", cfg.indoorBreeze, 0.0f, 1.0f);
    F("fMoveWind", p.moveWind, 0.0f, 2.0f);
    F("fMaxAirSpeed", p.maxAirSpeed, 50.0f, 3000.0f);
    B("bCollisions", cfg.collisionsOn);
    B("bPlayerRigidBones", cfg.playerRigidBones);
    F("fStrandAlphaCutoff", cfg.strandAlphaCutoff, 0.0f, 0.9f);
    F("fColliderScale", cfg.colliderScale, 0.2f, 3.0f);
    F("fArmourPadding", cfg.armourPadding, 0.0f, 5.0f);
    F("fColliderMargin", p.colliderMargin, 0.0f, 3.0f);
    B("bGearColliders", cfg.gearColliders);
    F("fGearColliderSize", cfg.gearColliderSize, 0.0f, 20.0f);
    B("bBodyShell", cfg.bodyShell);
    F("fBodyShellMargin", cfg.bodyShellMargin, 0.0f, 3.0f);
    B("bShoulderPads", cfg.shoulderPads);
    B("bCapeCollision", cfg.capeCollision);
    B("bWorldColliders", cfg.worldColliders);
    B("bHeadSDF", p.headSDF);
    B("bEarRule", p.earRule);
    F("fEarOverHide", p.earOverHide, 0.0f, 3.0f);
    B("bHeadSDFDump", cfg.headSdfDump);
    B("bHelmetDump", cfg.helmetDump);
    F("fBuoyancy", p.buoyancy, 0.0f, 2.0f);
    F("fWaterFreedom", p.waterFreedom, 1.0f, 10.0f);
    F("fWaterDrag", p.waterDrag, 0.0f, 30.0f);
    B("bWetness", cfg.wetnessOn);
    F("fRainSoakTime", cfg.rainSoakTime, 5.0f, 3600.0f);
    F("fDryTime", cfg.dryTime, 5.0f, 3600.0f);
    F("fDryGameHours", cfg.dryGameHours, 0.0f, 24.0f);
    F("fRainMaxWet", cfg.rainMaxWet, 0.0f, 1.0f);
    F("fFireDryBoost", cfg.fireDryBoost, 0.0f, 50.0f);
    F("fFireRadius", cfg.fireRadius, 50.0f, 3000.0f);
    F("fWetHeavier", p.wetHeavier, 0.0f, 5.0f);
    F("fWetCalmer", p.wetCalmer, 0.0f, 1.0f);
    F("fWetClump", p.wetClump, 0.0f, 1.0f);
    F("fWetTighten", p.wetTighten, 0.0f, 1.0f);
    B("bWetLook", cfg.wetLook);
    F("fWetDarken", cfg.wetDarken, 0.0f, 0.9f);
    F("fWetDeepen", cfg.wetDeepen, 0.0f, 4.0f);
    F("fWetDarkenVanilla", cfg.wetDarkenVanilla, 0.0f, 0.9f);
    F("fWetHang", p.wetHang, 0.0f, 1.0f);
    F("fWetFlatten", p.wetFlatten, 0.0f, 1.0f);
    F("fWetScalpGap", p.wetScalpGap, 0.0f, 3.0f);
    F("fWetTwist", p.wetTwist, 0.0f, 3.0f);
    F("fWetLockClump", p.wetLockClump, 0.0f, 1.0f);
    F("fWetGloss", cfg.wetGloss, 0.0f, 10.0f);
    F("fWetShine", cfg.wetShine, -0.95f, 10.0f);
    F("fWetCoat", cfg.wetCoat, 0.0f, 1.0f);
    F("fWetThin", p.wetThin, 0.0f, 0.8f);
    B("bDrips", cfg.drips);
    F("fDripRate", cfg.dripRate, 0.0f, 60.0f);
    F("fDripScale", cfg.dripScale, 0.05f, 3.0f);
    B("bCoat", cfg.coatPass);
    F("fCoatIntensity", cfg.coatIntensity, 0.0f, 10.0f);
    F("fCoatGloss", cfg.coatGloss, 10.0f, 4000.0f);
    F("fCoatSky", cfg.coatSky, 0.0f, 5.0f);
    F("fShadeLight", cfg.shadeLight, 0.0f, 2.0f);
    F("fWetSag", p.wetSag, 0.0f, 2.0f);
    F("fWetCollapse", p.wetCollapse, 0.0f, 1.0f);
    F("fWetStick", p.wetStick, 0.0f, 1.0f);
    F("fWetStickRange", p.wetStickRange, 0.0f, 10.0f);
    F("fWetCurl", p.wetCurl, 0.0f, 3.0f);
    F("fWetMess", p.wetMess, 0.0f, 3.0f);
    F("fFlyaway", p.flyaway, 0.0f, 0.5f);
    F("fFlyawayFreedom", p.flyawayFreedom, 0.0f, 6.0f);
    B("bCastShadows", cfg.castShadows);
    B("bReceiveShadows", cfg.receiveShadows);
    F("fImpulseScale", p.impulseScale, 0.0f, 5.0f);
    F("fClumping", p.clumping, 0.0f, 1.0f);
    F("fLockClumping", p.lockClumping, 0.0f, 1.0f);
    F("fLockVariation", p.lockVariation, 0.0f, 1.0f);
    F("fLockSpeed", p.lockSpeed, 0.01f, 2.0f);
    F("fFadeStart", p.fadeStart, 0.0f, 10000.0f);
    F("fFadeEnd", p.fadeEnd, 1.0f, 20000.0f);
    F("fFadeAmount", p.fadeAmount, 0.0f, 1.0f);
    B("bLiveTangents", cfg.liveTangents);
    if (const auto it = kv.find("iPlayerGuideCount"); it != kv.end()) {
        const auto& v = it->second;
        cfg.guideCount = v == "256" ? 256 : v == "512" ? 512 : v == "1024" ? 1024 : 0;
    }
    if (const auto it = kv.find("iPlayerPhysicsHz"); it != kv.end()) {
        const auto& v = it->second;
        cfg.physicsHz = v == "30" ? 30 : v == "45" ? 45 : v == "60" ? 60 : v == "90" ? 90 : 0;
    }
    F("fPlayerLayerDensity", cfg.layerDensity, 0.0f, 1.0f);
    I("iTangentInterval", cfg.tangentInterval, 1, 4);
    F("fFaceCamera", cfg.faceCamera, 0.0f, 1.0f);
    F("fMinPixelWidth", cfg.minPixelWidth, 0.0f, 4.0f);
    I("iShadingNormals", cfg.shadingNormals, -1, 1);
    B("bHairLayers", cfg.hairLayers);
    F("fLayerDistance", cfg.layerDistance, 20.0f, 2000.0f);
    B("bHairLayersNPCs", cfg.hairLayersNPCs);
    F("fLayerWidth", cfg.layerWidth, 0.05f, 2.0f);
    F("fLayerMinPixels", cfg.layerMinPixels, 0.0f, 8.0f);
    F("fLayerMinPixelsPlayer", cfg.layerMinPixelsPlayer, 0.0f, 8.0f);
    if (Config::kSplitEndsReady) {
        B("bSplitEnds", cfg.splitEnds);
        I("iSplitParts", cfg.splitParts, 2, 4);
        F("fSplitDistance", cfg.splitDistance, 20.0f, 2000.0f);
        F("fSplitShare", cfg.splitShare, 0.0f, 1.0f);
        B("bSplitAuto", cfg.splitAuto);
    }
    B("bHairLength", cfg.hairLength);
    F("fHairLength", cfg.hairLengthDefault, 0.0f, 1.0f);
    F("fHairLengthVariation", cfg.hairLengthVariationDefault, 0.0f, 1.0f);
    F("fHairLengthTaper", cfg.hairLengthTaperDefault, 0.0f, 1.0f);
    F("fHairCurl", cfg.hairCurlDefault, 0.0f, 1.0f);
    F("fHairGrease", cfg.hairGreaseDefault, 0.0f, 1.0f);
    {
        auto& hg = cfg.hang;
        F("fHairLengthWaves", hg.waves, 0.f, 1.5f);
        F("fHairLengthLockSeparation", hg.lockSeparation, 0.f, 1.5f);
        F("fHairLengthLayeredEnds", hg.layeredEnds, 0.f, 1.5f);
        F("fHairLengthFlyaways", hg.flyaways, 0.f, 1.5f);
        F("fHairLengthEnd", hg.endZ, -60.0f, -8.0f);
        F("fHairLengthRagged", hg.ragged, 0.0f, 6.0f);
        F("fHairLengthWidth", hg.width, 0.05f, 1.0f);

        int tuning = 1;
        I("iHairLengthTuning", tuning, 1, 1000);
        const bool tuned = tuning >= 2;
        I("iHairLengthChains", hg.guides, 16, 256);
        I("iHairLengthChainPoints", hg.points, 4, 16);
        I("iHairLengthIterations", hg.iterations, 1, 6);
        F("fHairLengthWeight", hg.weight, 0.0f, 3.0f);
        F("fHairLengthInertia", hg.inertia, 0.0f, 1.0f);
        F("fHairLengthTurnInertia", hg.turnInertia, 0.0f, 1.0f);
        if (tuned) F("fHairLengthDamping", hg.damping, 0.0f, 20.0f);
        F("fHairLengthWind", hg.wind, 0.0f, 10.0f);
        F("fHairLengthStiffness", hg.stiffness, 0.0f, 1.0f);
        F("fHairLengthMaxBend", hg.maxBend, 5.0f, 120.0f);
        F("fHairLengthFriction", hg.friction, 0.0f, 1.0f);
        F("fHairLengthCohesion", hg.cohesion, 0.0f, 1.0f);
        F("fHairLengthLayerGap", hg.layerGap, 0.0f, 2.0f);
        F("fHairLengthLodNear", hg.lodNear, 50.0f, 5000.0f);
        F("fHairLengthLodFar", hg.lodFar, 100.0f, 10000.0f);
        B("bHairLengthSleep", hg.sleep);
        B("bHairLengthLively", cfg.hairLengthLively);
        if (auto it = kv.find("sHairLengthOff"); it != kv.end()) cfg.hairLengthOff = it->second;
        I("iHairLengthPlayerSlots", cfg.hairLengthSlots, 1, 4);
        B("bHairLengthDebugTint", cfg.hairLengthDebugTint);
        B("bHairLayersWithLength", cfg.hairLayersWithLength);
        B("bRaceMenuExperimental", cfg.raceMenuRows);
    }
    B("bGuides", p.guides);
    F("fGuideBend", p.guideBend, 0.0f, 89.0f);
    F("fGuideStiffness", p.guideStiffness, 0.0f, 500.0f);
    F("fGuideDamping", p.guideDamping, 0.0f, 50.0f);
    F("fGuideInertia", p.guideInertia, 0.0f, 1.0f);
    F("fGuideShape", p.guideShape, 0.0f, 1.0f);
    F("fGuideWeight", p.guideWeight, 0.0f, 2.0f);
    F("fGuideWind", p.guideWind, 0.0f, 3.0f);
    B("bNPCs", cfg.npcs);
    B("bNPCFollowersOnly", cfg.npcFollowersOnly);
    B("bSeranaHair", cfg.seranaHair);
    F("iMaxNPCs", cfg.npcMax, 0.0f, 16.0f);
    F("fNPCDistance", cfg.npcDistance, 100.0f, 8000.0f);
    F("iNPCFullRate", cfg.npcFullRate, 0.0f, 16.0f);
    B("bNPCScenesFirst", cfg.npcScenes);
    F("fNPCCloseFirst", cfg.npcCloseFirst, 0.0f, 1000.0f);
    F("fNPCFadeSeconds", cfg.npcFade, 0.0f, 1.0f);
    F("fNPCSceneRange", cfg.npcSceneRange, 50.0f, 1000.0f);
    B("bNPCWetLook", cfg.npcWetLook);
    B("bNPCCollisions", cfg.npcCollisions);
    B("bHelmetHair", cfg.helmetHair);
    B("bHelmetHairNPCs", cfg.helmetHairNPCs);
    B("bHelmetIgnoreFSMP", cfg.helmetIgnoreFsmp);
    B("bSceneIgnoreFSMP", cfg.sceneIgnoreFsmp);
    I("iHelmetHoodMode", cfg.helmetHoodMode, 0, 2);
    I("iHelmetHairSmoothness", cfg.p.helmetSmooth, 0, 2);
    I("iHelmetHairStrands", cfg.fineStrands, 0, 1365);
    F("fHelmetMargin", cfg.helmetMargin, 0.0f, 3.0f);
    F("fHelmetRimFeather", cfg.helmetRimFeather, 0.5f, 6.0f);
    F("fHelmetRimSlope", cfg.helmetRimSlope, 0.0f, 5.0f);
    B("bHelmetShell", cfg.helmetShell);
    return true;
}

const Config& NormalConfig() {
    static const Config normal = [] {
        Config c;
        c.p = NormalMotion();
        c.rainSoakTime = 90.f;
        return c;
    }();
    return normal;
}

Config DefaultConfig() {
    Config c = NormalConfig();
    c.gpuHair = true;
    c.gpuFollowers = 12;
    c.gpuGrain = 1.5f;
    c.gpuCoarseness = 1.f;
    c.guideCount = 0;
    c.physicsHz = 0;
    c.layerDensity = 1.f;
    c.tangentInterval = 1;
    c.layerDistance = 400.f;
    c.layerMinPixelsPlayer = .8f;
    c.npcMax = 8.f;
    c.npcFullRate = 4.f;
    c.npcDistance = 1400.f;
    c.wetShine = .87f;
    c.coatIntensity = .58f;
    c.p.freedomTip = 1.2f;
    c.p.stiffness = 45.f;
    c.p.damping = 6.5f;
    c.p.inertia = .22f;
    c.p.weight = .69f;
    c.p.lockClumping = .44f;
    c.p.flyaway = .5f;
    c.hang.inertia = .45f;
    c.hang.damping = 4.5f;
    return c;
}

namespace {
struct Entry {
    std::string section, key, value;
};

struct Sheet {
    std::string text, section;
    std::vector<Entry> entries;

    void Head(const char* name) {
        section = name;
        text += (text.empty() ? "" : "\n") + section + "\n";
    }
    void Gap() { text += "\n"; }
    void Note(std::string_view lines) {
        for (;;) {
            const auto end = lines.find('\n');
            text += "; ";
            text += lines.substr(0, end);
            text += "\n";
            if (end == std::string_view::npos) return;
            lines.remove_prefix(end + 1);
        }
    }
    void Put(const char* key, const std::string& value) {
        text += std::format("{}={}\n", key, value);
        entries.push_back({section, key, value});
    }
    void Put(const char* key, float value) { Put(key, std::format("{:.4g}", value)); }
    void Put(const char* key, int value) { Put(key, std::to_string(value)); }
    void Put(const char* key, bool value) { Put(key, std::string(value ? "1" : "0")); }
};

Sheet Write(const Config& c) {
    const auto& p = c.p;
    const auto& h = c.hang;
    Sheet s;
    s.Note("Hair Strands settings\n"
           "Most of them are also in the game: SKSE Menu Framework (F1), Hair Strands. That menu saves its changes to this file.\n"
           "After you edit this file, start the game again, or use \"Read the settings file again\" on the menu's Help page.\n"
           "Switches: 1 is on, 0 is off. Distances are in game units: 70 units are about 1 metre, 1 unit is 1.4 cm.");

    s.Head("[General]");
    s.Note("the whole mod. 0: hair moves as it does without this mod, and added length is hidden");
    s.Put("bEnabled", c.enabled);
    s.Note("hair is calculated on other CPU cores while the game goes on. 0: the game waits for it in every frame");
    s.Put("bAsync", c.async);
    s.Put("bEvenLateFrames", c.evenFrames);
    s.Note("hair keeps moving while RaceMenu is open");
    s.Put("bRaceMenuHair", c.raceMenuHair);
    s.Note("a key that saves a hair report for a bug report, in the game and in RaceMenu. The menu has a button for it (page Help).\n"
           "The files are 3 to 6 MB and go to My Games\\Skyrim Special Edition\\SKSE\\HairStrands_reports.\n"
           "0 = no key, or a DirectInput key number: 199 Home, 207 End, 210 Insert. ReShade opens its menu with Home");
    s.Put("iHairReportKey", c.hairReportKey);
    s.Note("HairStrands.log: seconds between two lines about movement and speed (0 = none)");
    s.Put("iLogEverySeconds", c.logEverySeconds);
    s.Note("HairStrands.log: write every detail, for finding a bug");
    s.Put("bDebugLog", c.debugLog);

    s.Head("[Length]");
    s.Note("Length, uneven ends, thin ends, curl and grease belong to your character and are saved in your save game. Their\n"
           "sliders are in the menu and in RaceMenu (Hair tab). Loose hair gets longer. Tied parts and stubble do not.");
    s.Gap();
    s.Note("added length. 0: switched off completely");
    s.Put("bHairLength", c.hairLength);
    s.Note("the five sliders of a character that has not set them yet (0 to 1)");
    s.Put("fHairLength", c.hairLengthDefault);
    s.Put("fHairLengthVariation", c.hairLengthVariationDefault);
    s.Put("fHairLengthTaper", c.hairLengthTaperDefault);
    s.Put("fHairCurl", c.hairCurlDefault);
    s.Put("fHairGrease", c.hairGreaseDefault);
    s.Note("show the five sliders in RaceMenu, from the next time you open it");
    s.Put("bRaceMenuExperimental", c.raceMenuRows);
    s.Note("hairstyles that do not get longer, separated by commas. Example: HairMaleNord01,HairFemaleNord05");
    s.Put("sHairLengthOff", c.hairLengthOff);
    s.Note("Shape of the added length for all characters. Each setting runs from 0 to 1.5. Default 1.");
    s.Put("fHairLengthWaves", h.waves);
    s.Put("fHairLengthLockSeparation", h.lockSeparation);
    s.Put("fHairLengthLayeredEnds", h.layeredEnds);
    s.Put("fHairLengthFlyaways", h.flyaways);
    s.Note("how far down hair reaches at full length, in units from the head (-29 middle of the back, -43 just above the buttocks)");
    s.Put("fHairLengthEnd", h.endZ);
    s.Note("how uneven the ends are with the Uneven ends slider at 0 (units)");
    s.Put("fHairLengthRagged", h.ragged);
    s.Note("width of an added strand (units)");
    s.Put("fHairLengthWidth", h.width);
    s.Note("how many strands can get longer: 1 = 640, 2 = 1280, 3 = 1920, 4 = 2560. More cost more CPU and GPU time.\n"
           "Hairstyles with less loose hair use fewer");
    s.Put("iHairLengthPlayerSlots", c.hairLengthSlots);
    s.Note("the extra strands up close also cover added length, down to its end. 0: no extra strands while hair is longer");
    s.Put("bHairLayersWithLength", c.hairLayersWithLength);
    s.Note("added length swings further and longer. Costs more CPU time.");
    s.Put("bHairLengthLively", c.hairLengthLively);
    s.Note("how added length moves: weight, how far it trails behind when you move (0 to 1) and when you turn (0 to 1), how soon\n"
           "it stops swinging, wind. Wind strength in the menu sets fHairLengthWind together with fWindResponse");
    s.Put("fHairLengthWeight", h.weight);
    s.Put("fHairLengthInertia", h.inertia);
    s.Put("fHairLengthTurnInertia", h.turnInertia);
    s.Put("fHairLengthDamping", h.damping);
    s.Put("fHairLengthWind", h.wind);
    s.Note("stiffness (0 to 1), and the largest bend from one piece of a strand to the next (degrees)");
    s.Put("fHairLengthStiffness", h.stiffness);
    s.Put("fHairLengthMaxBend", h.maxBend);
    s.Note("grip on the body (0 to 1), how much it stays together (0 to 1), gap between the layers that lie on the body (units)");
    s.Put("fHairLengthFriction", h.friction);
    s.Put("fHairLengthCohesion", h.cohesion);
    s.Put("fHairLengthLayerGap", h.layerGap);
    s.Note("how it is calculated: chains that carry the strands, points in a chain, passes. More is finer and costs more CPU time");
    s.Put("iHairLengthChains", h.guides);
    s.Put("iHairLengthChainPoints", h.points);
    s.Put("iHairLengthIterations", h.iterations);
    s.Note("camera distance where added strands start to get fewer, and where the fewest are left (units)");
    s.Put("fHairLengthLodNear", h.lodNear);
    s.Put("fHairLengthLodFar", h.lodFar);
    s.Note("added length that lies still is not calculated");
    s.Put("bHairLengthSleep", h.sleep);
    s.Note("test: added length is drawn bright red");
    s.Put("bHairLengthDebugTint", c.hairLengthDebugTint);
    s.Note("leave this at 2. Without it fHairLengthDamping is not read (files from before version 0.13.7)");
    s.Put("iHairLengthTuning", 2);

    s.Head("[Motion]");
    s.Note("How hair moves. \"How much hair moves\" in the menu sets most of the values in this and the next section.");
    s.Gap();
    s.Note("how far the tip of a strand can move away from the hairstyle (units)");
    s.Put("fFreedomTip", p.freedomTip);
    s.Note("where a strand starts to move: 1 = evenly from the root, higher = more and more only the tip");
    s.Put("fFreedomGamma", p.freedomGamma);
    s.Note("how far the hidden strands underneath move, as a share of the outer ones (0 to 1)");
    s.Put("fFillFreedomScale", p.fillFreedomScale);
    s.Note("how firmly strands go back to the hairstyle");
    s.Put("fStiffness", p.stiffness);
    s.Note("how soon they stop swinging (higher = sooner)");
    s.Put("fDamping", p.damping);
    s.Note("Use the experimental movement solver. 0 restores the checkpoint motion.");
    s.Put("bMotionPreview", p.motionPreview);
    s.Note("Extra swing when turning or changing speed. 0 keeps the previous bend limit. Range 0 to 1.25.");
    s.Put("fTurnSwing", p.turnSwing);
    s.Note("how far they trail behind when you start, stop or turn (0 to 1)");
    s.Put("fInertia", p.inertia);
    s.Note("strands slow down before they reach their limit (0 = they stop dead)");
    s.Put("fLimitSoftness", p.limitSoftness);
    s.Note("smooths sharp bends in a strand (0 to 1)");
    s.Put("fBend", p.bend);
    s.Note("how differently strands move (0 = all alike, 1 = each its own way)");
    s.Put("fVariation", p.variation);
    s.Note("how far a strand can move towards the head from its place in the hairstyle (units)");
    s.Put("fHeadMargin", p.headMargin);
    s.Note("hair is put back in place when the head jumps further than this in one frame, as after a load screen (units)");
    s.Put("fTeleportDistance", p.teleportDistance);
    s.Note("SMP does not move the bones of your hair; only this mod moves it");
    s.Put("bPlayerRigidBones", c.playerRigidBones);

    s.Head("[Freedom]");
    s.Note("0 = strands hang from their roots, 1 = they stay with the strips of the original hair");
    s.Put("fCardFollow", p.cardFollow);
    s.Note("how well waves and curls keep their shape while hair swings (0 to 1)");
    s.Put("fKeepWaves", p.keepWaves);
    s.Note("weight: how much hair hangs down when you bend over or lie down (0 = not at all)");
    s.Put("fWeight", p.weight);

    s.Head("[Hits]");
    s.Note("how far hits, shouts and spells throw your hair (0 = not at all)");
    s.Put("fImpulseScale", p.impulseScale);

    s.Head("[Look]");
    s.Note("small locks: about 8 strands move together (0 to 1)");
    s.Put("fClumping", p.clumping);
    s.Note("large locks: about 100 strands move together (0 to 1)");
    s.Put("fLockClumping", p.lockClumping);
    s.Note("how far large locks come apart now and then (0 to 1), and how fast that changes (times per second)");
    s.Put("fLockVariation", p.lockVariation);
    s.Put("fLockSpeed", p.lockSpeed);
    s.Note("loose strands at the edge of a lock: how many (0 to 0.5), and how much further they can move");
    s.Put("fFlyaway", p.flyaway);
    s.Put("fFlyawayFreedom", p.flyawayFreedom);
    s.Note("shine follows the strands as they move. 0: it stays where it is, which saves CPU time");
    s.Put("bLiveTangents", c.liveTangents);
    s.Note("Experimental. Simulate 256, 512 or 1024 strands on your hair. 0 simulates all strands.");
    s.Put("iPlayerGuideCount", c.guideCount);
    s.Note("Experimental. Hair physics limit in Hz. 30, 45, 60, 90 or 0 for Auto. Added length, headgear and shaped hair can use Auto.");
    s.Put("iPlayerPhysicsHz", c.physicsHz);
    s.Note("Experimental. Share of extra strands on your hair. 0 hides them. 1 keeps the usual density. RaceMenu shows 100% while enabled.");
    s.Put("fPlayerLayerDensity", c.layerDensity);
    s.Note("Experimental. Update shine every 1 to 4 poses when bLiveTangents is on.");
    s.Put("iTangentInterval", c.tangentInterval);
    s.Note("light on strands that are turned to the camera: -1 = chosen by the mod, 0 = as if the hair faced the camera, 1 = as on\n"
           "the original hair. The mod takes 1 without Community Shaders and 0 with it");
    s.Put("iShadingNormals", c.shadingNormals);
    s.Note("strands turn towards the camera, so that none is seen from its thin side (0 to 1)");
    s.Put("fFaceCamera", c.faceCamera);
    s.Note("a strand is drawn at least this many pixels wide, counted before DLSS or FSR (0 = off)");
    s.Put("fMinPixelWidth", c.minPixelWidth);
    s.Note("parts of the hair texture that are more transparent than this are not drawn. Lower fills gaps. 0 = as set in the mesh");
    s.Put("fStrandAlphaCutoff", c.strandAlphaCutoff);
    s.Note("extra strands while the camera is close, about three times as many. Not in first person or under headgear, and some\n"
           "hairstyles have none");
    s.Put("bHairLayers", c.hairLayers);
    s.Note("camera distance up to which they are drawn (units)");
    s.Put("fLayerDistance", c.layerDistance);
    s.Note("fewer of them are drawn where they would be thinner than this many pixels: your hair, hair of NPCs (0 = draw all)");
    s.Put("fLayerMinPixelsPlayer", c.layerMinPixelsPlayer);
    s.Put("fLayerMinPixels", c.layerMinPixels);
    s.Note("their width, as a share of the width they were made with");
    s.Put("fLayerWidth", c.layerWidth);
    s.Note("extra strands on NPCs too. Not finished: an NPC with your hairstyle can share the shine of your hair");
    s.Put("bHairLayersNPCs", c.hairLayersNPCs);
    if (Config::kSplitEndsReady) {
        s.Note("split ends: near the camera the lower part of a strand opens into thinner ones. Your own hair only");
        s.Put("bSplitEnds", c.splitEnds);
        s.Note("parts of a strand, 2 to 4. More parts cost more time");
        s.Put("iSplitParts", c.splitParts);
        s.Note("camera distance up to which strands are split (units). In RaceMenu they are at any distance");
        s.Put("fSplitDistance", c.splitDistance);
        s.Note("share of the strands that split, 0 to 1. Less is faster");
        s.Put("fSplitShare", c.splitShare);
        s.Note("fewer strands split while the hair's calculation does not finish in time");
        s.Put("bSplitAuto", c.splitAuto);
    }
    s.Note("far from the camera hair moves less: distance where that starts and where it ends (units), and how much less (0 to 1)");
    s.Put("fFadeStart", p.fadeStart);
    s.Put("fFadeEnd", p.fadeEnd);
    s.Put("fFadeAmount", p.fadeAmount);

    s.Head("[Guides]");
    s.Note("whole sections of hair bend too, each one along the strip of original hair it was made from");
    s.Put("bGuides", p.guides);
    s.Note("how far a section can turn (degrees)");
    s.Put("fGuideBend", p.guideBend);
    s.Note("how firmly a section goes back, and how soon it stops swinging");
    s.Put("fGuideStiffness", p.guideStiffness);
    s.Put("fGuideDamping", p.guideDamping);
    s.Note("how far a section trails behind the head (0 to 1)");
    s.Put("fGuideInertia", p.guideInertia);
    s.Note("how stiff a section is (1 = it swings as one piece). [BoneBend] sets this for single bones");
    s.Put("fGuideShape", p.guideShape);
    s.Note("weight of a section when you tilt your head, and wind on it (1 = as much as on the strands)");
    s.Put("fGuideWeight", p.guideWeight);
    s.Put("fGuideWind", p.guideWind);

    s.Head("[Wind]");
    s.Note("how hard wind blows hair about (0 = not at all). The menu shows 4.05 as 100%");
    s.Put("fWindResponse", p.windResponse);
    s.Note("how much single strands flutter in gusts (0 to 1)");
    s.Put("fWindTurbulence", p.windTurbulence);
    s.Note("how fast gusts come and go (times per second)");
    s.Put("fGustSpeed", p.gustSpeed);
    s.Note("how much each strand shakes on its own in wind (0 = neighbouring strands move together, 1 = each on its own)");
    s.Put("fWindOwnGusts", p.windOwn);
    s.Note("wind from running, riding and flying, as a share of your speed. The menu shows 0.7 as 100%");
    s.Put("fMoveWind", p.moveWind);
    s.Note("wind indoors, as a share of a strong wind outside (0 = none)");
    s.Put("fIndoorBreeze", c.indoorBreeze);
    s.Note("the strongest wind hair can feel, your own speed included (units per second)");
    s.Put("fMaxAirSpeed", p.maxAirSpeed);
    s.Note("messy hair: how far strands lean away from their place (0 to 1)");
    s.Put("fMessiness", p.messiness);
    s.Note("how fast the mess changes (times per second), and how much of that goes on in still air (0 to 1)");
    s.Put("fMessSpeed", p.messSpeed);
    s.Put("fMessStillAir", p.messStillAir);

    s.Head("[Water]");
    s.Note("under water: how strongly hair floats up (0 = not at all)");
    s.Put("fBuoyancy", p.buoyancy);
    s.Note("how much further strands can move under water than in air (1 = the same)");
    s.Put("fWaterFreedom", p.waterFreedom);
    s.Note("how strongly water holds hair back while you swim");
    s.Put("fWaterDrag", p.waterDrag);

    s.Head("[Wetness]");
    s.Note("hair gets wet in rain, snow and water, and dries again. Wet hair is heavier and moves less");
    s.Put("bWetness", c.wetnessOn);
    s.Note("seconds until steady rain has soaked it. Snow takes longer, water about 2 seconds");
    s.Put("fRainSoakTime", c.rainSoakTime);
    s.Note("seconds until soaked hair is dry");
    s.Put("fDryTime", c.dryTime);
    s.Note("the same in game hours; the shorter time counts. Hair also dries by the hours you wait, sleep or travel.\n"
           "0 = only by fDryTime. 1 hour takes 180 seconds at the normal timescale of 20");
    s.Put("fDryGameHours", c.dryGameHours);
    s.Note("how wet rain makes it at most (0 to 1). Water always soaks it");
    s.Put("fRainMaxWet", c.rainMaxWet);
    s.Note("a fire dries hair faster: how much (8 = up to 9 times as fast), and from how far away (units)");
    s.Put("fFireDryBoost", c.fireDryBoost);
    s.Put("fFireRadius", c.fireRadius);
    s.Note("wet hair looks darker and shinier");
    s.Put("bWetLook", c.wetLook);
    s.Note("how much darker, with Community Shaders: fWetDeepen works most on dark hair, fWetDarken on all hair alike");
    s.Put("fWetDeepen", c.wetDeepen);
    s.Put("fWetDarken", c.wetDarken);
    s.Note("how much darker, without Community Shaders");
    s.Put("fWetDarkenVanilla", c.wetDarkenVanilla);
    s.Note("how much more it shines, how much narrower the shine is, and how white it is (0 to 1)");
    s.Put("fWetShine", c.wetShine);
    s.Put("fWetGloss", c.wetGloss);
    s.Put("fWetCoat", c.wetCoat);
    s.Note("film of water on the hair: on or off, brightness, how narrow its shine is, how much it darkens the hair");
    s.Put("bCoat", c.coatPass);
    s.Put("fCoatIntensity", c.coatIntensity);
    s.Put("fCoatGloss", c.coatGloss);
    s.Put("fCoatSky", c.coatSky);
    s.Put("fShadeLight", c.shadeLight);
    s.Note("water drips from the tips: on or off, drops per second from soaked hair, size of the drops");
    s.Put("bDrips", c.drips);
    s.Put("fDripRate", c.dripRate);
    s.Put("fDripScale", c.dripScale);
    s.Note("how much heavier wet hair is, and how hard it is pulled down while you stand upright");
    s.Put("fWetHeavier", p.wetHeavier);
    s.Put("fWetSag", p.wetSag);
    s.Note("how much less wind and mess move wet hair (0 to 1)");
    s.Put("fWetCalmer", p.wetCalmer);
    s.Note("how straight wet hair hangs down (0 to 1), how flat it lies on the head (0 to 1), and how far above the scalp (units)");
    s.Put("fWetHang", p.wetHang);
    s.Put("fWetFlatten", p.wetFlatten);
    s.Put("fWetScalpGap", p.wetScalpGap);
    s.Note("wet hair sticks to skin and armour: how strongly (0 to 1), and from how close (units)");
    s.Put("fWetStick", p.wetStick);
    s.Put("fWetStickRange", p.wetStickRange);
    s.Note("wet strands stick together in small locks (0 to 1), these in larger ones (0 to 1), with pointed tips (0 to 1)");
    s.Put("fWetClump", p.wetClump);
    s.Put("fWetLockClump", p.wetLockClump);
    s.Put("fWetCollapse", p.wetCollapse);
    s.Note("wet strands get thinner (0 to 0.8) and move less far (0 to 1)");
    s.Put("fWetThin", p.wetThin);
    s.Put("fWetTighten", p.wetTighten);
    s.Note("shape of wet locks: turns at the tip, curl (units), how untidy they lie (units)");
    s.Put("fWetTwist", p.wetTwist);
    s.Put("fWetCurl", p.wetCurl);
    s.Put("fWetMess", p.wetMess);

    s.Head("[Helmet]");
    s.Note("hair stays visible under open helmets and is fitted to them: yours, and that of NPCs. Closed helmets hide it");
    s.Put("bHelmetHair", c.helmetHair);
    s.Put("bHelmetHairNPCs", c.helmetHairNPCs);
    s.Note("under hoods: 0 = hair is hidden, 1 = only the bangs show, 2 = all hair is fitted, as under an open helmet");
    s.Put("iHelmetHoodMode", c.helmetHoodMode);
    s.Note("strands that bend under a helmet: 0 = straight between their points, 1 = as curves, 2 = curves with more points (only yours)");
    s.Put("iHelmetHairSmoothness", c.p.helmetSmooth);
    s.Note("2: at most so many strands get more points, the most bent ones first (0 to 1365)");
    s.Put("iHelmetHairStrands", c.fineStrands);
    s.Note("gap between hair and the inside of the helmet (units)");
    s.Put("fHelmetMargin", c.helmetMargin);
    s.Note("below the rim hair goes back to its own shape over this distance (units), and over more of it where it was pushed in\n"
           "further");
    s.Put("fHelmetRimFeather", c.helmetRimFeather);
    s.Put("fHelmetRimSlope", c.helmetRimSlope);
    s.Note("moving hair stays inside the helmet. 0: hair is fitted once, when the helmet goes on");
    s.Put("bHelmetShell", c.helmetShell);
    s.Note("SMP does not move the bones of your hair under a helmet, or in an OStim scene, where it pulls hair apart");
    s.Put("bHelmetIgnoreFSMP", c.helmetIgnoreFsmp);
    s.Put("bSceneIgnoreFSMP", c.sceneIgnoreFsmp);

    s.Head("[Collisions]");
    s.Note("hair rests on the head, neck, shoulders, back, arms and hands. 0: it goes through them");
    s.Put("bCollisions", c.collisionsOn);
    s.Note("how big the body is for the hair (1 = as it is)");
    s.Put("fColliderScale", c.colliderScale);
    s.Note("room for heavy armour between body and hair (units). Light armour gets 60% of it, clothes 25%");
    s.Put("fArmourPadding", c.armourPadding);
    s.Note("extra gap around everything hair rests on (units)");
    s.Put("fColliderMargin", p.colliderMargin);
    s.Note("weapons and shields you carry push hair aside: bow, crossbow, quiver, shield, staff, two-handed weapon");
    s.Put("bGearColliders", c.gearColliders);
    s.Note("the most room one of them takes up (units)");
    s.Put("fGearColliderSize", c.gearColliderSize);
    s.Note("added length rests on the armour and clothes you wear, and on sheathed weapons, the quiver and the shield.\n"
           "0: only on the body");
    s.Put("bBodyShell", c.bodyShell);
    s.Note("gap between added length and those (units)");
    s.Put("fBodyShellMargin", c.bodyShellMargin);
    s.Note("added length keeps out of shoulder pads with spikes or raised edges. Costs a little CPU time");
    s.Put("bShoulderPads", c.shoulderPads);
    s.Note("added length rests on the cape as it moves. Needs Dynamic Cloaks and bBodyShell=1");
    s.Put("bCapeCollision", c.capeCollision);
    s.Note("beds, floors, walls and furniture push hair too. Costs CPU time, and hair can bend around small things near the head");
    s.Put("bWorldColliders", c.worldColliders);
    s.Note("hair rests on the real shape of your head, ears and face. 0: on a ball");
    s.Put("bHeadSDF", p.headSDF);
    s.Note("hair that goes through long ears is hidden there (needs bHeadSDF=1 and a vanilla head)");
    s.Put("bEarRule", p.earRule);
    s.Note("hair that lies over such an ear is hidden too, up to this far out (units), unless long hair covers the ear.\n"
           "0 = only single strands up to 1 unit out");
    s.Put("fEarOverHide", p.earOverHide);

    s.Head("[NPCs]");
    s.Note("NPCs near the camera get strand hair if there is a strand version of their hairstyle. The others keep their normal hair");
    s.Put("bNPCs", c.npcs);
    s.Note("Only current followers can use strand hair. This also applies to Serana, saved NPCs and NPC Hair files.");
    s.Put("bNPCFollowersOnly", c.npcFollowersOnly);
    s.Note("Serana wears her Dawnguard braids with her current face, even with NPC strands off. Set to 0 to keep her usual hair.");
    s.Put("bSeranaHair", c.seranaHair);
    s.Note("how many at once (0 = only you)");
    s.Put("iMaxNPCs", int(std::lround(c.npcMax)));
    s.Note("up to which distance from the camera (units). People you talk to and scene partners: up to twice as far");
    s.Put("fNPCDistance", c.npcDistance);
    s.Note("on how many of them every strand moves by itself, up to 450 units away. On the others one strand in three does, and its\n"
           "neighbours follow it");
    s.Put("iNPCFullRate", int(std::lround(c.npcFullRate)));
    s.Note("people you talk to and OStim partners come first");
    s.Put("bNPCScenesFirst", c.npcScenes);
    s.Note("so do NPCs on screen within this distance (units, 0 = off)");
    s.Put("fNPCCloseFirst", c.npcCloseFirst);
    s.Note("in a scene of yours, NPCs within this distance count as partners (units)");
    s.Put("fNPCSceneRange", c.npcSceneRange);
    s.Note("seconds an NPC takes to change between normal hair and strands (0 = at once)");
    s.Put("fNPCFadeSeconds", c.npcFade);
    s.Note("their hair gets darker when it is wet");
    s.Put("bNPCWetLook", c.npcWetLook);
    s.Note("their hair rests on their body, and on yours in a scene");
    s.Put("bNPCCollisions", c.npcCollisions);
    s.Note("You can give an NPC any hairstyle that has strands, whatever mod changes their face. Write one line per NPC into an\n"
           ".ini file in Data\\SKSE\\Plugins\\HairStrands\\NPC Hair:\n"
           "  <plugin of the NPC>|<form ID> = <plugin of the hair>|<form ID>   (or the editor ID of the hair)\n"
           "  Dawnguard.esm|002B6C = Dawnguard.esm|00D95D\n"
           "These assignments can exceed iMaxNPCs and work with bNPCs=0. Followers only and individual exclusions still apply.\n"
           "The game reads the files at startup. HairStrands.log lists the assignments.");

    s.Head("[Renderer]");
    s.Note("0 = Classic, 1 = GPU (experimental, SE/AE only). Hair uses Classic if GPU rendering is unavailable.");
    s.Put("bGPUHair", c.gpuHair);
    s.Note("Extra strands per simulated strand on the GPU. Choose 2, 4, 8 or 12.");
    s.Put("iGPUFollowers", c.gpuFollowers);
    s.Note("Smooth the curves, thin the tips and shade dense hair.");
    s.Put("bGPUSmooth", c.gpuSmooth);
    s.Put("bGPUTaper", c.gpuTaper);
    s.Put("bGPUDensity", c.gpuDensity);
    s.Note("Use the strand texture and fine highlights on tinted hair. Off keeps the original texture.");
    s.Put("bGPUStrandMaterial", c.gpuStrandMaterial);
    s.Put("fGPUCoarseness", c.gpuCoarseness);
    s.Note("Light and dark streaks from the original texture in GPU hair. 0 to 1.5, default 1.5. Requires Strand texture.");
    s.Put("fGPUGrain", c.gpuGrain);
    s.Note("Switch off the extra reflections without changing the four sliders.");
    s.Put("bGPUReflections", c.gpuReflections);
    s.Note("GPU reflections, 0 to 2 each. 1 is normal. Sheen is the soft reflection across a lock.");
    s.Put("fGPUSheen", c.gpuSheen);
    s.Note("Narrow band of light across curved strands.");
    s.Put("fGPUHighlight", c.gpuHighlight);
    s.Note("Soft reflection along the length of the hair.");
    s.Put("fGPULuster", c.gpuLuster);
    s.Note("Light on the edges of hair lit from behind or the side.");
    s.Put("fGPURimLight", c.gpuRimLight);
    s.Note("Use the GPU for nearby NPCs too.");
    s.Put("bGPUNPCs", c.gpuNpcs);
    s.Note("Draw fewer extra strands as the camera moves away.");
    s.Put("bGPUAdaptive", c.gpuAdaptive);
    s.Gap();
    s.Note("hair casts shadows on the face and body, and shadows fall on the hair");
    s.Put("bCastShadows", c.castShadows);
    s.Put("bReceiveShadows", c.receiveShadows);
    s.Note("tells DLSS, FSR and frame generation how the strands move, so that moving hair does not smear. In third person, for you\n"
           "and up to 4 NPCs");
    s.Put("bHairMotionVectors", c.hairMotionVectors);
    s.Note("test: strands are drawn as thin coloured lines");
    s.Put("bTestLines", c.testLines);
    s.Note("test: a wrong movement on purpose, so that hair smears with DLSS or frame generation");
    s.Put("bHairMVDebug", c.hairMVDebug);

    s.Head("[BoneMobility]");
    s.Note("How much the hair on single hair bones can move: <bone> = 0 (not at all) to 1 (fully). Example: JG Hair18 F1 L=0.3\n"
           "Hair that is only on the head bone never moves.");
    for (const auto& [bone, v] : c.boneMobility) s.text += std::format("{}={:.4g}\n", bone, v);
    s.Head("[BoneBend]");
    s.Note("How much the hair on single hair bones can bend: <bone> = 0 (one stiff piece, as dreadlocks and braids) to 1 (freely)");
    for (const auto& [bone, v] : c.boneBend) s.text += std::format("{}={:.4g}\n", bone, v);
    return s;
}

std::string WithCRLF(const std::string& text) {
    std::string out;
    out.reserve(text.size() + text.size() / 20);
    for (const char ch : text) {
        if (ch == '\n') out += '\r';
        out += ch;
    }
    return out;
}

bool IsBoneList(const std::string& section) { return section == "[BoneMobility]" || section == "[BoneBend]"; }
std::string KeyIn(const std::string& line) {
    const std::string t = trim(line);
    if (t.empty() || t[0] == ';' || t[0] == '#' || t[0] == '[') return {};
    const auto eq = t.find('=');
    return eq == std::string::npos ? std::string() : trim(t.substr(0, eq));
}
std::string ValueIn(const std::string& line) {
    std::string v = line.substr(line.find('=') + 1);
    return trim(v.substr(0, v.find(';')));
}

std::string Merge(const std::string& text, std::vector<Entry> changes) {
    struct Row {
        std::string body, end;
    };
    std::vector<Row> rows;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t nl = text.find('\n', at);
        const std::size_t stop = nl == std::string::npos ? text.size() : nl;
        const std::size_t cut = nl != std::string::npos && stop > at && text[stop - 1] == '\r' ? stop - 1 : stop;
        rows.push_back({text.substr(at, cut - at), nl == std::string::npos ? "" : text.substr(cut, nl + 1 - cut)});
        at = nl == std::string::npos ? text.size() : nl + 1;
    }
    std::string newLine = "\r\n";
    for (const auto& r : rows)
        if (!r.end.empty()) { newLine = r.end; break; }

    std::unordered_map<std::string, std::size_t> keyRow, sectionRow;
    std::string section;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const std::string t = trim(rows[i].body);
        if (t.empty()) continue;
        if (t[0] == '[') section = t;
        if (!section.empty()) sectionRow[section] = i;
        if (IsBoneList(section)) continue;
        if (const std::string key = KeyIn(t); !key.empty()) keyRow[key] = i;
    }

    const auto changed = [&](const char* key) {
        return std::any_of(changes.begin(), changes.end(), [&](const Entry& e) { return e.key == key; });
    };
    if (changed("fHairLengthDamping") && !changed("iHairLengthTuning")) {
        const auto it = keyRow.find("iHairLengthTuning");
        int tuning = 0;
        if (it != keyRow.end()) {
            try { tuning = std::stoi(ValueIn(rows[it->second].body)); } catch (...) {}
        }
        if (tuning < 2) changes.push_back({"[Length]", "iHairLengthTuning", "2"});
    }

    std::unordered_map<std::size_t, std::string> below;
    std::vector<std::pair<std::string, std::string>> newSections;
    for (const auto& e : changes) {
        if (const auto it = keyRow.find(e.key); it != keyRow.end()) {
            std::string& line = rows[it->second].body;
            std::size_t from = line.find('=') + 1;
            while (from < line.size() && (line[from] == ' ' || line[from] == '\t')) ++from;
            std::string rest;
            if (std::size_t c = line.find(';', from); c != std::string::npos) {
                while (c > from && (line[c - 1] == ' ' || line[c - 1] == '\t')) --c;
                rest = line.substr(c);
            }
            line = line.substr(0, from) + e.value + rest;
            continue;
        }
        const std::string add = e.key + "=" + e.value + newLine;
        if (const auto it = sectionRow.find(e.section); it != sectionRow.end()) {
            below[it->second] += add;
            continue;
        }
        auto it = std::find_if(newSections.begin(), newSections.end(), [&](const auto& n) { return n.first == e.section; });
        if (it == newSections.end()) it = newSections.emplace(newSections.end(), e.section, std::string());
        it->second += add;
    }

    std::string out;
    out.reserve(text.size() + 256);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto it = below.find(i);
        out += rows[i].body;
        out += rows[i].end.empty() && (it != below.end() || !newSections.empty()) ? newLine : rows[i].end;
        if (it != below.end()) out += it->second;
    }
    for (const auto& [name, lines] : newSections) out += (out.empty() ? "" : newLine) + name + newLine + lines;
    return out;
}

class File {
public:
    File(const std::filesystem::path& path, DWORD how) :
        h_(::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, how, FILE_ATTRIBUTE_NORMAL, nullptr)) {}
    ~File() {
        if (Ok()) ::CloseHandle(h_);
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    [[nodiscard]] bool Ok() const { return h_ != INVALID_HANDLE_VALUE; }
    [[nodiscard]] bool Read(std::string& out) const {
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(h_, &size) || size.QuadPart > (1 << 22)) return false;
        out.resize(std::size_t(size.QuadPart));
        DWORD got = 0;
        return out.empty() || (::ReadFile(h_, out.data(), DWORD(out.size()), &got, nullptr) && got == out.size());
    }
    [[nodiscard]] bool Write(const std::string& text, std::size_t before) const {
        if (text.size() > before && !(Seek(text.size()) && ::SetEndOfFile(h_))) {
            if (Seek(before)) ::SetEndOfFile(h_);
            return false;
        }
        DWORD put = 0;
        return Seek(0) && ::WriteFile(h_, text.data(), DWORD(text.size()), &put, nullptr) && put == text.size() && ::SetEndOfFile(h_);
    }

private:
    [[nodiscard]] bool Seek(std::size_t at) const {
        LARGE_INTEGER to{};
        to.QuadPart = LONGLONG(at);
        return ::SetFilePointerEx(h_, to, nullptr, FILE_BEGIN) != 0;
    }
    HANDLE h_;
};

}

bool SaveConfig(const Config& now, const Config& last) {
    const Sheet sheet = Write(now), was = Write(last);
    std::vector<Entry> changes;
    std::string names;
    for (std::size_t i = 0; i < sheet.entries.size(); ++i) {
        const Entry& e = sheet.entries[i];
        if (e.value == was.entries[i].value) continue;
        changes.push_back(e);
        if (changes.size() <= 12) names += std::format("{}{}={}", names.empty() ? "" : ", ", e.key, e.value);
    }
    if (changes.empty()) return true;
    if (changes.size() > 12) names += std::format(" and {} more", changes.size() - 12);

    const auto failed = [&](const char* what) {
        spdlog::warn("settings: HairStrands.ini could not be {} (Windows error {}); not saved: {}", what, ::GetLastError(), names);
        return false;
    };
    const std::filesystem::path path(kIniPath);
    {
        const File file(path, OPEN_EXISTING);
        if (file.Ok()) {
            std::string before;
            if (!file.Read(before)) return failed("read");
            const std::string after = before.empty() ? WithCRLF(sheet.text) : Merge(before, std::move(changes));
            if (after != before && !file.Write(after, before.size())) return failed("written");
            spdlog::info("settings: saved {}", names);
            return true;
        }
        if (const DWORD err = ::GetLastError(); err != ERROR_FILE_NOT_FOUND && err != ERROR_PATH_NOT_FOUND) return failed("opened");
    }
    const File file(path, CREATE_NEW);
    if (!file.Ok() || !file.Write(WithCRLF(sheet.text), 0)) return failed("created");
    spdlog::info("settings: HairStrands.ini was missing and is written again, with {}", names);
    return true;
}

void ApplyPreset(Preset pr, hs::Params& p) {
    const hs::Params d{};
    switch (pr) {
    case Preset::Subtle:
        p.freedomTip = 0.6f; p.inertia = 0.04f; p.stiffness = 220.0f; p.damping = 11.0f; p.variation = 0.25f;
        p.windResponse = 0.6f; p.windTurbulence = 0.3f; p.messiness = 0.1f; p.moveWind = 0.15f; p.clumping = 0.6f;
        p.lockClumping = 0.3f; p.lockVariation = 0.3f;
        p.guideBend = 15.0f; p.guideInertia = 0.35f; p.guideStiffness = 60.0f;
        break;
    case Preset::Natural:
        p.freedomTip = d.freedomTip; p.inertia = d.inertia; p.stiffness = d.stiffness; p.damping = d.damping; p.variation = d.variation;
        p.windResponse = d.windResponse; p.windTurbulence = d.windTurbulence; p.messiness = d.messiness; p.moveWind = d.moveWind; p.clumping = d.clumping;
        p.lockClumping = d.lockClumping; p.lockVariation = d.lockVariation;
        p.guideBend = d.guideBend; p.guideInertia = d.guideInertia; p.guideStiffness = d.guideStiffness;
        break;
    case Preset::Lively:
        p.freedomTip = 2.0f; p.inertia = 0.10f; p.stiffness = 120.0f; p.damping = 6.0f; p.variation = 0.5f;
        p.windResponse = 2.0f; p.windTurbulence = 0.7f; p.messiness = 0.4f; p.moveWind = 0.45f; p.clumping = 0.4f;
        p.lockClumping = 0.5f; p.lockVariation = 0.7f;
        p.guideBend = 40.0f; p.guideInertia = 0.6f; p.guideStiffness = 30.0f;
        break;
    case Preset::Free:
        break;
    }
    p.freedomGamma = d.freedomGamma;
    p.fillFreedomScale = d.fillFreedomScale;
    p.limitSoftness = d.limitSoftness;
    p.bend = d.bend;
    p.gustSpeed = d.gustSpeed;
    p.messSpeed = d.messSpeed;
    p.cardFollow = d.cardFollow;
    p.keepWaves = d.keepWaves;
    p.weight = d.weight;
    p.lockSpeed = d.lockSpeed;
    if (pr == Preset::Free) {
        p.cardFollow = 0.12f; p.keepWaves = 0.6f; p.weight = 1.2f;
        p.freedomTip = 14.0f; p.freedomGamma = 0.8f; p.limitSoftness = 0.5f;
        p.stiffness = 120.0f; p.damping = 7.0f; p.inertia = 0.08f; p.variation = 0.5f;
        p.windResponse = 2.0f; p.windTurbulence = 0.7f; p.messiness = 0.3f; p.moveWind = 0.5f; p.clumping = 0.7f;
        p.lockClumping = 0.6f; p.lockVariation = 0.6f;
        p.guideBend = 50.0f; p.guideInertia = 0.7f; p.guideStiffness = 25.0f;
    }
}

}
