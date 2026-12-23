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
    static Config c;
    return c;
}

hs::Params DefaultMotion() {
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
    p.windResponse = 4.05f;
    p.windTurbulence = 1.0f;
    p.gustSpeed = 0.88f;
    p.messiness = 0.71f;
    p.messSpeed = 0.75f;
    p.moveWind = 0.7f;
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
    std::ifstream f(kIniPath);
    if (!f) {
        spdlog::warn("Cannot read HairStrands.ini");
        cfg.p = DefaultMotion();
        cfg.rainSoakTime = 90.0f;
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
    B("bDebugLog", cfg.debugLog);
    B("bRaceMenuHair", cfg.raceMenuHair);
    B("bTestLines", cfg.testLines);
    B("bHairMotionVectors", cfg.hairMotionVectors);
    B("bHairMVDebug", cfg.hairMVDebug);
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
    F("fWindResponse", p.windResponse, 0.0f, 10.0f);
    F("fWindTurbulence", p.windTurbulence, 0.0f, 1.0f);
    F("fGustSpeed", p.gustSpeed, 0.05f, 5.0f);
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
    F("fFaceCamera", cfg.faceCamera, 0.0f, 1.0f);
    F("fMinPixelWidth", cfg.minPixelWidth, 0.0f, 4.0f);
    I("iShadingNormals", cfg.shadingNormals, -1, 1);
    B("bHairLayers", cfg.hairLayers);
    F("fLayerDistance", cfg.layerDistance, 20.0f, 2000.0f);
    B("bHairLayersNPCs", cfg.hairLayersNPCs);
    F("fLayerWidth", cfg.layerWidth, 0.05f, 2.0f);
    F("fLayerMinPixels", cfg.layerMinPixels, 0.0f, 8.0f);
    F("fLayerMinPixelsPlayer", cfg.layerMinPixelsPlayer, 0.0f, 8.0f);
    B("bHairLength", cfg.hairLength);
    F("fHairLength", cfg.hairLengthDefault, 0.0f, 1.0f);
    F("fHairLengthVariation", cfg.hairLengthVariationDefault, 0.0f, 1.0f);
    F("fHairLengthTaper", cfg.hairLengthTaperDefault, 0.0f, 1.0f);
    F("fHairCurl", cfg.hairCurlDefault, 0.0f, 1.0f);
    F("fHairGrease", cfg.hairGreaseDefault, 0.0f, 1.0f);
    {
        auto& hg = cfg.hang;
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
    F("fHelmetMargin", cfg.helmetMargin, 0.0f, 3.0f);
    F("fHelmetRimFeather", cfg.helmetRimFeather, 0.5f, 6.0f);
    F("fHelmetRimSlope", cfg.helmetRimSlope, 0.0f, 5.0f);
    B("bHelmetShell", cfg.helmetShell);
    return true;
}

bool SaveConfig(const Config& c, std::string& pathOut) {
    std::error_code ec;
    pathOut = std::filesystem::absolute(kIniPath, ec).string();
    std::ofstream f(kIniPath, std::ios::trunc);
    if (!f) return false;
    const auto& p = c.p;
    auto num = [](float v) { return std::format("{:.4g}", v); };
    f << "; HairStrands - per-strand motion on top of FSMP for strand hair (Custom - Hair Strands).\n"
         "; Each strand follows its card but may drift a limited distance from it: none at the root, up to fFreedomTip at the tip.\n"
         "; Changes take effect at the next game start, or live from the in-game panel\n"
         "; (SKSE Menu Framework, Mod Control Panel > Hair Strands), which can also save them here.\n\n"
         "[General]\n"
      << "bEnabled=" << (c.enabled ? 1 : 0) << "\n"
      << "; 1 = the strand solver runs on its own thread while the game goes on (result shown one frame later)\n"
      << "bAsync=" << (c.async ? 1 : 0) << "\n"
      << "; 1 = verbose log, every line written at once (testing)\n"
      << "bDebugLog=" << (c.debugLog ? 1 : 0) << "\n"
      << "; 1 = the hair keeps moving while RaceMenu is open (the game itself is paused there)\n"
      << "bRaceMenuHair=" << (c.raceMenuHair ? 1 : 0) << "\n"
      << "; how often a performance/motion line is written to HairStrands.log (0 = never)\n"
      << "iLogEverySeconds=" << c.logEverySeconds << "\n"
      << "; hair report: this key saves what is drawn of your hair, your head and the camera to\n"
      << "; My Games\\Skyrim Special Edition\\SKSE\\HairStrands_reports\\ (in game and in RaceMenu; also a button in the panel).\n"
      << "; Press it, take your screenshot, circle the problem. DirectInput scan code: 199 = Home, 207 = End, 210 = Insert, 0 = off\n"
      << "iHairReportKey=" << c.hairReportKey << "\n\n"
      << "[Renderer]\n"
      << "; test of the own hair renderer: 1 = HairStrands draws its strands as thin coloured lines over the hair\n"
      << "; (cyan at the root, magenta at the tip). They should sit exactly on the hair, hidden behind anything in front.\n"
      << "bTestLines=" << (c.testLines ? 1 : 0) << "\n"
      << "; shadows of the strand ribbons: cast onto the face/body, and received from the hair itself\n"
      << "bCastShadows=" << (c.castShadows ? 1 : 0) << "\n"
      << "bReceiveShadows=" << (c.receiveShadows ? 1 : 0) << "\n"
      << "; 1 = the strand motion goes into the motion vectors that DLSS / FSR / frame generation use (else they only\n"
      << "; see the head move and the strands look laggy). Main scene, third person, player + up to 4 NPC hairs.\n"
      << "bHairMotionVectors=" << (c.hairMotionVectors ? 1 : 0) << "\n"
      << "; test only: 1 = a large constant vector instead of the real one, so the hair visibly smears with DLSS / frame\n"
      << "; generation (proves the vectors arrive). Set back to 0.\n"
      << "bHairMVDebug=" << (c.hairMVDebug ? 1 : 0) << "\n\n"
      << "[Motion]\n"
      << "; how far a strand tip may leave its card position (Skyrim units; the hair is ~25 units across)\n"
      << "fFreedomTip=" << num(p.freedomTip) << "\n"
      << "; how fast that allowed distance grows from root to tip (1 = linear, higher = only the ends move)\n"
      << "fFreedomGamma=" << num(p.freedomGamma) << "\n"
      << "; share of the freedom for the hidden under-layer strands\n"
      << "fFillFreedomScale=" << num(p.fillFreedomScale) << "\n"
      << "; spring pulling strands back to their card (higher = tighter, quicker)\n"
      << "fStiffness=" << num(p.stiffness) << "\n"
      << "; how fast the swinging dies down (higher = calmer)\n"
      << "fDamping=" << num(p.damping) << "\n"
      << "; how much strands lag behind the card when it speeds up, stops or turns (0 = glued to the card)\n"
      << "fInertia=" << num(p.inertia) << "\n"
      << "; strands ease into their limit instead of hitting it (0 = hard limit)\n"
      << "fLimitSoftness=" << num(p.limitSoftness) << "\n"
      << "; smoothing along each strand (0..1)\n"
      << "fBend=" << num(p.bend) << "\n"
      << "; how differently strands of one card behave (0 = all alike, 1 = very different)\n"
      << "fVariation=" << num(p.variation) << "\n"
      << "; how far a strand may move towards the head past its card position\n"
      << "fHeadMargin=" << num(p.headMargin) << "\n"
      << "; the head moving further than this in one frame (teleport, load) resets the strands\n"
      << "fTeleportDistance=" << num(p.teleportDistance) << "\n\n"
      << "[Freedom]\n"
      << "; 1 = strands are sprung to their card; lower = the card is only a rest shape and strands hang and swing from their roots\n"
      << "fCardFollow=" << num(p.cardFollow) << "\n"
      << "; free strands keep their curls and bends relative to their own segments (0 = they straighten)\n"
      << "fKeepWaves=" << num(p.keepWaves) << "\n"
      << "; gravity on strands: they fall towards the ground when the head tilts and swing back like a pendulum (0 = off)\n"
      << "fWeight=" << num(p.weight) << "\n\n"
      << "[Wind]\n"
      << "; how strongly the weather's wind pushes strands apart (0 = no wind on strands; FSMP still moves the cards)\n"
      << "fWindResponse=" << num(p.windResponse) << "\n"
      << "; per-strand gusts and sideways buffeting (0 = every strand pushed alike)\n"
      << "fWindTurbulence=" << num(p.windTurbulence) << "\n"
      << "; how quickly gusts come and go (Hz)\n"
      << "fGustSpeed=" << num(p.gustSpeed) << "\n"
      << "; strands rest at a random lean instead of exactly on their card, as a share of their freedom\n"
      << "fMessiness=" << num(p.messiness) << "\n"
      << "; how quickly that lean drifts (Hz); part of it is fixed per strand\n"
      << "fMessSpeed=" << num(p.messSpeed) << "\n"
      << "; share of that drift kept in still air (0 = the messy shape holds when no air moves; full drift from a walk or a breeze)\n"
      << "fMessStillAir=" << num(p.messStillAir) << "\n"
      << "; wind indoors, as a share of a strong outdoor wind (0 = still air indoors)\n"
      << "fIndoorBreeze=" << num(c.indoorBreeze) << "\n"
      << "; share of your own speed felt as oncoming air (running, riding, flying)\n"
      << "fMoveWind=" << num(p.moveWind) << "\n"
      << "; cap on the air speed reaching the strands (units/s), so dragon flight stays sane\n"
      << "fMaxAirSpeed=" << num(p.maxAirSpeed) << "\n\n"
      << "[Collisions]\n"
      << "; strands are pushed out of the head, neck, shoulders, back, arms and hands\n"
      << "bCollisions=" << (c.collisionsOn ? 1 : 0) << "\n"
      << "; your hair's bones follow the head rigidly (FSMP does not move them; the strands still move)\n"
      << "bPlayerRigidBones=" << (c.playerRigidBones ? 1 : 0) << "\n"
      << "; the hair texture's alpha under this is not drawn on strands (0 = the mesh's own, 0.30 for VHR); lower = fewer gaps (grain)\n"
      << "fStrandAlphaCutoff=" << num(c.strandAlphaCutoff) << "\n"
      << "; body collider size\n"
      << "fColliderScale=" << num(c.colliderScale) << "\n"
      << "; units added around the torso in heavy armour (light armour 60%, clothing 25%)\n"
      << "fArmourPadding=" << num(c.armourPadding) << "\n"
      << "; extra clearance around every collider (units)\n"
      << "fColliderMargin=" << num(p.colliderMargin) << "\n"
      << "; equipped bow, quiver, shield, staff, two-hander and crossbow push the hair too\n"
      << "bGearColliders=" << (c.gearColliders ? 1 : 0) << "\n"
      << "; largest radius of a gear collider (units)\n"
      << "fGearColliderSize=" << num(c.gearColliderSize) << "\n"
      << "; the added hair of the hair length feature lies on what the character wears (armour, cloak: read from the worn\n"
      << "; meshes in the background after every outfit change) and on sheathed weapons, the quiver and the shield.\n"
      << "; 0 = body capsules and gear spheres only; nothing is read or kept then\n"
      << "bBodyShell=" << (c.bodyShell ? 1 : 0) << "\n"
      << "; distance the added hair keeps from that surface (units)\n"
      << "fBodyShellMargin=" << num(c.bodyShellMargin) << "\n"
      << "; the added hair also keeps off shoulder pads and pauldrons as they are shaped (spikes, raised rims). Costs a\n"
      << "; little CPU time with long hair; 0 = the outfit's rounded outline only\n"
      << "bShoulderPads=" << (c.shoulderPads ? 1 : 0) << "\n"
      << "; with Dynamic Cloaks installed the added hair lies on the cape as it moves (needs bBodyShell=1)\n"
      << "bCapeCollision=" << (c.capeCollision ? 1 : 0) << "\n"
      << "; nearby world surfaces (beds, floors, walls, furniture) push the hair too\n"
      << "; (off by default: it casts rays every frame and any prop it hits becomes a flat wall)\n"
      << "bWorldColliders=" << (c.worldColliders ? 1 : 0) << "\n"
      << "; the head collider is the shape of your own face mesh (ears, jaw, snout, RaceMenu sculpting; baked in the\n"
      << "; background when the hair attaches or the head changes) instead of one sphere; resting hair is never pushed\n"
      << "bHeadSDF=" << (p.headSDF ? 1 : 0) << "\n"
      << "; hair the ears stick through (RaceMenu elf ears, sculpted ears) is not lifted over the ear: the parts inside\n"
      << "; or on the ear are not drawn (needs bHeadSDF; vanilla head meshes only)\n"
      << "bEarRule=" << (p.earRule ? 1 : 0) << "\n"
      << "; hair lying over an elf ear up to this many units out is not drawn either, unless long hair covers that ear\n"
      << "; (0 = only stray strands up to 1 unit, as in 0.12.10)\n"
      << "fEarOverHide=" << num(p.earOverHide) << "\n\n"
      << "[Water]\n"
      << "; under water strands float (0 = they sink with the card)\n"
      << "fBuoyancy=" << num(p.buoyancy) << "\n"
      << "; under water the strands may float this many times further from their card than in air (1 = same)\n"
      << "fWaterFreedom=" << num(p.waterFreedom) << "\n"
      << "; how strongly still water holds the strands back (hair trails when you swim)\n"
      << "fWaterDrag=" << num(p.waterDrag) << "\n\n"
      << "[Wetness]\n"
      << "; rain, snow and swimming make the hair heavier and calmer; it dries over time\n"
      << "bWetness=" << (c.wetnessOn ? 1 : 0) << "\n"
      << "; seconds to soak in steady rain. Snow takes longer.\n"
      << "fRainSoakTime=" << num(c.rainSoakTime) << "\n"
      << "; seconds to dry from soaked\n"
      << "fDryTime=" << num(c.dryTime) << "\n"
      << "; or game hours to dry from soaked, whichever is faster (1 = 180 s at timescale 20); waiting, sleeping and travel\n"
      << "; dry the hair by the game hours that pass (in rain it stays at the rain's level). 0 = game time does not dry it\n"
      << "fDryGameHours=" << num(c.dryGameHours) << "\n"
      << "; rain soaks the hair progressively up to this (water soaks it fully)\n"
      << "fRainMaxWet=" << num(c.rainMaxWet) << "\n"
      << "; near a fire the hair dries this many times faster (right next to it; less further away), within this many units\n"
      << "fFireDryBoost=" << num(c.fireDryBoost) << "\n"
      << "fFireRadius=" << num(c.fireRadius) << "\n"
      << "; how much heavier soaked hair is (weight x (1 + this))\n"
      << "fWetHeavier=" << num(p.wetHeavier) << "\n"
      << "; how much soaked hair calms down: mess, wind and strand variation x (1 - this)\n"
      << "fWetCalmer=" << num(p.wetCalmer) << "\n"
      << "; wet strands stick together (clumping moves this share of the way to full) and lose their fuzz\n"
      << "fWetClump=" << num(p.wetClump) << "\n"
      << "fWetTighten=" << num(p.wetTighten) << "\n"
      << "; wet look: darker colour, glossier, stronger and whiter highlights. Darker with Community Shaders: power fWetDeepen,\n"
      << "; then x (1 - fWetDarken); without them: x (1 - fWetDarkenVanilla), hue kept\n"
      << "bWetLook=" << (c.wetLook ? 1 : 0) << "\n"
      << "fWetDarken=" << num(c.wetDarken) << "\n"
      << "fWetDeepen=" << num(c.wetDeepen) << "\n"
      << "fWetDarkenVanilla=" << num(c.wetDarkenVanilla) << "\n"
      << "fWetGloss=" << num(c.wetGloss) << "\n"
      << "fWetShine=" << num(c.wetShine) << "\n"
      << "; highlight colour moves this share of the way to white when soaked (an uncoloured water film)\n"
      << "fWetCoat=" << num(c.wetCoat) << "\n"
      << "; wet strands get thinner (ribbon width x (1 - this x wet))\n"
      << "fWetThin=" << num(p.wetThin) << "\n"
      << "; drips from the strand tips while wet: drips per second when soaked, size\n"
      << "bDrips=" << (c.drips ? 1 : 0) << "\n"
      << "fDripRate=" << num(c.dripRate) << "\n"
      << "fDripScale=" << num(c.dripScale) << "\n"
      << "; clearcoat: multiplies the soaked hair's own lit pixels: highlight band strength, sharpness, and darkening (fCoatSky)\n"
      << "bCoat=" << (c.coatPass ? 1 : 0) << "\n"
      << "fCoatIntensity=" << num(c.coatIntensity) << "\n"
      << "fCoatGloss=" << num(c.coatGloss) << "\n"
      << "fCoatSky=" << num(c.coatSky) << "\n"
      << "; wet hair is heavy (downward pull, share of g) and collapses into its clumps (most at the tips)\n"
      << "fWetSag=" << num(p.wetSag) << "\n"
      << "fWetCollapse=" << num(p.wetCollapse) << "\n"
      << "; wet strands stick to the skin, armour and other surfaces near them (strength), within this many units\n"
      << "fWetStick=" << num(p.wetStick) << "\n"
      << "fWetStickRange=" << num(p.wetStickRange) << "\n"
      << "; wet clumps twist into loose curls (units) and lie messily (units)\n"
      << "fWetCurl=" << num(p.wetCurl) << "\n"
      << "fWetMess=" << num(p.wetMess) << "\n"
      << "; soaked hair hangs straight down (share of the turn) and lies flat on the head (share of its height lost),\n"
      << "; staying this many units above the scalp\n"
      << "fWetHang=" << num(p.wetHang) << "\n"
      << "fWetFlatten=" << num(p.wetFlatten) << "\n"
      << "fWetScalpGap=" << num(p.wetScalpGap) << "\n"
      << "; wet clumps twist as they taper to a point (turns at the tip) and join into bigger clumps (share)\n"
      << "fWetTwist=" << num(p.wetTwist) << "\n"
      << "fWetLockClump=" << num(p.wetLockClump) << "\n\n"
      << "[Hits]\n"
      << "; how hard hits, shouts and spells on you throw the hair (0 = off)\n"
      << "fImpulseScale=" << num(p.impulseScale) << "\n\n"
      << "[Look]\n"
      << "; strands move in wisps of ~8 neighbours instead of one by one (less fuzzy, more like real hair locks)\n"
      << "fClumping=" << num(p.clumping) << "\n"
      << "; flyaways: share of strands at the outer edge of each clump that come loose when dry, and their extra freedom\n"
      << "fFlyaway=" << num(p.flyaway) << "\n"
      << "fFlyawayFreedom=" << num(p.flyawayFreedom) << "\n"
      << "; big locks of ~100 strands swing as one piece (0 = off)\n"
      << "fLockClumping=" << num(p.lockClumping) << "\n"
      << "; how much a lock's hold drifts over time: 0 = always together, 1 = locks come fully apart now and then\n"
      << "fLockVariation=" << num(p.lockVariation) << "\n"
      << "; how fast that drift goes (Hz)\n"
      << "fLockSpeed=" << num(p.lockSpeed) << "\n"
      << "; beyond this camera distance (units) the strands' drift shrinks back towards the cards...\n"
      << "fFadeStart=" << num(p.fadeStart) << "\n"
      << "; ...until this distance\n"
      << "fFadeEnd=" << num(p.fadeEnd) << "\n"
      << "; share of the drift removed when far away (0 = no fade)\n"
      << "fFadeAmount=" << num(p.fadeAmount) << "\n"
      << "; highlights follow the strands: the hair direction and normal stored in the mesh move with the simulated strands\n"
      << "; (Community Shaders' hair highlights use them; 0 = the mesh's own rest directions)\n"
      << "bLiveTangents=" << (c.liveTangents ? 1 : 0) << "\n"
      << "; strands face the camera: each flat strand ribbon turns about its own direction towards the camera, so no\n"
      << "; strand is seen edge-on (0 = the ribbons as built, 1 = fully facing; less grain at a distance)\n"
      << "fFaceCamera=" << num(c.faceCamera) << "\n"
      << "; minimum strand width in pixels at the render resolution (before DLSS/FSR upscaling): strands that would draw\n"
      << "; thinner are widened, so every strand still gets pixels at a distance (0 = off)\n"
      << "fMinPixelWidth=" << num(c.minPixelWidth) << "\n"
      << "; shading of the strands that face the camera: -1 = auto (lit like the cards and the hairline without Community\n"
      << "; Shaders, as before with it), 0 = lit as if facing the camera, 1 = lit like the cards always\n"
      << "iShadingNormals=" << c.shadingNormals << "\n"
      << "; extra strand layers close up: hairs that ship <hair>.layers.nif + .layers.bin get about 3x as many strands when the\n"
      << "; head is near the camera (they follow the simulated strands; none in first person or under headgear)\n"
      << "bHairLayers=" << (c.hairLayers ? 1 : 0) << "\n"
      << "; camera distance (units) within which the extra layers are drawn; they thin out from 0.75 x this distance\n"
      << "fLayerDistance=" << num(c.layerDistance) << "\n"
      << "; extra layers on NPC strand hair too (experimental: an NPC wearing your hair shares its buffers with yours)\n"
      << "bHairLayersNPCs=" << (c.hairLayersNPCs ? 1 : 0) << "\n"
      << "; width of the extra layer strands, x their built width (0.11 units at the root, half the main strands'). Wet\n"
      << "; hair thins them further. fMinPixelWidth does not widen them\n"
      << "fLayerWidth=" << num(c.layerWidth) << "\n"
      << "; the extra layers are drawn only where their strands are at least this many pixels wide at the root (render\n"
      << "; resolution, before DLSS/FSR); thinner ones show as grain. 0 = fLayerDistance alone. Player / NPCs\n"
      << "fLayerMinPixelsPlayer=" << num(c.layerMinPixelsPlayer) << "\n"
      << "fLayerMinPixels=" << num(c.layerMinPixels) << "\n\n"
      << "[Length]\n"
      << "; hair length: strands that fall can be made longer, down to above the buttocks. Set per character with the\n"
      << "; \"Hair Length\" slider in RaceMenu's Hair tab or in the in-game panel (saved with the save game). Short hair,\n"
      << "; updos, fringes and top pieces keep their length. 0 = this feature is off and nothing is loaded\n"
      << "bHairLength=" << (c.hairLength ? 1 : 0) << "\n"
      << "; length (0..1) of characters without a saved value (0 = the hair as made)\n"
      << "fHairLength=" << num(c.hairLengthDefault) << "\n"
      << "; the same for the length variation (0 = every strand as long as the others, 1 = some strands keep only 15 %\n"
      << "; of the added length; locks and single strands differ) and the taper (0 = the added strands thin out over their\n"
      << "; last 12 %, 1 = over most of the added length, with finer tips). RaceMenu rows \"Hair Length Variation\" and\n"
      << "; \"Hair Length Taper\"\n"
      << "fHairLengthVariation=" << num(c.hairLengthVariationDefault) << "\n"
      << "fHairLengthTaper=" << num(c.hairLengthTaperDefault) << "\n"
      << "; curl and grease (experimental; RaceMenu rows \"Hair Curl\" and \"Hair Grease\") of your character without a\n"
      << "; saved value. Curl: dry hair curls (1 = 1.2 units at the tips), wetness adds its own curl. Grease: the wet look\n"
      << "; without water (darker, glossier, clumped, flatter; 1 = 60 % of soaked), no drips, no extra weight\n"
      << "fHairCurl=" << num(c.hairCurlDefault) << "\n"
      << "fHairGrease=" << num(c.hairGreaseDefault) << "\n"
      << "; height the hair reaches at length 1 (units below the head bone; -43 = above the buttocks, -29 = mid back)\n"
      << "fHairLengthEnd=" << num(c.hang.endZ) << "\n"
      << "; uneven tips (units) and the width of the added strands (units)\n"
      << "fHairLengthRagged=" << num(c.hang.ragged) << "\n"
      << "fHairLengthWidth=" << num(c.hang.width) << "\n"
      << "; simulated chains that carry the added hair (more = finer motion, more solver time), points per chain, passes\n"
      << "iHairLengthChains=" << c.hang.guides << "\n"
      << "iHairLengthChainPoints=" << c.hang.points << "\n"
      << "iHairLengthIterations=" << c.hang.iterations << "\n"
      << "; written by the plugin: without this line (a file from before 0.13.7) fHairLengthDamping is not read and\n"
      << "; starts from the current default\n"
      << "iHairLengthTuning=2\n"
      << "; weight (gravity share), lag behind the body's travel (0..1) and behind its turning (0..1), damping (1/s), wind response\n"
      << "fHairLengthWeight=" << num(c.hang.weight) << "\n"
      << "fHairLengthInertia=" << num(c.hang.inertia) << "\n"
      << "fHairLengthTurnInertia=" << num(c.hang.turnInertia) << "\n"
      << "fHairLengthDamping=" << num(c.hang.damping) << "\n"
      << "fHairLengthWind=" << num(c.hang.wind) << "\n"
      << "; bending resistance (0..1), largest bend between two segments (degrees)\n"
      << "fHairLengthStiffness=" << num(c.hang.stiffness) << "\n"
      << "fHairLengthMaxBend=" << num(c.hang.maxBend) << "\n"
      << "; friction on the body (0..1), how much neighbouring chains hold together (0..1), gap between layers on the body\n"
      << "fHairLengthFriction=" << num(c.hang.friction) << "\n"
      << "fHairLengthCohesion=" << num(c.hang.cohesion) << "\n"
      << "fHairLengthLayerGap=" << num(c.hang.layerGap) << "\n"
      << "; camera distance (units) from which fewer added strands are drawn, and where the fewest are\n"
      << "fHairLengthLodNear=" << num(c.hang.lodNear) << "\n"
      << "fHairLengthLodFar=" << num(c.hang.lodFar) << "\n"
      << "; 1 = chains at rest are not computed\n"
      << "bHairLengthSleep=" << (c.hang.sleep ? 1 : 0) << "\n"
      << "; hairstyles that never get added length (names as in the log, separated by commas; the panel's\n"
      << "; \"Extend this style\" box edits this list)\n"
      << "sHairLengthOff=" << c.hairLengthOff << "\n"
      << "; strands of your character's hair that are made longer: 640 per slot, 1..4 slots (up to 2560). A hairstyle\n"
      << "; uses only as many slots as it has falling strands. More slots cost more worker and upload time\n"
      << "iHairLengthPlayerSlots=" << c.hairLengthSlots << "\n"
      << "; debug: 1 = the added hair is drawn bright red, to see where it starts on the hair\n"
      << "bHairLengthDebugTint=" << (c.hairLengthDebugTint ? 1 : 0) << "\n"
      << "; the extra strand layers end where the added hair starts (nothing continues them): 0 = they are not drawn\n"
      << "; while your hair is made longer, 1 = drawn anyway\n"
      << "bHairLayersWithLength=" << (c.hairLayersWithLength ? 1 : 0) << "\n"
      << "; the experimental rows (length, variation, taper, curl, grease) in RaceMenu's Hair tab: 1 = shown, 0 = not (from the next\n"
      << "; time RaceMenu opens)\n"
      << "bRaceMenuExperimental=" << (c.raceMenuRows ? 1 : 0) << "\n\n"
      << "[Guides]\n"
      << "; one guide per hair card bends the whole card along where FSMP's bones put it; the strands follow it\n"
      << "bGuides=" << (p.guides ? 1 : 0) << "\n"
      << "; largest turn of a guide segment away from the card's bone-driven direction (degrees, x the card's mobility)\n"
      << "fGuideBend=" << num(p.guideBend) << "\n"
      << "; spring back to the card's shape (1/s^2) and damping (1/s)\n"
      << "fGuideStiffness=" << num(p.guideStiffness) << "\n"
      << "fGuideDamping=" << num(p.guideDamping) << "\n"
      << "; how much the card lags when the head starts, stops and turns (0..1)\n"
      << "fGuideInertia=" << num(p.guideInertia) << "\n"
      << "; every card swings as a stiffer piece (1 = rigid); per bone with [BoneBend]\n"
      << "fGuideShape=" << num(p.guideShape) << "\n"
      << "; gravity on the cards when the head tilts, and wind on the cards (share of the strands' wind)\n"
      << "fGuideWeight=" << num(p.guideWeight) << "\n"
      << "fGuideWind=" << num(p.guideWind) << "\n\n"
      << "[NPCs]\n"
      << "; NPC hair is baked into their FaceGen files as cards. The NPCs that matter most get the strand hair instead\n"
      << "; (when their hair is converted); everyone else keeps the cards and costs nothing.\n"
      << "bNPCs=" << (c.npcs ? 1 : 0) << "\n"
      << "; most NPCs with strand hair at once (0 = only you)\n"
      << "iMaxNPCs=" << int(std::lround(c.npcMax)) << "\n"
      << "; camera distance (units, ~70 per metre) within which NPCs get strands; scene and dialogue partners up to twice that\n"
      << "fNPCDistance=" << num(c.npcDistance) << "\n"
      << "; this many of them (partners first, then the closest) solve every strand within 450 units of the camera; the rest solve one\n"
      << "; strand in three and the others follow it. All move every frame; off screen they wait\n"
      << "iNPCFullRate=" << int(std::lround(c.npcFullRate)) << "\n"
      << "; OStim scene partners and the one you talk to get strands first\n"
      << "bNPCScenesFirst=" << (c.npcScenes ? 1 : 0) << "\n"
      << "; an NPC on screen within this camera distance (units) gets strands before you talk to it (0 = off)\n"
      << "fNPCCloseFirst=" << num(c.npcCloseFirst) << "\n"
      << "; seconds a swap between an NPC's hair cards and its strands takes: the strands grow in while the cards thin out (0 = at once)\n"
      << "fNPCFadeSeconds=" << num(c.npcFade) << "\n"
      << "; during your own scene, NPCs this close to you (units) count as partners\n"
      << "fNPCSceneRange=" << num(c.npcSceneRange) << "\n"
      << "; NPC hair darkens when wet; NPC hair collides with its body (and yours, for partners)\n"
      << "bNPCWetLook=" << (c.npcWetLook ? 1 : 0) << "\n"
      << "bNPCCollisions=" << (c.npcCollisions ? 1 : 0) << "\n"
      << "; An NPC can wear a converted hair whatever its plugin record and FaceGen file say (a face replacer with its own\n"
      << "; hair): one line per NPC in any .ini file in Data\\SKSE\\Plugins\\HairStrands\\NPC Hair\n"
      << ";   <plugin that defines the NPC>|<form ID> = <plugin of the hair head part>|<form ID>  (or the hair's editor ID)\n"
      << ";   Dawnguard.esm|002B6C = Dawnguard.esm|00D95D\n"
      << "; Such an NPC has its strand hair whenever it is loaded (no distance limit, not counted in iMaxNPCs, also with\n"
      << "; bNPCs=0); the replacer's own hair pieces are hidden meanwhile. Read when the game starts; see HairStrands.log.\n"
      << "\n"
      << "[Helmet]\n"
      << "; keep hair visible and fitted inside open helmets and hoods (excluding full closed helmets)\n"
      << "bHelmetHair=" << (c.helmetHair ? 1 : 0) << "\n"
      << "bHelmetHairNPCs=" << (c.helmetHairNPCs ? 1 : 0) << "\n"
      << "; 1 = while you wear a helmet your hair's bones follow the head (FSMP does not move them; the strands still move)\n"
      << "bHelmetIgnoreFSMP=" << (c.helmetIgnoreFsmp ? 1 : 0) << "\n"
      << "; 1 = the same while you are in a scene (OStim): FSMP pulls the hair apart there and it stops moving\n"
      << "bSceneIgnoreFSMP=" << (c.sceneIgnoreFsmp ? 1 : 0) << "\n"
      << "; 0 = hide hair under hoods, 1 = Hood Mode (keep bangs, trim back), 2 = fit hoods like open helmets\n"
      << "iHelmetHoodMode=" << c.helmetHoodMode << "\n"
      << "; clearance inside the helmet shell (units), rim feather distance, and feather height per unit of tuck\n"
      << "fHelmetMargin=" << num(c.helmetMargin) << "\n"
      << "fHelmetRimFeather=" << num(c.helmetRimFeather) << "\n"
      << "fHelmetRimSlope=" << num(c.helmetRimSlope) << "\n"
      << "; moving hair collides with the helmet's shell every step (0 = only the fit when the helmet goes on)\n"
      << "bHelmetShell=" << (c.helmetShell ? 1 : 0) << "\n\n"
      << "[BoneMobility]\n"
      << "; per hair bone: how much the cards weighted to it may move (0 = pinned in place, 1 = full).\n"
      << "; Cards weighted only to the head bone never move. Example: JG Hair18 F1 L=0.3\n";
    for (const auto& [k, v] : c.boneMobility) f << k << "=" << num(v) << "\n";
    f << "\n[BoneBend]\n"
      << "; per hair bone: 0 = its cards swing as one stiff piece (dreads, braids), 1 = they bend freely\n";
    for (const auto& [k, v] : c.boneBend) f << k << "=" << num(v) << "\n";
    f.close();
    return bool(f);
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
