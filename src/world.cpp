// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "world.h"
#include "helmet.h"
#include "wet_rules.h"

#include <limits>
#include <mutex>

namespace hsp::world {
namespace {
struct SphereDef { const char* bone; hs::V3 local; float rFemale, rMale; bool femaleOnly, torso, ownHead; };
struct CapsuleDef { const char* boneA; hs::V3 localA; const char* boneB; hs::V3 localB; float rFemale, rMale; bool torso, hand; };

constexpr SphereDef kSpheres[] = {
    {"NPC Head [Head]",       {-0.0135f,  1.8428f,  4.9582f}, 6.0f, 6.3f, false, false, true},
    {"NPC Neck [Neck]",       { 0.0054f, -0.5000f,  2.3609f}, 3.6f, 4.0f, false, true,  false},
    {"NPC Spine2 [Spn2]",     { 0.0000f,  1.3376f, 10.5243f}, 7.6f, 8.4f, false, true,  false},
    {"NPC Spine1 [Spn1]",     { 0.0000f,  2.5500f,  6.3200f}, 7.4f, 7.9f, false, true,  false},
    {"NPC L Clavicle [LClv]", {-0.5439f, -1.9139f,  9.7167f}, 3.8f, 4.3f, false, true,  false},
    {"NPC R Clavicle [RClv]", { 0.5439f, -1.9139f,  9.7167f}, 3.8f, 4.3f, false, true,  false},
    {"NPC L UpperArm [LUar]", {-0.9164f,  0.3440f,  1.0548f}, 3.6f, 4.2f, false, true,  false},
    {"NPC R UpperArm [RUar]", { 0.9164f,  0.3439f,  1.0548f}, 3.6f, 4.2f, false, true,  false},
    {"NPC L Breast",          { 0.4000f,  3.4552f, -1.3076f}, 4.8f, 0.0f, true,  true,  false},
    {"NPC R Breast",          {-0.4000f,  3.4552f, -1.3076f}, 4.8f, 0.0f, true,  true,  false},
    {"NPC L Butt",            { 0.0000f,  0.0000f,  0.0000f}, 6.0f, 5.5f, false, true,  false},
    {"NPC R Butt",            { 0.0000f,  0.0000f,  0.0000f}, 6.0f, 5.5f, false, true,  false},
};
constexpr CapsuleDef kCapsules[] = {
    {"NPC Spine1 [Spn1]",     {0.0f, 2.55f, 6.32f},           "NPC Spine2 [Spn2]",     {0.0f, 1.3376f, 10.5243f},   7.4f, 8.1f, true,  false},
    {"NPC Spine [Spn0]",      {0.0f, 2.0f, 2.0f},             "NPC Spine1 [Spn1]",     {0.0f, 2.55f, 6.32f},        7.5f, 8.0f, true,  false},
    {"NPC Pelvis [Pelv]",     {0.0f, -1.0f, 0.0f},            "NPC Spine [Spn0]",      {0.0f, 2.0f, 2.0f},          8.2f, 8.4f, true,  false},
    {"NPC Neck [Neck]",       {0.0054f, -0.5f, 2.3609f},      "NPC L Clavicle [LClv]", {-0.5439f, -1.9139f, 9.7167f}, 3.6f, 4.1f, true, false},
    {"NPC Neck [Neck]",       {0.0054f, -0.5f, 2.3609f},      "NPC R Clavicle [RClv]", {0.5439f, -1.9139f, 9.7167f},  3.6f, 4.1f, true, false},
    {"NPC L Clavicle [LClv]", {-0.5439f, -1.9139f, 9.7167f},  "NPC L UpperArm [LUar]", {0, 0, 0},                   3.8f, 4.3f, true,  false},
    {"NPC R Clavicle [RClv]", {0.5439f, -1.9139f, 9.7167f},   "NPC R UpperArm [RUar]", {0, 0, 0},                   3.8f, 4.3f, true,  false},
    {"NPC L UpperArm [LUar]", {0, 0, 0},                      "NPC L Forearm [LLar]",  {0, 0, 0},                   3.3f, 3.9f, true,  false},
    {"NPC R UpperArm [RUar]", {0, 0, 0},                      "NPC R Forearm [RLar]",  {0, 0, 0},                   3.3f, 3.9f, true,  false},
    {"NPC L Forearm [LLar]",  {0, 0, 0},                      "NPC L Hand [LHnd]",     {0, 0, 0},                   2.6f, 3.1f, false, true},
    {"NPC R Forearm [RLar]",  {0, 0, 0},                      "NPC R Hand [RHnd]",     {0, 0, 0},                   2.6f, 3.1f, false, true},
    {"NPC L Thigh [LThg]",    {0, 0, 0},                      "NPC L Calf [LClf]",     {0, 0, 0},                   6.5f, 6.8f, false, false},
    {"NPC R Thigh [RThg]",    {0, 0, 0},                      "NPC R Calf [RClf]",     {0, 0, 0},                   6.5f, 6.8f, false, false},
    {"NPC L Calf [LClf]",     {0, 0, 0},                      "NPC L Foot [Lft ]",     {0, 0, 0},                   4.1f, 4.5f, false, false},
    {"NPC R Calf [RClf]",     {0, 0, 0},                      "NPC R Foot [Rft ]",     {0, 0, 0},                   4.1f, 4.5f, false, false},
};
constexpr RE::BIPED_OBJECT kGearSlots[] = {RE::BIPED_OBJECT::kShield, RE::BIPED_OBJECT::kTwoHandMelee, RE::BIPED_OBJECT::kBow,
                                           RE::BIPED_OBJECT::kStaff, RE::BIPED_OBJECT::kCrossbow, RE::BIPED_OBJECT::kQuiver};

BodyCache& g_playerBody = *new BodyCache();
float g_armourTimer = 0;
float g_armourFactor = 0;
float g_wet = 0;
hs::wet::Clock g_clock;

std::mutex g_hitMutex;
hs::V3 g_pendingKick{};

float SafeBoneScale(RE::NiAVObject* b) {
    return b && std::isfinite(b->world.scale) ? std::clamp(b->world.scale, 0.5f, 2.0f) : 1.0f;
}

hs::V3 WorldPoint(RE::NiAVObject* bone, const hs::V3& local) {
    const auto& w = bone->world;
    const RE::NiPoint3 p = w.rotate * RE::NiPoint3(local.x * w.scale, local.y * w.scale, local.z * w.scale);
    return {w.translate.x + p.x, w.translate.y + p.y, w.translate.z + p.z};
}

class HitSink : public RE::BSTEventSink<RE::TESHitEvent> {
public:
    RE::BSEventNotifyControl ProcessEvent(const RE::TESHitEvent* e, RE::BSTEventSource<RE::TESHitEvent>*) override {
        auto* player = RE::PlayerCharacter::GetSingleton();
        if (!e || !player || e->target.get() != player) return RE::BSEventNotifyControl::kContinue;
        hs::V3 dir{0, 0, 0};
        if (auto* src = e->cause.get(); src && src != player) {
            const auto a = src->GetPosition(), b = player->GetPosition();
            dir = {b.x - a.x, b.y - a.y, 0.0f};
        }
        float l = hs::len(dir);
        if (l < 1e-3f) {
            const float yaw = player->GetAngleZ();
            dir = {-std::sin(yaw), -std::cos(yaw), 0.0f};
            l = 1.0f;
        }
        float speed = 120.0f;
        if (e->flags.any(RE::TESHitEvent::Flag::kPowerAttack)) speed *= 1.8f;
        if (e->flags.any(RE::TESHitEvent::Flag::kBashAttack)) speed *= 1.4f;
        if (e->flags.any(RE::TESHitEvent::Flag::kHitBlocked)) speed *= 0.5f;
        std::lock_guard lock(g_hitMutex);
        g_pendingKick += dir * (speed / l) + hs::V3{0, 0, speed * 0.15f};
        const float kl = hs::len(g_pendingKick);
        if (kl > 600.0f) g_pendingKick *= 600.0f / kl;
        return RE::BSEventNotifyControl::kContinue;
    }
};
HitSink g_hitSink;

float RainIntensity(RE::PlayerCharacter* player, float& snowShare) {
    snowShare = 0.0f;
    auto* cell = player ? player->GetParentCell() : nullptr;
    if (!cell || cell->IsInteriorCell()) return 0.0f;
    auto* sky = RE::Sky::GetSingleton();
    if (!sky || sky->mode.get() == RE::Sky::Mode::kInterior) return 0.0f;

    if (!sky->IsRaining() && !sky->IsSnowing()) return 0.0f;
    using F = RE::TESWeather::WeatherDataFlag;
    auto weatherPrecip = [](RE::TESWeather* w, float wWeight, bool isCurrent, bool& isSnow) -> float {
        isSnow = false;
        if (!w || wWeight <= 0.01f) return 0.0f;
        isSnow = w->data.flags.any(F::kSnow);
        const bool hasPrecip = w->data.flags.any(F::kRainy) || isSnow;
        if (!hasPrecip) return 0.0f;
        float density = 0.0f;
        if (auto* pd = w->precipitationData) {
            const auto& rd = pd->GetRuntimeData();
            constexpr auto kDens = static_cast<std::uint32_t>(RE::BGSShaderParticleGeometryData::DataID::kParticleDensity);
            if (rd.data.size() > kDens)
                density = pd->GetSettingValue(RE::BGSShaderParticleGeometryData::DataID::kParticleDensity).f;
        }
        float fade = 1.0f;
        if (isCurrent && wWeight < 0.999f) {
            const float begin = float(w->data.precipitationBeginFadeIn) / 255.0f;
            if (wWeight <= begin) fade = begin > 0.01f ? std::clamp(wWeight / begin, 0.0f, 1.0f) : 0.0f;
        } else if (!isCurrent && wWeight < 0.999f) {
            const float end = float(w->data.precipitationEndFadeOut) / 255.0f;
            const float away = 1.0f - wWeight;
            if (end > 0.01f && away >= end) fade = std::clamp((1.0f - away) / std::max(1.0f - end, 0.05f), 0.0f, 1.0f);
            else fade = std::clamp(wWeight, 0.0f, 1.0f);
        }
        const float base = (std::isfinite(density) && density > 0.01f) ? std::clamp(density / 0.85f, 0.2f, 1.5f) : 0.85f;
        return base * fade;
    };
    const float pct = std::clamp(sky->currentWeatherPct, 0.0f, 1.0f);
    bool snowCur = false, snowLast = false;
    const float iCur = weatherPrecip(sky->currentWeather, pct, true, snowCur);
    const float iLast = weatherPrecip(sky->lastWeather, 1.0f - pct, false, snowLast);
    float est = std::clamp(iCur + iLast, 0.0f, 1.5f);
    const float snowNum = (snowCur ? iCur : 0.0f) + (snowLast ? iLast : 0.0f);
    snowShare = est > 1e-4f ? std::clamp(snowNum / est, 0.0f, 1.0f) : 0.0f;
    if (auto* pr = sky->precip) {
        const float dCur = std::isfinite(pr->currentParticleDensity) ? pr->currentParticleDensity : 0.0f;
        const float dLast = std::isfinite(pr->lastParticleDensity) ? pr->lastParticleDensity : 0.0f;
        const float live = std::max(dCur, dLast);
        if (live > 0.01f) {
            const float liveInt = std::clamp(live / 0.85f, 0.15f, 1.5f);
            est = est > 0.01f ? (0.5f * est + 0.5f * liveInt) : liveInt;
        } else if (pct > 0.9f && est > 0.0f) {
            est *= 0.35f;
        }
    }
    return std::clamp(est, 0.0f, 1.5f);
}

float g_heat = 0, g_heatAge = 99.0f;
float g_exposure = 1.0f, g_exposureAge = 99.0f;

bool RoofLayer(RE::COL_LAYER l, float& weight) {
    using L = RE::COL_LAYER;
    switch (l) {
    case L::kStatic: case L::kAnimStatic: case L::kTerrain: case L::kGround: case L::kProps: case L::kDebrisLarge:
        weight = 1.0f; return true;
    case L::kTrees:
        weight = 0.5f; return true;
    default:
        return false;
    }
}
float SkyExposure(RE::PlayerCharacter* player) {
    auto* cell = player ? player->GetParentCell() : nullptr;
    auto* world = cell ? cell->GetbhkWorld() : nullptr;
    auto* root = player ? player->Get3D(false) : nullptr;
    if (!world || !root) return 1.0f;
    RE::NiPoint3 head = player->GetPosition() + RE::NiPoint3{0, 0, 120.0f};
    if (auto* h = root->GetObjectByName("NPC Head [Head]")) head = h->world.translate;
    head.z += 5.0f;
    const float s = RE::bhkWorld::GetWorldScale();

    RE::NiPoint3 rainUp{0.0f, 0.0f, 1.0f};
    const RE::NiPoint3 pdir = RE::Precipitation::GetDirection();
    const float plen = std::sqrt(pdir.x * pdir.x + pdir.y * pdir.y + pdir.z * pdir.z);
    if (std::isfinite(plen) && plen > 1e-3f) {
        rainUp = {-pdir.x / plen, -pdir.y / plen, -pdir.z / plen};
        if (rainUp.z < 0.5f) {
            rainUp.z = 0.5f;
            const float rl = std::sqrt(rainUp.x * rainUp.x + rainUp.y * rainUp.y + rainUp.z * rainUp.z);
            if (rl > 1e-4f) rainUp = {rainUp.x / rl, rainUp.y / rl, rainUp.z / rl};
            else rainUp = {0.0f, 0.0f, 1.0f};
        }
    }
    const RE::NiPoint3 ref = std::fabs(rainUp.z) < 0.95f ? RE::NiPoint3{0.0f, 0.0f, 1.0f} : RE::NiPoint3{1.0f, 0.0f, 0.0f};
    RE::NiPoint3 right{rainUp.y * ref.z - rainUp.z * ref.y, rainUp.z * ref.x - rainUp.x * ref.z, rainUp.x * ref.y - rainUp.y * ref.x};
    const float rlen = std::sqrt(right.x * right.x + right.y * right.y + right.z * right.z);
    right = rlen > 1e-5f ? RE::NiPoint3{right.x / rlen, right.y / rlen, right.z / rlen} : RE::NiPoint3{1.0f, 0.0f, 0.0f};
    const RE::NiPoint3 fwd{rainUp.y * right.z - rainUp.z * right.y, rainUp.z * right.x - rainUp.x * right.z, rainUp.x * right.y - rainUp.y * right.x};
    constexpr float kSinTilt = 0.2419219f;
    constexpr float kCosTilt = 0.9702957f;
    const RE::NiPoint3 dirs[5] = {
        rainUp,
        rainUp * kCosTilt + right * kSinTilt,
        rainUp * kCosTilt - right * kSinTilt,
        rainUp * kCosTilt + fwd * kSinTilt,
        rainUp * kCosTilt - fwd * kSinTilt,
    };

    float blocked = 0;
    for (const auto& d : dirs) {
        const RE::NiPoint3 to = head + d * 4000.0f;
        float start = 0.0f;
        for (int k = 0; k < 6 && start < 1.0f; ++k) {
            const RE::NiPoint3 a = head + (to - head) * start;
            RE::bhkPickData pick{};
            pick.rayInput.from = RE::hkVector4(a.x * s, a.y * s, a.z * s, 0.0f);
            pick.rayInput.to = RE::hkVector4(to.x * s, to.y * s, to.z * s, 0.0f);
            pick.rayInput.filterInfo.filter = static_cast<std::uint32_t>(RE::COL_LAYER::kLOS);
            world->PickObject(pick);
            if (!pick.rayOutput.HasHit() || !pick.rayOutput.rootCollidable) break;
            float w = 0;
            if (RoofLayer(pick.rayOutput.rootCollidable->GetCollisionLayer(), w)) { blocked += w; break; }
            start = start + (1.0f - start) * pick.rayOutput.hitFraction + 15.0f / 4000.0f;
        }
    }
    return std::clamp(1.0f - blocked / 5.0f, 0.0f, 1.0f);
}
bool LooksLikeFire(RE::TESBoundObject* base) {
    if (!base) return false;
    std::string s;
    if (auto* m = base->As<RE::TESModel>(); m && m->GetModel()) s = m->GetModel();
    if (const char* n = base->GetName(); n && *n) { s += '|'; s += n; }
    for (auto& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    for (const char* no : {"firewood", "firefl", "firesalt", "fire salt", "fireproof", "fireball", "fireplacenofire", "unlit", "extinguish"})
        if (s.find(no) != std::string::npos) return false;
    for (const char* yes : {"fire", "brazier", "hearth", "campfire", "bonfire", "forge", "smelter"})
        if (s.find(yes) != std::string::npos) return true;
    return false;
}
float ScanHeat(RE::PlayerCharacter* player, float radius) {
    auto* tes = RE::TES::GetSingleton();
    if (!tes || !player) return 0.0f;
    const auto pp = player->GetPosition();
    float best = 0;
    tes->ForEachReferenceInRange(player, radius, [&](RE::TESObjectREFR* ref) {
        if (!ref || ref == player || ref->IsDisabled() || ref->IsDeleted()) return RE::BSContainer::ForEachResult::kContinue;
        if (!LooksLikeFire(ref->GetBaseObject())) return RE::BSContainer::ForEachResult::kContinue;
        const auto rp = ref->GetPosition();
        const float d = std::sqrt((rp.x - pp.x) * (rp.x - pp.x) + (rp.y - pp.y) * (rp.y - pp.y) + (rp.z - pp.z) * (rp.z - pp.z));
        best = std::max(best, std::clamp(1.0f - d / radius, 0.0f, 1.0f));
        return RE::BSContainer::ForEachResult::kContinue;
    });
    return best;
}

}

void RegisterEvents() {
    if (auto* src = RE::ScriptEventSourceHolder::GetSingleton()) {
        src->AddEventSink<RE::TESHitEvent>(&g_hitSink);
        spdlog::info("hits: TESHitEvent sink registered");
    } else {
        spdlog::warn("hits: no ScriptEventSourceHolder; hits will not push the hair");
    }
}

float ArmourFactor(RE::Actor* actor) {
    if (!actor) return 0.0f;
    if (auto* body = hsp::helmet::WornArmor(actor, RE::BGSBipedObjectForm::BipedObjectSlot::kBody))
        return body->IsHeavyArmor() ? 1.0f : (body->IsLightArmor() ? 0.6f : 0.25f);
    return 0.0f;
}

void AppendExternalFace(RE::Actor* actor, BodyCache& cache, const Config& cfg, std::vector<hs::Capsule>& out) {
    auto* root = actor ? actor->Get3D(false) : nullptr;
    if (!root) return;
    if (root != cache.root) { cache.bones.clear(); cache.root = root; }
    RE::NiAVObject* h = nullptr;
    if (auto it = cache.bones.find("NPC Head [Head]"); it != cache.bones.end()) h = it->second.get();
    else {
        h = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
        cache.bones.emplace("NPC Head [Head]", RE::NiPointer<RE::NiAVObject>(h));
    }
    if (!h) return;
    const bool female = actor->GetActorBase() && actor->GetActorBase()->GetSex() == RE::SEX::kFemale;
    const float sc = cfg.colliderScale * SafeBoneScale(h);
    const float rFace = (female ? 4.7f : 5.0f) * sc;
    const float rFront = (female ? 2.8f : 3.1f) * sc;
    if (rFace > 0.0f) out.push_back({WorldPoint(h, {0.0f, 4.4f, 4.6f}), WorldPoint(h, {0.0f, 5.2f, -0.5f}), rFace, hs::kColExternal, 96, actor->GetFormID()});
    if (rFront > 0.0f) out.push_back({WorldPoint(h, {0.0f, 7.6f, 1.4f}), WorldPoint(h, {0.0f, 6.8f, -2.2f}), rFront, hs::kColExternal, 97, actor->GetFormID()});
}

void AppendPlayerExternalFace(RE::Actor* player, const Config& cfg, std::vector<hs::Capsule>& out) {
    AppendExternalFace(player, g_playerBody, cfg, out);
}

void GatherBody(RE::Actor* actor, BodyCache& cache, float pad, const Config& cfg, std::vector<hs::Capsule>& out, bool external,
                const std::vector<HairZone>* zones) {
    auto* root = actor ? actor->Get3D(false) : nullptr;
    if (!root) return;
    if (root != cache.root) { cache.bones.clear(); cache.root = root; }
    auto bone = [&](const char* name) -> RE::NiAVObject* {
        auto it = cache.bones.find(name);
        if (it != cache.bones.end()) return it->second.get();
        RE::NiAVObject* o = root->GetObjectByName(RE::BSFixedString(name));
        cache.bones.emplace(name, RE::NiPointer<RE::NiAVObject>(o));
        return o;
    };
    const bool female = actor->GetActorBase() && actor->GetActorBase()->GetSex() == RE::SEX::kFemale;
    const float scale = cfg.colliderScale;
    const std::uint8_t baseFlag = external ? hs::kColExternal : 0;

    static_assert(std::size(kSpheres) < 32 && std::size(kCapsules) <= 32);
    const std::uint32_t owner = actor->GetFormID();

    for (const auto& d : kSpheres) {
        if (d.femaleOnly && !female) continue;
        auto* b = bone(d.bone);
        if (!b) continue;
        const float r = (female ? d.rFemale : d.rMale) * scale * SafeBoneScale(b) + (d.torso ? pad : 0.0f);
        if (r <= 0.0f) continue;
        const hs::V3 c = WorldPoint(b, d.local);
        const std::uint8_t fl = baseFlag | ((!external && d.ownHead) ? hs::kColOwnHead : 0);
        out.push_back({c, c, r, fl, std::uint8_t(1 + (&d - kSpheres)), owner});
    }
    if (external) AppendExternalFace(actor, cache, cfg, out);
    for (const auto& d : kCapsules) {
        auto* a = bone(d.boneA);
        auto* b = bone(d.boneB);
        if (!a || !b) continue;
        const float bScale = 0.5f * (SafeBoneScale(a) + SafeBoneScale(b));
        const float r = (female ? d.rFemale : d.rMale) * scale * bScale + (d.torso ? pad : 0.0f);
        if (r <= 0.0f) continue;
        const std::uint8_t fl = baseFlag | (d.hand ? hs::kColHand : 0);
        out.push_back({WorldPoint(a, d.localA), WorldPoint(b, d.localB), r, fl, std::uint8_t(32 + (&d - kCapsules)), owner});
    }

    struct HandNames {
        const char* hand;
        const char* f0[3];
        const char* f1[3];
        const char* f2[3];
        const char* f3[3];
        const char* f4[3];
    };
    static constexpr HandNames kHands[2] = {
        {"NPC L Hand [LHnd]",
         {"NPC L Finger00 [LF00]", "NPC L Finger01 [LF01]", "NPC L Finger02 [LF02]"},
         {"NPC L Finger10 [LF10]", "NPC L Finger11 [LF11]", "NPC L Finger12 [LF12]"},
         {"NPC L Finger20 [LF20]", "NPC L Finger21 [LF21]", "NPC L Finger22 [LF22]"},
         {"NPC L Finger30 [LF30]", "NPC L Finger31 [LF31]", "NPC L Finger32 [LF32]"},
         {"NPC L Finger40 [LF40]", "NPC L Finger41 [LF41]", "NPC L Finger42 [LF42]"}},
        {"NPC R Hand [RHnd]",
         {"NPC R Finger00 [RF00]", "NPC R Finger01 [RF01]", "NPC R Finger02 [RF02]"},
         {"NPC R Finger10 [RF10]", "NPC R Finger11 [RF11]", "NPC R Finger12 [RF12]"},
         {"NPC R Finger20 [RF20]", "NPC R Finger21 [RF21]", "NPC R Finger22 [RF22]"},
         {"NPC R Finger30 [RF30]", "NPC R Finger31 [RF31]", "NPC R Finger32 [RF32]"},
         {"NPC R Finger40 [RF40]", "NPC R Finger41 [RF41]", "NPC R Finger42 [RF42]"}},
    };

    HairZone ownHead{};
    bool haveOwnHead = false;
    if (!zones && !external) {
        if (auto* h = bone("NPC Head [Head]")) {
            ownHead.lo = ownHead.hi = WorldPoint(h, {});
            haveOwnHead = hs::finite(ownHead.lo);
        }
    }
    auto handNearHair = [&](const hs::V3& p) {
        if (!hs::finite(p)) return false;
        if (!zones) return external || !haveOwnHead || hs::len(p - ownHead.lo) <= kHandRigReach;
        for (const HairZone& z : *zones) {
            if (!hs::finite(z.lo) || !hs::finite(z.hi)) continue;
            const hs::V3 q{std::min(std::max(p.x, z.lo.x), z.hi.x), std::min(std::max(p.y, z.lo.y), z.hi.y),
                           std::min(std::max(p.z, z.lo.z), z.hi.z)};
            if (hs::len(p - q) <= kHandRigReach) return true;
        }
        return false;
    };
    const std::uint8_t handFlag = baseFlag | hs::kColHand;
    for (const auto& hd : kHands) {
        const auto palm = std::uint8_t(&hd == kHands ? 64 : 80);
        auto* bH = bone(hd.hand);
        if (!bH) continue;
        if (!handNearHair(WorldPoint(bH, {}))) continue;
        const float hsScale = scale * SafeBoneScale(bH);
        auto* f10 = bone(hd.f1[0]);
        auto* f40 = bone(hd.f4[0]);
        auto* f01 = bone(hd.f0[1]);
        if (!f10 || !f40 || !f01) {
            if (auto* f21 = bone(hd.f2[1])) {
                out.push_back({WorldPoint(bH, {}), WorldPoint(f21, {}), (female ? 1.85f : 2.15f) * hsScale, handFlag, std::uint8_t(palm + 9), owner});
            } else {
                const hs::V3 c = WorldPoint(bH, {});
                out.push_back({c, c, (female ? 2.0f : 2.3f) * hsScale, handFlag, std::uint8_t(palm + 10), owner});
            }
            continue;
        }
        const hs::V3 pH = WorldPoint(bH, {});
        const hs::V3 p10 = WorldPoint(f10, {});
        const hs::V3 p40 = WorldPoint(f40, {});
        const hs::V3 p01 = WorldPoint(f01, {});
        out.push_back({pH, p10, (female ? 1.65f : 1.95f) * hsScale, handFlag, std::uint8_t(palm + 0), owner});
        out.push_back({pH, p40, (female ? 1.60f : 1.90f) * hsScale, handFlag, std::uint8_t(palm + 1), owner});
        out.push_back({pH, p01, (female ? 1.55f : 1.85f) * hsScale, handFlag, std::uint8_t(palm + 2), owner});
        out.push_back({p10, p40, (female ? 1.50f : 1.80f) * hsScale, handFlag, std::uint8_t(palm + 3), owner});

        const char* const* fPtrs[5] = {hd.f0, hd.f1, hd.f2, hd.f3, hd.f4};
        static constexpr float kExt[5] = {1.4f, 1.4f, 1.4f, 1.2f, 1.1f};
        static constexpr float kRF[5] = {0.78f, 0.62f, 0.62f, 0.58f, 0.52f};
        static constexpr float kRM[5] = {0.92f, 0.74f, 0.74f, 0.70f, 0.64f};
        for (int fi = 0; fi < 5; ++fi) {
            auto* b1 = bone(fPtrs[fi][1]);
            auto* b2 = bone(fPtrs[fi][2]);
            if (!b1 || !b2) continue;
            const hs::V3 p1 = WorldPoint(b1, {});
            const hs::V3 p2 = WorldPoint(b2, {});
            const hs::V3 d = p2 - p1;
            const float dl = hs::len(d);
            const hs::V3 tip = dl > 1e-4f ? p2 + d * (kExt[fi] * SafeBoneScale(b2) / dl) : p2;
            const float r = (female ? kRF[fi] : kRM[fi]) * scale * SafeBoneScale(b2);
            out.push_back({p1, tip, r, handFlag, std::uint8_t(palm + 4 + fi), owner});
        }
    }
}

namespace {
struct PlaneCache {
    hs::V3 origin{};
    int age = 1 << 20;
    std::uint32_t lastCall = 0;
    std::vector<hs::Plane> planes;
};
std::unordered_map<RE::FormID, PlaneCache> g_planeCache;
std::uint32_t g_planeCalls = 0;

bool FloorLayer(RE::TESObjectREFR* ref, RE::COL_LAYER l) {
    using L = RE::COL_LAYER;
    switch (l) {
    case L::kStatic: case L::kAnimStatic: case L::kTerrain: case L::kGround:
        return true;
    case L::kProps: case L::kClutter: case L::kDebrisLarge: {
        auto* obj = ref ? ref->Get3D() : nullptr;
        return obj && std::isfinite(obj->worldBound.radius) && obj->worldBound.radius >= 30.0f;
    }
    default:
        return false;
    }
}
}

void GatherWorldPlanes(RE::Actor* actor, const Config& cfg, std::vector<hs::Plane>& out) {
    out.clear();
    if (!cfg.collisionsOn || !cfg.worldColliders || !actor) return;
    auto* cell = actor->GetParentCell();
    auto* world = cell ? cell->GetbhkWorld() : nullptr;
    auto* root = actor->Get3D(false);
    if (!world || !root) return;
    RE::NiPoint3 headNi = actor->GetPosition() + RE::NiPoint3{0.0f, 0.0f, 120.0f};
    if (auto* h = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"))) headNi = h->world.translate;
    const hs::V3 origin{headNi.x, headNi.y, headNi.z + 4.0f};
    if (!hs::finite(origin)) return;

    ++g_planeCalls;
    if ((g_planeCalls & 255u) == 0) {
        for (auto it = g_planeCache.begin(); it != g_planeCache.end();) {
            if (g_planeCalls - it->second.lastCall > 600u) it = g_planeCache.erase(it);
            else ++it;
        }
    }
    PlaneCache& pc = g_planeCache[actor->GetFormID()];
    pc.lastCall = g_planeCalls;
    if (++pc.age < 10 && hs::len(origin - pc.origin) < 10.0f) {
        out = pc.planes;
        return;
    }
    pc.age = 0;
    pc.origin = origin;
    pc.planes.clear();

    constexpr float kMaxDist = 40.0f;
    const float s = RE::bhkWorld::GetWorldScale();
    static constexpr hs::V3 kDirs[5] = {
        {0.0f, 0.0f, -1.0f},
        {0.5f, 0.0f, -0.8660254f}, {-0.5f, 0.0f, -0.8660254f},
        {0.0f, 0.5f, -0.8660254f}, {0.0f, -0.5f, -0.8660254f},
    };
    for (const hs::V3& d : kDirs) {
        const hs::V3 to = origin + d * kMaxDist;
        float start = 0.0f;
        for (int step = 0; step < 3 && start < 1.0f; ++step) {
            const hs::V3 a = origin + (to - origin) * start;
            RE::bhkPickData pick{};
            pick.rayInput.from = RE::hkVector4(a.x * s, a.y * s, a.z * s, 0.0f);
            pick.rayInput.to = RE::hkVector4(to.x * s, to.y * s, to.z * s, 0.0f);
            pick.rayInput.filterInfo.filter = static_cast<std::uint32_t>(RE::COL_LAYER::kLOS);
            world->PickObject(pick);
            if (!pick.rayOutput.HasHit() || !pick.rayOutput.rootCollidable) break;
            const auto layer = pick.rayOutput.rootCollidable->GetCollisionLayer();
            const float frac = start + (1.0f - start) * pick.rayOutput.hitFraction;
            auto* ref = RE::TESHavokUtilities::FindCollidableRef(*pick.rayOutput.rootCollidable);
            if (ref == actor || !FloorLayer(ref, layer)) {
                start = frac + 1.0f / kMaxDist;
                continue;
            }
            const float dist = frac * kMaxDist;
            if (!(dist >= 1.0f && dist <= kMaxDist)) break;
            float nf[4]{};
            std::memcpy(nf, &pick.rayOutput.normal.quad, 16);
            hs::V3 n{nf[0], nf[1], nf[2]};
            const float nl = hs::len(n);
            if (!hs::finite(n) || nl < 1e-4f) break;
            n *= 1.0f / nl;
            if (n.z < 0.7f) break;
            const hs::V3 hitPt = origin + d * dist;
            bool dup = false;
            for (const hs::Plane& pl : pc.planes) {
                if (hs::dot(n, pl.n) > 0.96f && std::fabs(hs::dot(hitPt - pl.p, pl.n)) < 1.5f) {
                    dup = true;
                    break;
                }
            }
            if (!dup) pc.planes.push_back({hitPt, n, 35.0f});
            break;
        }
    }
    out = pc.planes;
}

namespace {
struct BedCache {
    RE::FormID cell = 0, ref = 0;
    hs::V3 head{};
    std::shared_ptr<const hs::BedSurface> surface;
    std::chrono::steady_clock::time_point expires{};
};
std::unordered_map<RE::FormID, BedCache> g_beds;

bool CopyBedData(void* dst, const void* src, size_t size) noexcept {
    __try {
        std::memcpy(dst, src, size);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

std::shared_ptr<hs::BedSurface> ReadBed(RE::NiAVObject* root, hs::V3 head) {
    auto bed = std::make_shared<hs::BedSurface>();
    bed->centre = {std::round(head.x), std::round(head.y), head.z};
    using Visit = RE::BSVisit::BSVisitControl;
    size_t budget = 4 * 1024 * 1024, remaining = 50000;
    std::vector<std::uint8_t> vertices;
    std::vector<std::uint16_t> indices;
    std::vector<hs::V3> points;
    RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* geo) {
        auto* t = geo ? geo->AsTriShape() : nullptr;
        if (!t || t->GetAppCulled()) return Visit::kContinue;
        for (auto* node = t->parent; node && node != root; node = node->parent)
            if (node->GetAppCulled()) return Visit::kContinue;
        const auto& gd = t->GetGeometryRuntimeData();
        const auto* rd = gd.rendererData;
        if (gd.skinInstance || !gd.shaderProperty || !rd || !rd->rawVertexData || !rd->rawIndexData) return Visit::kContinue;
        const auto& td = t->GetTrishapeRuntimeData();
        auto vd = rd->vertexDesc;
        const size_t nv = td.vertexCount, nt = td.triangleCount;
        using Vertex = RE::BSGraphics::Vertex;
        if (!nt || nt > remaining || !nv || !vd.HasFlag(Vertex::VF_VERTEX) ||
            vd.HasFlag(Vertex::VF_SKINNED) || vd.HasFlag(Vertex::VF_LANDDATA)) return Visit::kContinue;
        std::uint64_t desc = 0;
        std::memcpy(&desc, &vd, sizeof(desc));
        size_t stride = (desc & 15u) * 4u;
        REX::W32::D3D11_BUFFER_DESC buffer{};
        if (rd->vertexBuffer) {
            rd->vertexBuffer->GetDesc(&buffer);
            if (!stride && buffer.byteWidth % nv == 0) stride = buffer.byteWidth / nv;
            if (nv * stride > buffer.byteWidth) return Visit::kContinue;
        }
        if (rd->indexBuffer) {
            rd->indexBuffer->GetDesc(&buffer);
            if (nt * 6 > buffer.byteWidth) return Visit::kContinue;
        }
        const auto full = vd.GetSize();
        const bool compact = stride + 8 == full && !vd.HasFlag(Vertex::VF_FULLPREC);
        if ((!compact && stride != full) || stride < 8 || nv * stride + nt * 6 > budget) return Visit::kContinue;
        remaining -= nt;
        budget -= nv * stride + nt * 6;
        vertices.resize(nv * stride);
        indices.resize(nt * 3);
        if (!CopyBedData(vertices.data(), rd->rawVertexData, vertices.size()) ||
            !CopyBedData(indices.data(), rd->rawIndexData, nt * 6)) return Visit::kContinue;
        points.resize(nv);
        for (size_t i = 0; i < nv; ++i) {
            hs::V3 v;
            const auto* pos = vertices.data() + i * stride;
            if (compact) {
                std::uint16_t xyz[3];
                std::memcpy(xyz, pos, sizeof(xyz));
                auto half = [](std::uint16_t x) {
                    const int e = (x >> 10) & 31;
                    if (e == 31) return std::numeric_limits<float>::quiet_NaN();
                    const int m = (x & 1023) + (e ? 1024 : 0);
                    return std::ldexp(float(x & 0x8000 ? -m : m), (e ? e : 1) - 25);
                };
                v = {half(xyz[0]), half(xyz[1]), half(xyz[2])};
            } else std::memcpy(&v, pos, sizeof(v));
            if (!hs::finite(v) || hs::dot(v,v) > 4096.0f * 4096.0f) return Visit::kContinue;
            points[i] = WorldPoint(t, v);
        }
        for (size_t i = 0; i < indices.size(); i += 3) {
            const auto a = indices[i], b = indices[i+1], c = indices[i+2];
            if (a < nv && b < nv && c < nv) bed->triangle(points[a], points[b], points[c]);
        }
        return Visit::kContinue;
    });
    return bed;
}
}

void GatherSceneBed(RE::Actor* actor, std::vector<hs::Plane>& out) {
    auto* cell = actor->GetParentCell();
    auto* root = actor->Get3D(false);
    auto* bone = root ? root->GetObjectByName(RE::BSFixedString(kSpheres[0].bone)) : nullptr;
    if (!cell || !bone) return;
    const hs::V3 head = WorldPoint(bone, kSpheres[0].local);
    if (!hs::finite(head)) return;
    const auto now = std::chrono::steady_clock::now();
    if (g_beds.size() > 32) std::erase_if(g_beds, [now](const auto& pair) { return pair.second.expires < now; });
    auto& cache = g_beds[actor->GetFormID()];
    const auto delta = head - cache.head;
    const float reach = cache.surface ? 18.0f : 8.0f;
    if (cache.cell != cell->GetFormID() || now >= cache.expires ||
        delta.x * delta.x + delta.y * delta.y > reach * reach || std::fabs(delta.z) > 8.0f) {
        const auto old = cache.ref;
        cache = {};
        cache.cell = cell->GetFormID();
        cache.head = head;
        std::vector<RE::NiPointer<RE::TESObjectREFR>> beds;
        const RE::NiPoint3 at{head.x, head.y, head.z};
        cell->ForEachReferenceInRange(at, 210.0f, [&](RE::TESObjectREFR* ref) {
            const auto* base = ref ? ref->GetBaseObject() : nullptr;
            const auto* furniture = base ? base->As<RE::TESFurniture>() : nullptr;
            if (furniture && furniture->furnFlags.any(RE::TESFurniture::ActiveMarker::kCanSleep) &&
                !ref->IsDisabled() && !ref->IsDeleted()) beds.emplace_back(ref);
            return RE::BSContainer::ForEachResult::kContinue;
        });
        std::sort(beds.begin(), beds.end(), [&](const auto& a, const auto& b) {
            return at.GetSquaredDistance(a->GetPosition()) < at.GetSquaredDistance(b->GetPosition());
        });
        float best = hs::BedSurface::missing;
        for (size_t i = 0; i < std::min<size_t>(4, beds.size()); ++i) {
            auto* mesh = beds[i]->Get3D();
            if (!mesh || mesh->GetAppCulled()) continue;
            const auto& bound = mesh->worldBound;
            if (bound.radius > 0 && at.GetDistance(bound.center) > bound.radius + 30.0f) continue;
            const auto surface = ReadBed(mesh, head);
            const float height = surface->height(head);
            if (height <= best || height < head.z - 27.0f || height > head.z - 1.0f) continue;
            best = height;
            cache.surface = surface;
            cache.ref = beds[i]->GetFormID();
        }
        cache.expires = now + std::chrono::milliseconds(cache.surface ? 4000 : 800);
        if (cache.ref && old != cache.ref)
            spdlog::info("hair: actor {:08X}, bed {:08X}, surface {:.2f}, skull {:.2f}", actor->GetFormID(), cache.ref, best, head.z);
    }
    if (cache.surface) {
        const float gap = head.z - cache.surface->height(head);
        if (gap >= 0.0f && gap <= 27.0f)
            out.push_back({cache.surface->centre, {0,0,1}, float(hs::BedSurface::half), cache.surface});
    }
}

void ResetCaches() {
    g_beds.clear();
    g_planeCache.clear();
    g_playerBody = {};
    g_armourTimer = 0;
}

void ForgetGameClock() { g_clock = {}; }

void Gather(RE::PlayerCharacter* player, float dt, float underwaterShare, const Config& cfg, Frame& out,
            const std::vector<HairZone>* zones) {
    out = {};
    auto* root = player ? player->Get3D(false) : nullptr;
    if (!root) return;
    if (root != g_playerBody.root) { ResetCaches(); g_playerBody.root = root; }
    const float frameDt = dt;
    dt = std::clamp(std::isfinite(dt) ? dt : 0.0f, 0.0f, 0.25f);

    {
        std::lock_guard lock(g_hitMutex);
        out.kick = g_pendingKick;
        g_pendingKick = {};
    }

    const float wz = player->GetWaterHeight();
    out.waterZ = (std::isfinite(wz) && wz > -1e29f) ? wz : -1e30f;

    if (cfg.wetnessOn) {
        double hoursNow = std::numeric_limits<double>::quiet_NaN();
        float timescale = 20.0f;
        if (auto* cal = RE::Calendar::GetSingleton()) {
            if (cal->gameDaysPassed && std::isfinite(cal->gameDaysPassed->value)) hoursNow = double(cal->gameDaysPassed->value) * 24.0;
            if (cal->timeScale && std::isfinite(cal->timeScale->value) && cal->timeScale->value > 0.0f) timescale = cal->timeScale->value;
        }
        out.timescale = timescale;
        const double skipped = hs::wet::Feed(g_clock, hoursNow, frameDt, timescale);
        out.skippedHours = skipped;
        if (skipped > 0.0) { g_heatAge = 99.0f; g_exposureAge = 99.0f; }
        float snow = 0.0f;
        const float intensity = RainIntensity(player, snow);
        out.rainIntensity = intensity;
        out.raining = intensity > 0.05f;
        g_heatAge += dt;
        if (g_heatAge >= 1.0f) { g_heatAge = 0; g_heat = cfg.fireDryBoost > 0 ? ScanHeat(player, cfg.fireRadius) : 0.0f; }
        out.heat = g_heat;
        g_exposureAge += dt;
        if (out.raining && g_exposureAge >= 0.5f) {
            g_exposureAge = 0;
            float exp = SkyExposure(player);
            const int shelter = hsp::helmet::HeadgearShelterClass(player);
            if (shelter == 2) exp *= 0.15f;
            else if (shelter == 1) exp *= 0.40f;
            g_exposure = std::clamp(exp, 0.0f, 1.0f);
        }
        if (!out.raining) g_exposure = 1.0f;
        out.exposure = g_exposure;

        const float effRain = intensity * (1.0f - 0.65f * snow) * g_exposure;
        const float rainCap = std::clamp(cfg.rainMaxWet, 0.0f, 1.0f) *
                              (0.45f + 0.55f * std::min(intensity, 1.0f)) *
                              std::clamp(g_exposure * 1.25f, 0.0f, 1.0f);
        const float heatBoost = 1.0f + std::max(cfg.fireDryBoost, 0.0f) * g_heat;
        const float dryStep = dt * hs::wet::DryRate(cfg.dryTime, cfg.dryGameHours, timescale) * heatBoost;
        if (underwaterShare > 0.02f) {
            g_wet += dt / 2.0f;
        } else if (effRain > 0.02f && g_wet < rainCap) {
            g_wet = std::min(rainCap, g_wet + (dt / std::max(cfg.rainSoakTime, 1.0f)) * effRain - dryStep * g_heat * 0.5f);
        } else if (effRain > 0.02f && g_wet > rainCap) {
            g_wet = std::max(rainCap, g_wet - dryStep * 0.65f);
        } else {
            g_wet -= dryStep;
        }
        g_wet = std::clamp(g_wet, 0.0f, 1.0f);

        if (skipped > 0.0 && underwaterShare <= 0.02f) {
            const float before = g_wet;
            g_wet = hs::wet::AfterSkip(g_wet, skipped, cfg.dryGameHours, heatBoost, effRain, rainCap, cfg.dryTime, cfg.rainSoakTime);

            static auto lastSkipLog = std::chrono::steady_clock::time_point{};
            const auto nowLog = std::chrono::steady_clock::now();
            if (nowLog - lastSkipLog >= std::chrono::seconds(2)) {
                lastSkipLog = nowLog;
                spdlog::info("wetness: {:.2f} game hours passed outside the frames (wait, sleep or travel; timescale {:.0f}): wet {:.0f}% -> {:.0f}%{}{}",
                         skipped, timescale, before * 100.0f, g_wet * 100.0f, effRain > 0.02f ? std::format(", in rain (max {:.0f}%)", rainCap * 100.0f) : std::string(),
                         g_heat > 0.01f ? std::format(", fire heat {:.2f}", g_heat) : std::string());
            }
        }
        out.wetness = g_wet;
    } else {
        g_wet = 0;
        g_clock = {};
    }

    if (!cfg.collisionsOn) return;

    g_armourTimer -= dt;
    if (g_armourTimer <= 0) {
        g_armourTimer = 2.0f;
        g_armourFactor = ArmourFactor(player);
    }
    out.armourPad = cfg.armourPadding * g_armourFactor;

    static const std::vector<HairZone> kEverywhere{{{-1e30f, -1e30f, -1e30f}, {1e30f, 1e30f, 1e30f}}};
    GatherBody(player, g_playerBody, out.armourPad, cfg, out.colliders, false, zones ? zones : &kEverywhere);
    GatherWorldPlanes(player, cfg, out.planes);

    if (cfg.gearColliders) {
        if (const auto& biped = player->GetBiped(false)) {
            for (auto slot : kGearSlots) {
                auto* part = biped->objects[slot].partClone.get();
                if (!part || part->GetFlags().any(RE::NiAVObject::Flag::kHidden)) continue;
                const auto& wb = part->worldBound;
                if (!(wb.radius > 0.5f) || !std::isfinite(wb.center.x)) continue;
                const float r = std::min(wb.radius * 0.5f, cfg.gearColliderSize);
                const hs::V3 c{wb.center.x, wb.center.y, wb.center.z};
                out.colliders.push_back({c, c, r});
                ++out.gear;
            }
        }
    }
}

}
