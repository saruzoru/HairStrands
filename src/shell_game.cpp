// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "shell_game.h"
#include "cape_link.h"
#include "config.h"
#include "shoulder_pose.h"

#include <d3d11.h>

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <mutex>
#include <thread>

namespace hsp::shell {
namespace {
using Clock = std::chrono::steady_clock;

constexpr int kBones = hs::TorsoShellInput::kBones;
constexpr const char* kAxis[kBones] = {"NPC Pelvis [Pelv]", "NPC Spine [Spn0]", "NPC Spine1 [Spn1]",
                                       "NPC Spine2 [Spn2]", "NPC Neck [Neck]",  "NPC Head [Head]"};
constexpr int kAlign[kBones] = {3, 2, 1, 0, 4, 5};
constexpr const char* kArmWords[] = {"upperarm", "forearm", "hand", "finger", "thumb"};
constexpr int kSpine2 = 3;
constexpr int kNeck = 4, kHead = 5;

constexpr std::size_t kFrameBudget = 256 * 1024;
constexpr std::size_t kPlayerBudget = 6 * kFrameBudget;
constexpr auto kPlayerSlice = std::chrono::microseconds(850);
constexpr auto kPlayerWatch = std::chrono::milliseconds(100);
constexpr auto kPlayerDebounce = std::chrono::milliseconds(65);
constexpr auto kHiddenDebounce = std::chrono::milliseconds(180);
constexpr std::size_t kMaxGatherBytes = 64u << 20;
constexpr std::size_t kMaxShapes = 96;

constexpr std::uint32_t kMaxVerts = 0x100000;
constexpr std::uint32_t kMaxIndices = 0x100000;
constexpr std::uint32_t kMaxPalette = 1024;
constexpr std::uint32_t kMaxPartitions = 1024;
constexpr std::uint32_t kMaxRetries = 3;
constexpr std::uint32_t kNoSkin = 0xFFFFFFFFu;
constexpr auto kWatchEvery = std::chrono::milliseconds(500);
constexpr auto kWatchSoon = std::chrono::milliseconds(150);
constexpr auto kDebounce = std::chrono::milliseconds(300);
constexpr auto kScanEvery = std::chrono::seconds(2);
constexpr float kGearReach = 45.0f;
constexpr std::size_t kMaxExtraGear = 16;

constexpr RE::BIPED_OBJECT kGearSlots[] = {
    RE::BIPED_OBJECT::kShield,      RE::BIPED_OBJECT::kOneHandSword, RE::BIPED_OBJECT::kOneHandDagger, RE::BIPED_OBJECT::kOneHandAxe,
    RE::BIPED_OBJECT::kOneHandMace, RE::BIPED_OBJECT::kTwoHandMelee, RE::BIPED_OBJECT::kBow,           RE::BIPED_OBJECT::kStaff,
    RE::BIPED_OBJECT::kCrossbow,    RE::BIPED_OBJECT::kQuiver};
constexpr std::size_t kGearSlotCount = sizeof(kGearSlots) / sizeof(kGearSlots[0]);

bool IsGearSlot(int slot) { return slot == int(RE::BIPED_OBJECT::kShield) || slot >= int(RE::BIPED_OBJECT::kEditorTotal); }

float HalfToF32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            std::uint32_t m = mant, e = 113;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

hs::M34 ToM34(const RE::NiTransform& t) {
    hs::M34 m;
    const float s = std::isfinite(t.scale) ? t.scale : 1.0f;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) m.m[r][c] = t.rotate.entry[r][c] * s;
    m.m[0][3] = t.translate.x; m.m[1][3] = t.translate.y; m.m[2][3] = t.translate.z;
    return m;
}

bool FiniteM(const hs::M34& m) {
    for (const auto& row : m.m)
        for (const float v : row)
            if (!std::isfinite(v)) return false;
    return true;
}

bool Invert(const hs::M34& m, hs::M34& out) {
    hs::M3 inv;
    if (!hs::invertLinear(m, inv)) return false;
    const hs::V3 nt = inv.mul(hs::V3{m.m[0][3], m.m[1][3], m.m[2][3]}) * -1.0f;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out.m[r][c] = inv.m[r][c];
    out.m[0][3] = nt.x; out.m[1][3] = nt.y; out.m[2][3] = nt.z;
    return FiniteM(out);
}

bool SafeCopy(void* to, const void* from, std::size_t bytes) noexcept {
    __try {
        std::memcpy(to, from, bytes);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

std::string Lower(const char* s) {
    std::string out(s ? s : "");
    for (char& ch : out) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

std::uint64_t Mix(std::uint64_t h, std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

void LogLeftOut(const std::string& shape, const std::string& why) {
    static auto* seen = new std::unordered_set<std::string>();
    if (seen->size() >= 400) return;
    if (seen->insert(shape + "|" + why).second) spdlog::info("body shell: shape '{}' is left out: {}", shape, why);
}

std::uint32_t NonPosVertexBytes(const RE::BSGraphics::VertexDesc& vd) {
    using V = RE::BSGraphics::Vertex;
    std::uint32_t nonPos = 0;
    if (vd.HasFlag(V::VF_UV)) nonPos += 4u;
    if (vd.HasFlag(V::VF_UV_2)) nonPos += 4u;
    if (vd.HasFlag(V::VF_NORMAL)) {
        nonPos += 4u;
        if (vd.HasFlag(V::VF_TANGENT)) nonPos += 4u;
    } else if (vd.HasFlag(V::VF_TANGENT)) {
        nonPos += 4u;
    }
    if (vd.HasFlag(V::VF_COLORS)) nonPos += 4u;
    if (vd.HasFlag(V::VF_SKINNED)) nonPos += 12u;
    if (vd.HasFlag(V::VF_EYEDATA)) nonPos += 4u;
    return nonPos;
}

struct Layout {
    std::uint32_t count = 0, stride = 0, skinOff = kNoSkin;
    bool posFloat = true;
};

bool LayoutOf(RE::BSGraphics::VertexDesc vd, const RE::BSGraphics::TriShape* rd, std::uint32_t partVerts, std::uint32_t wholeVerts,
              Layout& out) {
    using V = RE::BSGraphics::Vertex;
    if (!rd || partVerts == 0 || partVerts > kMaxVerts || wholeVerts > kMaxVerts || !vd.HasFlag(V::VF_VERTEX)) return false;
    std::uint32_t byteSize = 0;
    if (rd->vertexBuffer) {
        D3D11_BUFFER_DESC bd{};
        reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer)->GetDesc(&bd);
        byteSize = bd.ByteWidth;
    }
    std::uint64_t rawDesc = 0;
    std::memcpy(&rawDesc, &vd, sizeof(rawDesc));
    const std::uint32_t descStride = std::uint32_t(rawDesc & 0xFu) * 4u;
    const std::uint32_t nonPos = NonPosVertexBytes(vd);
    const bool wide = vd.HasFlag(V::VF_FULLPREC) || vd.HasFlag(V::VF_SKINNED);
    std::uint32_t count = partVerts, stride = 0;
    if (byteSize > 0) {
        if (wholeVerts > 0 && byteSize % wholeVerts == 0 && byteSize / wholeVerts >= nonPos + 8u) {
            count = wholeVerts;
            stride = byteSize / wholeVerts;
        } else if (byteSize % partVerts == 0 && byteSize / partVerts >= nonPos + 8u) {
            stride = byteSize / partVerts;
        }
    }
    if (stride == 0) {
        stride = descStride >= nonPos + 8u ? descStride : nonPos + (wide ? 16u : 8u);
        if (byteSize > 0) count = std::min(count, byteSize / stride);
    }
    if (count == 0 || stride > 160u) return false;
    const bool posFloat = stride >= 12u && (stride >= nonPos + 12u || wide);
    if (stride < (posFloat ? 12u : 8u)) return false;
    out.count = count;
    out.stride = stride;
    out.posFloat = posFloat;
    out.skinOff = kNoSkin;
    if (vd.HasFlag(V::VF_SKINNED)) {
        const std::uint32_t off = vd.GetAttributeOffset(V::VA_SKINNING);
        const std::uint32_t own = descStride ? descStride : vd.GetSize();
        if (own == stride && off >= 8u && off + 12u <= stride) out.skinOff = off;
    }
    return true;
}

inline hs::V3 DecodePos(const std::uint8_t* p, bool posFloat) {
    if (posFloat) {
        float xyz[3];
        std::memcpy(xyz, p, 12);
        return {xyz[0], xyz[1], xyz[2]};
    }
    std::uint16_t h[3];
    std::memcpy(h, p, 6);
    return {HalfToF32(h[0]), HalfToF32(h[1]), HalfToF32(h[2])};
}

RE::NiPointer<RE::NiNode> Demand(const char* model) {
    RE::BSModelDB::DBTraits::ArgsType args{};
    RE::NiPointer<RE::NiNode> root;
    auto r = RE::BSModelDB::Demand(model, root, args);
    if (r != RE::BSResource::ErrorCode::kNone || !root) {
        const std::string withPrefix = std::string("meshes\\") + model;
        r = RE::BSModelDB::Demand(withPrefix.c_str(), root, args);
    }
    return r == RE::BSResource::ErrorCode::kNone ? root : RE::NiPointer<RE::NiNode>();
}

constexpr const char* kUpperArms[2] = {"NPC R UpperArm [RUar]", "NPC L UpperArm [LUar]"};
struct Rest {
    bool ok = false;
    hs::M34 bind[kBones];
    bool arms = false;
    hs::M34 clav[2], arm[2];
};
const Rest* SkeletonRest(RE::Actor* actor) {
    static auto* cache = new std::unordered_map<std::string, Rest>();
    auto* race = actor ? actor->GetRace() : nullptr;
    auto* base = actor ? actor->GetActorBase() : nullptr;
    if (!race || !base) return nullptr;
    const int sex = base->GetSex() == RE::SEX::kFemale ? 1 : 0;
    const char* model = race->skeletonModels[sex].GetModel();
    if (!model || !*model) return nullptr;
    const std::string key = Lower(model);
    if (auto it = cache->find(key); it != cache->end()) return &it->second;
    if (cache->size() >= 16) cache->clear();
    Rest& r = (*cache)[key];
    const auto t0 = Clock::now();
    std::string why;
    if (auto root = Demand(model)) {
        bool all = true;
        for (int i = 0; i < kBones && all; ++i) {
            auto* node = root->GetObjectByName(RE::BSFixedString(kAxis[i]));
            if (!node) { why = std::string("it has no node '") + kAxis[i] + "'"; all = false; break; }
            RE::NiTransform t = node->local;
            int guard = 0;
            for (auto* p = node->parent; p && guard < 64; p = p->parent, ++guard) t = p->local * t;
            r.bind[i] = ToM34(t);
            if (!FiniteM(r.bind[i])) { why = std::string("the rest transform of '") + kAxis[i] + "' is not finite"; all = false; }
        }
        r.ok = all;
        r.arms = all;
        for (int i = 0; i < 2 && r.arms; ++i) {
            auto* arm = root->GetObjectByName(RE::BSFixedString(kUpperArms[i]));
            auto* clav = arm ? arm->parent : nullptr;
            if (!clav || Lower(clav->name.c_str() ? clav->name.c_str() : "").find("clavicle") == std::string::npos) { r.arms = false; break; }
            RE::NiTransform t = clav->local;
            int guard = 0;
            for (auto* p = clav->parent; p && guard < 64; p = p->parent, ++guard) t = p->local * t;
            r.clav[i] = ToM34(t);
            r.arm[i] = ToM34(t * arm->local);
            r.arms = FiniteM(r.clav[i]) && FiniteM(r.arm[i]);
        }
    } else {
        why = "the model could not be loaded";
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (r.ok)
        spdlog::info("body shell: rest pose of the six torso bones read from the skeleton '{}' in {:.2f} ms (pelvis at height {:.1f}, head at {:.1f})",
                     model, ms, r.bind[0].m[2][3], r.bind[5].m[2][3]);
    else
        spdlog::info("body shell: no rest pose from the skeleton '{}' ({}; {:.2f} ms): it is taken from the worn shapes' skins", model, why, ms);
    return &r;
}

struct ShapeCopy {
    struct Block {
        Layout lay;
        std::uint32_t part = 0;
        std::uintptr_t rawSeen = 0;
        std::vector<std::uint8_t> bytes;
    };
    struct Part {
        std::uint32_t index = 0, block = 0;
        std::uint32_t tris = 0, strips = 0, indices = 0;
        std::uintptr_t idxSeen = 0;
        std::vector<std::uint16_t> idx;
        std::vector<std::uint16_t> stripLen;
        std::vector<std::uint16_t> palette;
    };
    struct BoneList {
        std::uint16_t bone = 0;
        std::vector<RE::NiSkinData::BoneVertData> v;
    };
    std::string name;
    std::uint32_t nb = 0, np = 0;
    std::uint32_t whole = 0;
    bool useLists = false;
    std::vector<std::string> boneNames;
    std::vector<hs::M34> skinToBone;
    std::vector<Block> blocks;
    std::vector<Part> parts;
    std::vector<BoneList> lists;
};

struct Job {
    std::vector<ShapeCopy> shapes;
    hs::M34 bind[kBones];
    bool bindFromSkeleton = false;
    bool female = true;
    hs::shoulder::Turns turns;
    hs::TorsoShellOptions opt;

    bool dropHeadgear = false;

    std::shared_ptr<hs::TorsoShell> shell;
    hs::TorsoShellInfo info;
    std::string err;
    std::uint32_t shapesUsed = 0, tris = 0, armTris = 0, badTris = 0;
    std::string coveredShapes;
    bool wornRim = false;
    std::uint32_t sleeveTris = 0;
    hs::shoulder::SleeveFit sleeves[2];
    hs::V3 idleShoulder[2];
    std::uint32_t posedTris = 0, standOff = 0;
    std::vector<hs::TorsoTri> padOnly;
    float posedMax = 0.0f;
    std::vector<std::pair<std::string, std::string>> leftOut;
    float msPrep = 0.0f, msBake = 0.0f;
    std::atomic<bool> done{false};
    std::atomic<bool> abandoned{false};
};

bool BindFromSkins(Job& j) {
    bool known[kBones] = {};
    auto boneOf = [](const ShapeCopy& sc, int axis) -> int {
        for (std::size_t b = 0; b < sc.boneNames.size(); ++b)
            if (sc.boneNames[b] == kAxis[axis]) return int(b);
        return -1;
    };
    const ShapeCopy* best = nullptr;
    int bestN = 0;
    for (const auto& sc : j.shapes) {
        int n = 0;
        for (int i = 0; i < kBones; ++i) n += boneOf(sc, i) >= 0 ? 1 : 0;
        if (n > bestN) { bestN = n; best = &sc; }
    }
    if (!best) return false;
    for (int i = 0; i < kBones; ++i) {
        const int b = boneOf(*best, i);
        if (b >= 0 && Invert(best->skinToBone[std::size_t(b)], j.bind[i])) known[i] = true;
    }
    for (int pass = 0; pass < 3; ++pass)
        for (const auto& sc : j.shapes) {
            if (&sc == best) continue;
            int ref = -1, refAxis = -1;
            for (const int a : kAlign) {
                const int b = boneOf(sc, a);
                if (b >= 0 && known[a]) { ref = b; refAxis = a; break; }
            }
            if (ref < 0) continue;
            const hs::M34 A = j.bind[refAxis] * sc.skinToBone[std::size_t(ref)];
            for (int i = 0; i < kBones; ++i) {
                if (known[i]) continue;
                const int b = boneOf(sc, i);
                hs::M34 inv;
                if (b < 0 || !Invert(sc.skinToBone[std::size_t(b)], inv)) continue;
                j.bind[i] = A * inv;
                known[i] = FiniteM(j.bind[i]);
            }
        }
    for (const bool k : known)
        if (!k) return false;
    return true;
}

constexpr float kStandAbove = 4.5f;
constexpr float kArmMoved = 2.0f;

bool ShapeToSoup(Job& j, const ShapeCopy& sc, std::vector<hs::TorsoTri>& out, std::string& why) {
    int ref = -1, refAxis = -1;
    for (const int a : kAlign) {
        for (std::size_t b = 0; b < sc.boneNames.size(); ++b)
            if (sc.boneNames[b] == kAxis[a]) { ref = int(b); refAxis = a; break; }
        if (ref >= 0) break;
    }
    if (ref < 0) { why = "it is not skinned to a torso bone"; return false; }

    if (refAxis == 5 && j.dropHeadgear) { why = "it is headgear (skinned to the head alone): the helmet shell holds it"; return false; }
    const hs::M34 A = j.bind[refAxis] * sc.skinToBone[std::size_t(ref)];
    if (!FiniteM(A)) { why = "its skin transform is not finite"; return false; }
    std::vector<std::uint8_t> armBone(sc.nb, 0);

    std::vector<std::int8_t> limb(sc.nb, -1);
    hs::V3 joint[2][4];
    hs::M34 armLocal[2];
    bool hasArm[2] = {};
    bool hasJoint[2][4] = {};
    for (std::uint32_t b = 0; b < sc.nb; ++b) {
        const std::string low = Lower(sc.boneNames[b].c_str());
        for (const char* w : kArmWords)
            if (low.find(w) != std::string::npos) { armBone[b] = 1; break; }
        int side = -1;
        const auto kind = hs::shoulder::Classify(low, side);
        if (kind == hs::shoulder::kNone || side < 0) continue;
        limb[b] = std::int8_t((kind == hs::shoulder::kClavicle ? 0 : (kind == hs::shoulder::kArm ? 2 : 4)) + side);
        int slot = -1;
        if (kind == hs::shoulder::kPauldron) slot = 3;
        else if (low.find("clavicle") != std::string::npos) slot = 0;
        else if (low.find("upperarm") != std::string::npos) slot = low.find("twist") == std::string::npos ? 1 : (low.find("twist1") != std::string::npos ? 2 : -1);
        hs::M34 inv;
        if (slot >= 0 && b < sc.skinToBone.size() && Invert(sc.skinToBone[b], inv)) {
            joint[side][slot] = A.point(hs::V3{inv.m[0][3], inv.m[1][3], inv.m[2][3]});
            hasJoint[side][slot] = hs::finite(joint[side][slot]);
            if (slot == 1) hasArm[side] = Invert(A * inv, armLocal[side]);
        }
    }
    const hs::V3* jc[2] = {hasJoint[0][0] ? &joint[0][0] : nullptr, hasJoint[1][0] ? &joint[1][0] : nullptr};
    const hs::V3* ju[2] = {hasJoint[0][1] ? &joint[0][1] : (hasJoint[0][2] ? &joint[0][2] : nullptr),
                           hasJoint[1][1] ? &joint[1][1] : (hasJoint[1][2] ? &joint[1][2] : nullptr)};
    const hs::V3* jp[2] = {hasJoint[0][3] ? &joint[0][3] : nullptr, hasJoint[1][3] ? &joint[1][3] : nullptr};
    hs::shoulder::Pose pose;
    hs::shoulder::Make(j.bind[kSpine2], j.female, jc, ju, pose, jp, &j.turns);

    const bool turned = pose.ok && j.turns.on;
    hs::shoulder::Pose idle = pose;
    if (turned) hs::shoulder::Make(j.bind[kSpine2], j.female, jc, ju, idle, jp);
    hs::M34 toSpine;
    if (pose.ok && Invert(j.bind[kSpine2], toSpine)) {
        for (int i = 0; i < 2; ++i)
            if (hasArm[i]) j.idleShoulder[i] = toSpine.point(pose.juTo[i]);
    }

    auto drawnOf = [&](const hs::V3& p, const float* wl, float inv, const hs::shoulder::Pose& pose) -> hs::V3 {
        if (!pose.ok || !hs::finite(p) || !(wl[0] + wl[1] + wl[2] + wl[3] + wl[4] + wl[5] > 0.0f)) return p;
        const float wc[2] = {wl[0] * inv, wl[1] * inv}, wa[2] = {wl[2] * inv, wl[3] * inv}, wp[2] = {wl[4] * inv, wl[5] * inv};
        const hs::V3 q = hs::shoulder::Move(pose, p, wc, wa, wp);
        return hs::finite(q) ? q : p;
    };

    const std::size_t nBlocks = sc.blocks.size();
    std::vector<std::vector<hs::V3>> pos(nBlocks), drawn(nBlocks), still(nBlocks);
    std::vector<std::vector<float>> arm(nBlocks);
    for (std::size_t bi = 0; bi < nBlocks; ++bi) {
        const auto& bl = sc.blocks[bi];
        const std::uint32_t n = bl.lay.count;
        if (bl.bytes.size() < std::size_t(n) * bl.lay.stride) { why = "its vertex copy is short"; return false; }
        pos[bi].resize(n);
        drawn[bi].resize(n);
        if (turned) still[bi].resize(n);
        arm[bi].assign(n, -1.0f);
        std::uint32_t bad = 0;
        for (std::uint32_t v = 0; v < n; ++v) {
            const hs::V3 p = A.point(DecodePos(&bl.bytes[std::size_t(v) * bl.lay.stride], bl.lay.posFloat));
            const bool ok = hs::finite(p) && std::fabs(p.x) < 1000.0f && std::fabs(p.y) < 1000.0f && std::fabs(p.z) < 1000.0f;
            bad += ok ? 0u : 1u;
            pos[bi][v] = ok ? p : hs::V3{std::nanf(""), 0.0f, 0.0f};
        }
        if (std::uint64_t(bad) * 50u > n) { why = "its vertex data is not in a format this reads"; return false; }
    }
    bool weights = false;

    if (sc.useLists && nBlocks == 1 && sc.blocks[0].lay.count == sc.whole) {
        const std::uint32_t n = sc.blocks[0].lay.count;
        std::vector<float> tot(n, 0.0f), as(n, 0.0f), wl(std::size_t(n) * 6, 0.0f);
        for (const auto& bl : sc.lists) {
            if (bl.bone >= sc.nb) continue;
            for (const auto& e : bl.v) {
                if (e.vert >= n || !(e.weight > 0.0f)) continue;
                tot[e.vert] += e.weight;
                if (armBone[bl.bone]) as[e.vert] += e.weight;
                if (limb[bl.bone] >= 0) wl[std::size_t(e.vert) * 6 + std::size_t(limb[bl.bone])] += e.weight;
                weights = true;
            }
        }
        if (weights)
            for (std::uint32_t v = 0; v < n; ++v) {
                arm[0][v] = tot[v] > 1e-5f ? as[v] / tot[v] : 0.0f;
                drawn[0][v] = drawnOf(pos[0][v], &wl[std::size_t(v) * 6], tot[v] > 1e-5f ? 1.0f / tot[v] : 0.0f, pose);
                if (turned) still[0][v] = drawnOf(pos[0][v], &wl[std::size_t(v) * 6], tot[v] > 1e-5f ? 1.0f / tot[v] : 0.0f, idle);
            }
    }
    if (!weights) {
        for (const auto& bl : sc.blocks)
            if (bl.lay.skinOff == kNoSkin) { why = "its skin weights cannot be read (arms cannot be told from the torso)"; return false; }
    }
    std::uint32_t used = 0;
    for (const auto& pt : sc.parts) {
        if (pt.block >= nBlocks) continue;
        const auto& bl = sc.blocks[pt.block];
        const auto& P = pos[pt.block];
        auto& D = drawn[pt.block];
        auto& S = turned ? still[pt.block] : D;
        auto& AW = arm[pt.block];
        const std::uint32_t n = bl.lay.count;

        auto armOf = [&](std::uint32_t v) -> float {
            float& a = AW[v];
            if (a >= 0.0f) return a;
            const std::uint8_t* e = &bl.bytes[std::size_t(v) * bl.lay.stride + bl.lay.skinOff];
            std::uint16_t hw[4];
            std::memcpy(hw, e, 8);
            float tot = 0.0f, as = 0.0f, wl[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 4; ++k) {
                const float w = HalfToF32(hw[k]);
                if (!(w > 0.0f) || !std::isfinite(w)) continue;
                const std::uint32_t local = e[8 + k];
                const std::uint32_t bone = pt.palette.empty() ? local : (local < pt.palette.size() ? std::uint32_t(pt.palette[local]) : sc.nb);
                if (bone >= sc.nb) continue;
                tot += w;
                if (armBone[bone]) as += w;
                if (limb[bone] >= 0) wl[limb[bone]] += w;
            }
            a = tot > 1e-5f ? as / tot : 0.0f;
            D[v] = drawnOf(P[v], wl, tot > 1e-5f ? 1.0f / tot : 0.0f, pose);
            if (turned) S[v] = drawnOf(P[v], wl, tot > 1e-5f ? 1.0f / tot : 0.0f, idle);
            return a;
        };
        auto emit = [&](std::uint32_t i0, std::uint32_t i1, std::uint32_t i2) {
            if (i0 >= n || i1 >= n || i2 >= n || i0 == i1 || i1 == i2 || i0 == i2) return;
            bool sleeve = false;
            const hs::V3 &a = P[i0], &b = P[i1], &c = P[i2];
            if ((armOf(i0) + armOf(i1) + armOf(i2)) * (1.0f / 3.0f) >= 0.5f) {
                const float sx = j.bind[3].m[0][3], sz = j.bind[3].m[2][3];
                const float cx = (a.x + b.x + c.x) * (1.0f / 3.0f), cz = (a.z + b.z + c.z) * (1.0f / 3.0f);
                if (!(std::fabs(cx - sx) < 17.0f && cz > sz + 3.0f)) {
                    if (!pose.ok) { ++j.armTris; return; }
                    sleeve = true;
                    const auto offset = (S[i0] + S[i1] + S[i2]) * (1.0f / 3.0f) - idle.juTo[cx >= sx ? 0 : 1];
                    if (!(offset.z > -20.0f && offset.x * offset.x + offset.y * offset.y < 12.0f * 12.0f)) {
                        ++j.armTris;
                        return;
                    }
                }

                if (pose.ok && (S[i0].z + S[i1].z + S[i2].z) * (1.0f / 3.0f) - idle.juTo[cx >= sx ? 0 : 1].z > kStandAbove) {
                    ++j.standOff;

                    if (hs::finite(D[i0]) && hs::finite(D[i1]) && hs::finite(D[i2])) j.padOnly.push_back(hs::TorsoTri{D[i0], D[i1], D[i2]});
                    return;
                }
                const int side = cx >= sx ? 0 : 1;
                if (pose.ok && hasArm[side]) {
                    for (auto v : {i0, i1, i2})
                        if (AW[v] >= 0.35f) j.sleeves[side].sample(armLocal[side].point(P[v]));
                }

                if (turned && hs::len(D[i0] + D[i1] + D[i2] - S[i0] - S[i1] - S[i2]) > 3.0f * kArmMoved) { ++j.armTris; return; }
            }
            if (!hs::finite(a) || !hs::finite(b) || !hs::finite(c)) { ++j.badTris; return; }

            const hs::V3 &da = D[i0], &db = D[i1], &dc = D[i2];
            if (!hs::finite(da) || !hs::finite(db) || !hs::finite(dc)) { ++j.badTris; return; }
            const float mv = std::max(std::max(hs::len(da - a), hs::len(db - b)), hs::len(dc - c));
            if (mv > 0.01f) {
                ++j.posedTris;
                j.posedMax = std::max(j.posedMax, mv);
            }
            if (sleeve) ++j.sleeveTris;
            out.push_back(hs::TorsoTri{da, db, dc});
            ++used;
        };
        if (pt.tris > 0) {
            for (std::uint32_t t = 0; t < pt.tris && std::size_t(t) * 3 + 2 < pt.idx.size(); ++t)
                emit(pt.idx[std::size_t(t) * 3], pt.idx[std::size_t(t) * 3 + 1], pt.idx[std::size_t(t) * 3 + 2]);
        } else {
            std::size_t off = 0;
            for (const std::uint16_t lenS : pt.stripLen) {
                if (off + lenS > pt.idx.size()) break;
                for (std::uint16_t k = 2; k < lenS; ++k) {
                    const std::uint16_t a = pt.idx[off + k - 2], b = pt.idx[off + k - 1], c = pt.idx[off + k];
                    if (k & 1u) emit(b, a, c);
                    else emit(a, b, c);
                }
                off += lenS;
            }
        }
    }
    if (used == 0) { why = "all of it belongs to the arms, or it has no triangles"; return false; }
    return true;
}

void RunJob(Job& j) {
    const auto t0 = Clock::now();
    if (!j.bindFromSkeleton && !BindFromSkins(j)) {
        j.err = "the worn shapes do not give the rest pose of all six torso bones";
        j.shapes.clear();
        return;
    }
    hs::TorsoShellInput in;
    for (int i = 0; i < kBones; ++i) in.bind[i] = j.bind[i];
    for (const auto& sc : j.shapes) {
        std::string why;
        if (ShapeToSoup(j, sc, in.body, why)) {
            if (j.shapesUsed++) j.coveredShapes += ", ";
            j.coveredShapes += sc.name;
        }
        else j.leftOut.emplace_back(sc.name, why);
    }
    j.shapes.clear();
    j.shapes.shrink_to_fit();
    in.padOnly = std::move(j.padOnly);
    in.turned = j.turns.on;
    j.tris = std::uint32_t(in.body.size());
    const auto t1 = Clock::now();
    j.msPrep = std::chrono::duration<float, std::milli>(t1 - t0).count();
    if (in.body.empty()) { j.err = "no triangle of what is worn is on the torso"; return; }
    auto sh = std::make_shared<hs::TorsoShell>();
    const bool ok = sh->build(in, j.opt, j.info);
    j.msBake = std::chrono::duration<float, std::milli>(Clock::now() - t1).count();
    if (!ok || !sh->ok()) { j.err = "bake: " + (j.info.err.empty() ? std::string("failed") : j.info.err); return; }
    j.shell = std::move(sh);
}

struct BakeQueue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> q;
    bool running = false;
};
BakeQueue& Queue() {
    static auto* q = new BakeQueue();
    return *q;
}
void BakeLoop(BakeQueue* bq) {
    ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lk(bq->m);
            if (!bq->cv.wait_for(lk, std::chrono::seconds(5), [&] { return !bq->q.empty(); })) {
                bq->running = false;
                return;
            }
            job = std::move(bq->q.front());
            bq->q.pop_front();
        }
        if (!job) continue;
        if (job->abandoned.load(std::memory_order_acquire)) {
            job->shapes.clear();
            job->err = "abandoned";
        } else {
            try {
                RunJob(*job);
            } catch (...) {
                job->shell.reset();
                job->err = "the bake threw an exception";
            }
        }
        job->done.store(true, std::memory_order_release);
    }
}
bool Submit(const std::shared_ptr<Job>& job) {
    BakeQueue& bq = Queue();
    {
        std::lock_guard lk(bq.m);
        if (!bq.running) {
            try {
                std::thread(BakeLoop, &bq).detach();
            } catch (...) {
                return false;
            }
            bq.running = true;
        }
        bq.q.push_back(job);
    }
    bq.cv.notify_one();
    return true;
}

struct Gather {
    std::vector<RE::NiPointer<RE::BSGeometry>> shapes;
    std::size_t at = 0;
    int stage = 1;
    std::uint32_t bAt = 0, vAt = 0, pAt = 0, lAt = 0;
    std::shared_ptr<Job> job;
    std::uint64_t fp = 0;
    std::uint32_t frames = 0, listed = 0, skipped = 0;
    std::uint32_t changed = 0;
    std::size_t bytes = 0;
    double ms = 0.0, maxMs = 0.0;
    Clock::time_point started{};
};

struct Live {
    RE::NiSkinInstance* si = nullptr;
    RE::NiSkinData* sd = nullptr;
    RE::NiSkinPartition* sp = nullptr;
    RE::BSDismemberSkinInstance* dism = nullptr;
};
bool LiveOf(RE::BSGeometry* geo, Live& l) {
    if (!geo) return false;
    auto& g = geo->GetGeometryRuntimeData();
    l.si = g.skinInstance.get();
    if (!l.si) return false;
    l.sd = l.si->skinData.get();
    l.sp = l.si->skinPartition.get();
    if (!l.sd || !l.sp || !l.si->bones || l.sp->numPartitions == 0 || !l.sp->partitions.data()) return false;
    l.dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(l.si);
    return true;
}

bool HiddenUnder(RE::NiAVObject* o, RE::NiAVObject* top) {
    int guard = 0;
    for (auto* p = o; p && guard < 48; p = p->parent, ++guard) {
        if (p->GetAppCulled() || p->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return true;
        if (p == top) break;
    }
    return false;
}

const char* NameOf(RE::NiAVObject* o) {
    const char* n = o ? o->name.c_str() : nullptr;
    return n ? n : "";
}

const char* Header(RE::BSGeometry* geo, ShapeCopy& sc) {
    Live l;
    if (!LiveOf(geo, l)) return "it has no skin";
    const std::uint32_t nb = l.sd->GetBoneCount();
    if (nb == 0 || nb > kMaxPalette) return "its skin has no bones, or too many";
    auto* tri = geo->AsTriShape();
    const std::uint32_t shapeVerts = tri ? tri->GetTrishapeRuntimeData().vertexCount : 0;
    const std::uint32_t whole = shapeVerts ? shapeVerts : l.sp->vertexCount;
    const std::uint32_t np = l.sp->numPartitions;
    if (np > kMaxPartitions || whole > kMaxVerts) return "its partition or vertex count is not a mesh's";
    const auto* dismRd = l.dism ? &l.dism->GetRuntimeData() : nullptr;
    std::uint32_t hidden = 0;
    for (std::uint32_t pi = 0; pi < np; ++pi) {
        if (dismRd && dismRd->partitions && pi < std::uint32_t(dismRd->numPartitions) && !dismRd->partitions[pi].visible) { ++hidden; continue; }
        const auto& pt = l.sp->partitions[pi];
        const auto* rd = pt.buffData;
        if (!rd || !rd->rawVertexData || pt.vertices == 0 || pt.numBones > kMaxPalette) continue;
        const std::uint16_t* idx = pt.triList ? pt.triList : rd->rawIndexData;
        if (!idx) continue;
        ShapeCopy::Part part;
        part.index = pi;
        part.idxSeen = reinterpret_cast<std::uintptr_t>(idx);
        if (pt.triangles > 0) {
            part.tris = pt.triangles;
            part.indices = std::uint32_t(pt.triangles) * 3u;
        } else if (pt.strips > 0 && pt.stripLengths) {
            part.strips = pt.strips;
            std::vector<std::uint16_t> lens(pt.strips);
            if (!SafeCopy(lens.data(), pt.stripLengths, std::size_t(pt.strips) * 2)) continue;
            for (const std::uint16_t s : lens) part.indices += s;
        } else {
            continue;
        }
        if (part.indices == 0 || part.indices > kMaxIndices) continue;
        const auto raw = reinterpret_cast<std::uintptr_t>(rd->rawVertexData);
        std::uint32_t bi = 0;
        for (; bi < sc.blocks.size(); ++bi)
            if (sc.blocks[bi].rawSeen == raw) break;
        if (bi == sc.blocks.size()) {
            const RE::BSGraphics::VertexDesc vd = rd->vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_VERTEX) ? rd->vertexDesc : pt.vertexDesc;
            ShapeCopy::Block bl;
            if (!LayoutOf(vd, rd, pt.vertices, whole, bl.lay)) continue;
            bl.part = pi;
            bl.rawSeen = raw;
            sc.blocks.push_back(std::move(bl));
        }
        part.block = bi;
        sc.parts.push_back(std::move(part));
    }
    if (sc.parts.empty()) return hidden == np ? "all its partitions are hidden" : "it has no CPU-side vertex or index data";
    sc.nb = nb;
    sc.np = np;
    sc.whole = whole;
    sc.boneNames.resize(nb);
    sc.skinToBone.resize(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        if (auto* bn = l.si->bones[b]) sc.boneNames[b] = NameOf(bn);
        sc.skinToBone[b] = ToM34(l.sd->GetBoneDataSkinToBone(b));
        if (!sc.useLists && l.sd->GetBoneDataBoneVertData(b) && l.sd->GetBoneDataVerts(b) > 0) sc.useLists = true;
    }
    return nullptr;
}

struct GearItem {
    RE::NiPointer<RE::NiAVObject> node;
    hs::V3 c{}, half{};
    bool tried = false;
    bool box = false;
    bool bound = false;
};

bool RelTo(RE::NiAVObject* o, RE::NiAVObject* top, RE::NiTransform& out) {
    out = RE::NiTransform();
    if (o == top) return true;
    out = o->local;
    int guard = 0;
    for (auto* p = o->parent; p && guard < 48; p = p->parent, ++guard) {
        if (p == top) return true;
        out = p->local * out;
    }
    return false;
}

struct BoxAcc {
    hs::V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    std::uint32_t n = 0, unread = 0;
    void add(const hs::V3& p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        ++n;
    }
};

void AddGeometry(RE::BSGeometry* geo, RE::NiAVObject* node, BoxAcc& acc) {
    if (!geo || HiddenUnder(geo, node)) return;
    auto& g = geo->GetGeometryRuntimeData();
    const char* gn = geo->name.c_str();
    if ((gn && _strnicmp(gn, "Virtual", 7) == 0) || !g.shaderProperty) return;
    if (geo->AsDynamicTriShape()) { ++acc.unread; return; }
    auto* tri = geo->AsTriShape();
    const std::uint32_t shapeVerts = tri ? tri->GetTrishapeRuntimeData().vertexCount : 0;
    const std::uint8_t* raw = nullptr;
    Layout lay;
    RE::NiTransform rel;
    if (g.skinInstance) {
        Live l;
        if (!LiveOf(geo, l)) { ++acc.unread; return; }
        const auto& pt = l.sp->partitions[0];
        const auto* rd = pt.buffData;
        if (!rd || !rd->rawVertexData) { ++acc.unread; return; }
        const RE::BSGraphics::VertexDesc vd = rd->vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_VERTEX) ? rd->vertexDesc : pt.vertexDesc;
        if (!LayoutOf(vd, rd, pt.vertices, shapeVerts ? shapeVerts : l.sp->vertexCount, lay)) { ++acc.unread; return; }
        raw = rd->rawVertexData;

        bool placed = false;
        const std::uint32_t nb = std::min<std::uint32_t>(l.sd->GetBoneCount(), 64u);
        for (std::uint32_t b = 0; b < nb && !placed; ++b) {
            RE::NiTransform bt;
            if (auto* bn = l.si->bones[b]; bn && RelTo(bn, node, bt)) {
                rel = bt * l.sd->GetBoneDataSkinToBone(b);
                placed = true;
            }
        }
        if (!placed && !RelTo(geo, node, rel)) { ++acc.unread; return; }
    } else {
        const auto* rd = g.rendererData;
        if (!rd || !rd->rawVertexData || shapeVerts == 0) { ++acc.unread; return; }
        if (!LayoutOf(rd->vertexDesc, rd, shapeVerts, shapeVerts, lay)) { ++acc.unread; return; }
        raw = rd->rawVertexData;
        if (!RelTo(geo, node, rel)) { ++acc.unread; return; }
    }
    const hs::M34 m = ToM34(rel);
    if (!FiniteM(m)) { ++acc.unread; return; }
    const std::uint32_t step = std::max<std::uint32_t>(1u, lay.count / 4096u);
    for (std::uint32_t v = 0; v < lay.count; v += step) {
        std::uint8_t at[12];
        if (!SafeCopy(at, raw + std::size_t(v) * lay.stride, lay.posFloat ? 12 : 6)) { ++acc.unread; break; }
        const hs::V3 p = m.point(DecodePos(at, lay.posFloat));
        if (!hs::finite(p) || std::fabs(p.x) > 500.0f || std::fabs(p.y) > 500.0f || std::fabs(p.z) > 500.0f) continue;
        acc.add(p);
    }
}

void FindBox(GearItem& it, const std::string& what) {
    it.tried = true;
    it.box = it.bound = false;
    auto* node = it.node.get();
    if (!node) return;
    BoxAcc acc;
    RE::BSVisit::TraverseScenegraphGeometries(node, [&](RE::BSGeometry* geo) {
        AddGeometry(geo, node, acc);
        return RE::BSVisit::BSVisitControl::kContinue;
    });
    if (acc.n >= 3) {
        it.c = (acc.lo + acc.hi) * 0.5f;
        it.half = (acc.hi - acc.lo) * 0.5f;
        it.half = {std::max(it.half.x, 0.05f), std::max(it.half.y, 0.05f), std::max(it.half.z, 0.05f)};
        it.box = hs::finite(it.c) && hs::finite(it.half);
    }
    if (!it.box && acc.unread > 0) it.bound = true;
    static std::uint32_t lines = 0;
    if (lines >= 300) return;
    ++lines;
    if (it.box)
        spdlog::info("body shell: gear '{}' ({}): box {:.1f} x {:.1f} x {:.1f} units in its node's space, from {} vertices{}", NameOf(node), what,
                     it.half.x * 2.0f, it.half.y * 2.0f, it.half.z * 2.0f, acc.n,
                     acc.unread ? std::format(" ({} shapes without CPU-side vertices not counted)", acc.unread) : std::string());
    else if (it.bound)
        spdlog::info("body shell: gear '{}' ({}): no CPU-side vertices in its {} shapes: its bound as a small cube (radius {:.1f})", NameOf(node),
                     what, acc.unread, node->worldBound.radius);
    else
        spdlog::info("body shell: gear '{}' ({}): nothing drawn in it: no box", NameOf(node), what);
}

bool HasGeometry(RE::NiAVObject* o) {
    bool any = false;
    RE::BSVisit::TraverseScenegraphGeometries(o, [&](RE::BSGeometry* geo) {
        if (geo && geo->GetGeometryRuntimeData().shaderProperty && !geo->GetAppCulled()) {
            any = true;
            return RE::BSVisit::BSVisitControl::kStop;
        }
        return RE::BSVisit::BSVisitControl::kContinue;
    });
    return any;
}

bool IsAttachName(const char* n) {
    return n && (_strnicmp(n, "Weapon", 6) == 0 || _strnicmp(n, "QUIVER", 6) == 0 || _strnicmp(n, "SHIELD", 6) == 0);
}

}

struct Actor {
    RE::FormID id = 0;
    std::string label;

    RE::NiPointer<RE::NiAVObject> root;
    RE::NiPointer<RE::NiAVObject> bone[kBones], upper[2];
    hs::shoulder::SleeveFit sleeves[2];
    hs::V3 idleShoulder[2];
    bool wornRim = false;
    bool bonesFound = false;

    hs::shoulder::Turns arms, armsBaked, armsNext;
    bool restArms = false, armsDue = false, female = true;
    hs::M34 restSpine, restClav[2], restArm[2];
    std::chrono::milliseconds armsWait{0};
    Clock::time_point armsAt{}, armsOff{}, armsBake{}, armsUp{}, hookAt{};

    std::shared_ptr<const hs::TorsoShell> shell;
    std::uint64_t shellFp = 0;
    std::uint64_t failFp = 0;
    std::uint64_t fpWant = 0;
    std::uint32_t salt = 0;
    Clock::time_point fpAt{}, nextWatch{};
    bool menuOpen = false;
    bool shownChecked = false, fromHook = false;
    std::unique_ptr<Gather> gather;
    std::shared_ptr<Job> job;
    std::uint64_t jobFp = 0;
    std::uint32_t jobFrames = 0, jobListed = 0, jobSkipped = 0, jobChanged = 0;
    std::uint32_t retries = 0;

    bool stale = false;
    std::size_t jobBytes = 0;
    double jobMs = 0.0, jobMaxMs = 0.0;
    Clock::time_point jobAt{};
    std::uint32_t bakes = 0;

    GearItem slotGear[kGearSlotCount];
    std::vector<GearItem> extra;
    Clock::time_point nextScan{};

    ~Actor() {
        if (job) job->abandoned.store(true, std::memory_order_release);
    }
};

void ActorDeleter::operator()(Actor* a) const { delete a; }

namespace {
std::uint64_t Fingerprint(RE::Actor* actor, const Actor& a) {
    std::uint64_t h = 1469598103934665603ull;
    h = Mix(h, reinterpret_cast<std::uintptr_t>(a.root.get()));
    h = Mix(h, a.salt);

    h = Mix(h, Cfg().capeCollision ? hsp::cape::Stamp(a.id) : 0u);
    h = Mix(h, (Cfg().helmetHair && Cfg().helmetShell) ? 1u : 0u);
    h = Mix(h, Cfg().shoulderPads ? 1u : 0u);
    if (auto* base = actor->GetActorBase()) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &base->weight, 4);
        h = Mix(h, bits);
    }
    const auto& biped = actor->GetBiped(false);
    if (!biped) return h;
    for (int s = 0; s < int(RE::BIPED_OBJECT::kTotal); ++s) {
        if (IsGearSlot(s)) continue;
        const auto& bo = biped->objects[s];
        auto* part = bo.partClone.get();
        if (!part) continue;
        h = Mix(h, std::uint64_t(s) + 1);
        h = Mix(h, reinterpret_cast<std::uintptr_t>(part));
        h = Mix(h, bo.item ? bo.item->GetFormID() : 0u);
        h = Mix(h, reinterpret_cast<std::uintptr_t>(bo.addon));
        h = Mix(h, part->GetAppCulled() ? 0x9E37ull : 0x51ull);
    }
    return h ? h : 1;
}

void Fail(Actor& a, std::uint64_t fp, const std::string& why) {
    if (a.id == 0x14 && a.shell && a.shellFp == fp) {
        a.armsDue = false;
        spdlog::info("body shell: '{}' ({:08X}): the shell stays as it is: {}", a.label, a.id, why);
        return;
    }
    a.failFp = fp;
    a.shell.reset();
    a.shellFp = 0;
    spdlog::info("body shell: '{}' ({:08X}): no shell: {} (the body capsules alone until what is worn changes)", a.label, a.id, why);
}

void BeginGather(Actor& a, RE::Actor* actor) {
    auto g = std::make_unique<Gather>();
    g->fp = a.fpWant;
    g->started = Clock::now();
    g->job = std::make_shared<Job>();
    g->job->dropHeadgear = Cfg().helmetHair && Cfg().helmetShell;
    if (!Cfg().shoulderPads) g->job->opt.padCell = 0.0f;
    const auto& biped = actor->GetBiped(false);
    std::vector<RE::NiAVObject*> seen;
    if (biped) {
        for (int s = 0; s < int(RE::BIPED_OBJECT::kTotal); ++s) {
            if (IsGearSlot(s)) continue;
            auto* obj = biped->objects[s].partClone.get();
            using Slot = RE::BIPED_OBJECT;
            if (obj && !obj->GetAppCulled() && !g->job->wornRim &&
                (s == Slot::kBody || s == Slot::kModShoulder || s == Slot::kModNeck ||
                 s == Slot::kModChestPrimary || s == Slot::kModChestSecondary)) {
                const auto* item = biped->objects[s].item;
                g->job->wornRim = item && item != actor->GetSkin() && item->Is(RE::FormType::Armor);
            }
            if (!obj || std::find(seen.begin(), seen.end(), obj) != seen.end()) continue;
            seen.push_back(obj);
            RE::BSVisit::TraverseScenegraphGeometries(obj, [&](RE::BSGeometry* geo) {
                if (!geo) return RE::BSVisit::BSVisitControl::kContinue;
                ++g->listed;
                const char* gn = NameOf(geo);
                const char* why = nullptr;
                if (_strnicmp(gn, "Virtual", 7) == 0 || !geo->GetGeometryRuntimeData().shaderProperty) why = "it is a collision proxy (\"Virtual\" name or no shader)";
                else if (geo->AsDynamicTriShape()) why = "it is a FaceGen part or hair (dynamic shape)";
                else if (HiddenUnder(geo, obj)) why = "it is hidden";
                else if (!geo->GetGeometryRuntimeData().skinInstance) why = "it has no skin";

                else if (Cfg().capeCollision && hsp::cape::OwnsShape(a.id, static_cast<const RE::BSGeometry*>(geo)))
                    why = "Dynamic Cloaks simulates it (the hair lies on the moving cape)";
                else if (g->shapes.size() >= kMaxShapes) why = "too many shapes are worn";
                ShapeCopy sc;
                if (!why) {
                    sc.name = gn;
                    why = Header(geo, sc);
                }
                if (why) {
                    ++g->skipped;
                    LogLeftOut(gn, why);
                } else {
                    g->shapes.emplace_back(geo);
                    g->job->shapes.push_back(std::move(sc));
                }
                return RE::BSVisit::BSVisitControl::kContinue;
            });
        }
    }
    if (g->shapes.empty()) {
        if (a.id == 0x14 && !a.retries) {
            ++a.retries;
            a.fpAt = Clock::now();
            return;
        }
        Fail(a, g->fp, std::format("none of the {} worn shapes can be used", g->listed));
        return;
    }
    if (const Rest* rest = SkeletonRest(actor); rest && rest->ok) {
        for (int i = 0; i < kBones; ++i) g->job->bind[i] = rest->bind[i];
        g->job->bindFromSkeleton = true;
        if (a.id == 0x14 && rest->arms) {
            a.restSpine = rest->bind[kSpine2];
            for (int i = 0; i < 2; ++i) { a.restClav[i] = rest->clav[i]; a.restArm[i] = rest->arm[i]; }
            a.restArms = true;
            g->job->turns = a.armsNext;
            a.female = actor->GetActorBase() && actor->GetActorBase()->GetSex() == RE::SEX::kFemale;
        }
    }
    a.armsDue = false;
    if (auto* base = actor ? actor->GetActorBase() : nullptr) g->job->female = base->GetSex() == RE::SEX::kFemale;
    g->frames = 1;
    g->ms = g->maxMs = std::chrono::duration<double, std::milli>(Clock::now() - g->started).count();
    a.gather = std::move(g);
}

enum class Slice { More, Done, Restart };
Slice GatherSlice(Actor& a, bool first) {
    Gather& g = *a.gather;
    const auto t0 = Clock::now();
    const auto frameStart = first ? g.started : t0;
    const bool player = a.id == 0x14;
    const std::size_t cap = player ? kPlayerBudget : kFrameBudget;
    std::size_t budget = cap;
    bool stepped = first;
    auto spend = [&](std::size_t n, bool copied = true) {
        if (copied) g.bytes += n;
        budget = budget > n ? budget - n : 0;
    };
    auto drop = [&](const char* why) {
        ++g.skipped;
        LogLeftOut(g.job->shapes[g.at].name, why);
        g.job->shapes.erase(g.job->shapes.begin() + std::ptrdiff_t(g.at));
        g.shapes.erase(g.shapes.begin() + std::ptrdiff_t(g.at));
        g.stage = 1;
        g.bAt = g.vAt = g.pAt = g.lAt = 0;
    };

    auto changed = [&]() {
        if (a.retries < kMaxRetries) return true;
        ++g.changed;
        drop("it kept changing while it was read");
        return false;
    };
    while (budget > 0 && g.at < g.job->shapes.size() && g.at < g.shapes.size()) {
        if (player && stepped && (g.bytes > kMaxGatherBytes || Clock::now() - frameStart >= kPlayerSlice)) break;
        stepped = true;
        RE::BSGeometry* geo = g.shapes[g.at].get();
        ShapeCopy& sc = g.job->shapes[g.at];
        Live l;
        if (!LiveOf(geo, l) || l.sd->GetBoneCount() != sc.nb || l.sp->numPartitions != sc.np) {
            if (changed()) return Slice::Restart;
            continue;
        }
        if (g.stage == 1) {
            if (g.bAt >= sc.blocks.size()) { g.stage = 2; continue; }
            auto& bl = sc.blocks[g.bAt];
            const auto* rd = l.sp->partitions[bl.part].buffData;
            const std::uint8_t* raw = rd ? rd->rawVertexData : nullptr;
            if (!raw || reinterpret_cast<std::uintptr_t>(raw) != bl.rawSeen) {
                if (changed()) return Slice::Restart;
                continue;
            }
            if (g.vAt == 0) bl.bytes.reserve(std::size_t(bl.lay.count) * bl.lay.stride);
            if (player && budget < bl.lay.stride) break;
            const auto chunk = std::min(budget, kFrameBudget);
            const std::uint32_t n = std::min<std::uint32_t>(bl.lay.count - g.vAt, std::uint32_t(std::max<std::size_t>(1, chunk / bl.lay.stride)));
            const std::size_t had = bl.bytes.size(), more = std::size_t(n) * bl.lay.stride;
            bl.bytes.resize(had + more);
            if (!SafeCopy(bl.bytes.data() + had, raw + std::size_t(g.vAt) * bl.lay.stride, more)) { drop("its vertex data ends before its last vertex"); continue; }
            g.vAt += n;
            spend(std::size_t(n) * bl.lay.stride);
            if (g.vAt >= bl.lay.count) { ++g.bAt; g.vAt = 0; }
            continue;
        }
        if (g.stage == 2) {
            if (g.pAt >= sc.parts.size()) { g.stage = sc.useLists ? 3 : 4; continue; }
            auto& part = sc.parts[g.pAt];
            const std::size_t need = std::size_t(part.indices) * 2;
            if (need > budget && budget < cap) break;
            const auto& pt = l.sp->partitions[part.index];
            const std::uint16_t* idx = pt.triList ? pt.triList : (pt.buffData ? pt.buffData->rawIndexData : nullptr);
            const bool same = idx && reinterpret_cast<std::uintptr_t>(idx) == part.idxSeen &&
                              (part.tris ? pt.triangles == part.tris : (pt.strips == part.strips && pt.stripLengths != nullptr));
            if (!same || pt.numBones > kMaxPalette || part.indices > kMaxIndices) {
                if (changed()) return Slice::Restart;
                continue;
            }

            const std::size_t charge = need + std::size_t(pt.numBones) * 2 + (player ? std::size_t(part.strips) * 2 : 0);
            if (player && charge > budget && budget < cap) break;
            bool read = true;
            if (part.strips) {
                part.stripLen.resize(part.strips);
                read = SafeCopy(part.stripLen.data(), pt.stripLengths, std::size_t(part.strips) * 2);
                std::uint32_t sum = 0;
                for (const std::uint16_t s : part.stripLen) sum += s;
                if (read && sum != part.indices) {
                    if (changed()) return Slice::Restart;
                    continue;
                }
            }
            if (read) part.idx.resize(part.indices);
            read = read && SafeCopy(part.idx.data(), idx, need);
            if (read && pt.bones && pt.numBones) {
                part.palette.resize(pt.numBones);
                read = SafeCopy(part.palette.data(), pt.bones, std::size_t(pt.numBones) * 2);
            }
            if (!read) { drop("its triangle or bone list ends early"); continue; }
            spend(charge);
            ++g.pAt;
            continue;
        }
        if (g.stage == 3) {
            if (g.lAt >= sc.nb) { g.stage = 4; continue; }
            const auto* bvd = l.sd->GetBoneDataBoneVertData(g.lAt);
            const std::uint16_t cnt = l.sd->GetBoneDataVerts(g.lAt);
            if (bvd && cnt) {
                if (player && std::size_t(cnt) * sizeof(RE::NiSkinData::BoneVertData) > budget && budget < cap) break;
                ShapeCopy::BoneList bl;
                bl.bone = std::uint16_t(g.lAt);
                bl.v.resize(cnt);
                if (!SafeCopy(bl.v.data(), bvd, std::size_t(cnt) * sizeof(RE::NiSkinData::BoneVertData))) { drop("its skin weight list ends early"); continue; }
                sc.lists.push_back(std::move(bl));
                spend(std::size_t(cnt) * sizeof(RE::NiSkinData::BoneVertData));
            } else {
                spend(16, false);
            }
            ++g.lAt;
            continue;
        }
        g.stage = 1;
        g.bAt = g.vAt = g.pAt = g.lAt = 0;
        ++g.at;
    }
    if (!first) ++g.frames;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    g.ms += ms;
    g.maxMs = std::max(g.maxMs, first ? g.ms : ms);
    return g.at >= g.job->shapes.size() ? Slice::Done : Slice::More;
}

void SubmitGather(Actor& a) {
    auto g = std::move(a.gather);
    a.gather.reset();
    if (g->job->shapes.empty()) {
        Fail(a, g->fp, std::format("none of the {} worn shapes can be read", g->listed));
        return;
    }
    if (!Submit(g->job)) {
        Fail(a, g->fp, "the bake thread could not be started");
        return;
    }
    a.job = g->job;
    a.jobFp = g->fp;
    a.jobFrames = g->frames;
    a.jobListed = g->listed;
    a.jobSkipped = g->skipped;
    a.jobChanged = g->changed;
    a.jobBytes = g->bytes;
    a.jobMs = g->ms;
    a.jobMaxMs = g->maxMs;
    a.jobAt = g->started;
}

void FinishJob(Actor& a) {
    auto job = std::move(a.job);
    a.job.reset();
    for (const auto& [shape, why] : job->leftOut) LogLeftOut(shape, why);
    const bool current = a.jobFp == a.fpWant;
    const double total = std::chrono::duration<double>(Clock::now() - a.jobAt).count();
    if (!job->shell) {
        if (current) Fail(a, a.jobFp, job->err.empty() ? std::string("the bake gave nothing") : job->err);
        else spdlog::info("body shell: '{}' ({:08X}): the bake of the last outfit gave nothing ({}); what is worn now is read next", a.label, a.id, job->err);
        return;
    }
    const auto& in = job->info;
    ++a.bakes;
    if (a.id == 0x14 && job->shapesUsed)
        spdlog::info("body shell: player shapes [{}], {} extra upper sleeve triangles", job->coveredShapes, job->sleeveTris);
    spdlog::info("body shell: '{}' ({:08X}): bake {} {}: {} shapes used, {} left out ({} seen); {} triangles ({} more are arms, {} unreadable), "
                 "{} inside the table; table {} rows x {} = {:.0f} kB, {} cells with a surface ({} closed gaps), largest radius {:.1f}; rest pose "
                 "from {}; gather {} frames, {:.2f} ms in all, {:.3f} ms in the longest frame, {:.0f} kB copied; triangles made in {:.1f} ms and "
                 "baked in {:.1f} ms on the bake thread; {:.2f} s from the start of the gather to the shell{}",
                 a.label, a.id, a.bakes, current ? "installed" : "dropped (what is worn changed meanwhile)", job->shapesUsed,
                 a.jobSkipped + std::uint32_t(job->leftOut.size()), a.jobListed, job->tris, job->armTris, job->badTris, in.bodyTris, in.rows, in.az,
                 double(in.bytes) / 1024.0, in.covered, in.filled, in.maxR, job->bindFromSkeleton ? "the skeleton model" : "the worn shapes' skins",
                 a.jobFrames, a.jobMs, a.jobMaxMs, double(a.jobBytes) / 1024.0, job->msPrep, job->msBake, total,
                 a.jobChanged ? std::format("; INCOMPLETE: {} shapes kept changing while they were read ({} tries) and are not in it", a.jobChanged,
                                            kMaxRetries + 1)
                              : std::string());

    if (job->posedTris || job->standOff)
        spdlog::info("body shell: '{}' ({:08X}): bake {}: shoulders as the game draws them in the {} idle: {} triangles weighted to a clavicle or an arm "
                     "moved from the rest pose (a vertex at most {:.1f} units), {} shoulder pieces standing more than {:.1f} units over the shoulder "
                     "joint left out of the table (kept in the pad field)",
                     a.label, a.id, a.bakes, job->female ? "female" : "male", job->posedTris, job->posedMax, job->standOff, kStandAbove);

    spdlog::info("body shell: '{}' ({:08X}): bake {}: the table rides on the upper spine up to {:.1f} units over the neck bone (a collar's top), "
                 "on the head from {:.1f} over it (the head bone: {:.1f})", a.label, a.id, a.bakes, job->shell->chestTop() - job->bind[kNeck].m[2][3],
                 job->shell->headNode() - job->bind[kNeck].m[2][3], job->bind[kHead].m[2][3] - job->bind[kNeck].m[2][3]);

    spdlog::info("body shell: '{}' ({:08X}): bake {}: lid over {} columns ({} surface samples, ball {:.2f}) in {:.1f} ms", a.label, a.id, a.bakes,
                 in.lidCols, in.lidSamples, job->opt.lidBall, in.msLid);
    spdlog::info("body shell: '{}' ({:08X}): bake {}: lowered {} thin cells and {} lid columns in {:.1f} ms",
                 a.label, a.id, a.bakes, in.thinCells, in.thinCols, in.msThin);

    spdlog::info("body shell: '{}' ({:08X}): bake {}: pad field over the shoulders from {} triangles, {} blocks of cells {:.2f} ({:.0f} kB) in {:.1f} ms",
                 a.label, a.id, a.bakes, in.padTris, in.padBlocks, job->opt.padCell, double(in.padBytes) / 1024.0, in.msPad);
    if (!current) return;
    a.shell = std::move(job->shell);
    a.wornRim = job->wornRim && a.shell && a.shell->hasPads();
    if (a.id == 0x14) spdlog::info("body shell: player collar and shoulder clearance {}", a.wornRim);
    for (int i = 0; i < 2; ++i) {
        a.sleeves[i] = job->sleeves[i];
        a.idleShoulder[i] = job->idleShoulder[i];
    }
    a.shellFp = a.jobFp;
    a.failFp = 0;
    if (a.id == 0x14 && (job->turns.on || a.armsBaked.on))
        spdlog::info("body shell: player shoulders baked {}", job->turns.on ? "as the scene holds them" : "in the idle again");
    a.armsBaked = job->turns;
}

void CancelPending(Actor& a) {
    if (!a.job) return;
    auto obsolete = std::move(a.job);
    a.jobFp = 0;
    obsolete->abandoned.store(true, std::memory_order_release);
    auto& q = Queue();
    std::lock_guard lk(q.m);
    auto it = std::find(q.q.begin(), q.q.end(), obsolete);
    if (it != q.q.end()) q.q.erase(it);
}

void Observe(Actor& a, std::uint64_t fp, Clock::time_point now) {
    if (fp == a.fpWant) return;
    if (a.id == 0x14) {
        CancelPending(a);
        a.failFp = 0;
    }
    a.fpWant = fp;
    a.fpAt = now;
    a.retries = 0;
    a.gather.reset();
}

bool HasCurrent(const Actor& a) {
    return a.shell && (a.id != 0x14 || (!a.stale && a.shownChecked && a.shellFp == a.fpWant));
}

void NewRoot(Actor& a, RE::NiAVObject* root) {
    if (a.id == 0x14) {
        CancelPending(a);
        a.arms.on = a.armsBaked.on = a.armsNext.on = a.armsDue = a.restArms = false;
        a.shell.reset();
        a.shellFp = a.failFp = a.fpWant = 0;
        a.wornRim = false;
        a.shownChecked = false;
    }
    a.root.reset(root);
    for (int i = 0; i < 2; ++i) {
        a.upper[i].reset(root ? root->GetObjectByName(RE::BSFixedString(kUpperArms[i])) : nullptr);
    }
    a.bonesFound = root != nullptr;
    for (int i = 0; i < kBones; ++i) {
        a.bone[i].reset(root ? root->GetObjectByName(RE::BSFixedString(kAxis[i])) : nullptr);
        if (!a.bone[i]) {
            if (root) spdlog::info("body shell: '{}' ({:08X}): the skeleton has no '{}': no shell on this 3D", a.label, a.id, kAxis[i]);
            a.bonesFound = false;
        }
    }
    a.gather.reset();
    for (auto& it : a.slotGear) it = GearItem{};
    a.extra.clear();
    a.nextScan = {};
    a.nextWatch = {};
}

bool IsSlotGear(const Actor& a, const RE::NiAVObject* o) {
    for (const auto& it : a.slotGear)
        if (it.node.get() == o) return true;
    return false;
}

bool HoldsSlotGear(const Actor& a, const RE::NiAVObject* o) {
    for (const auto& it : a.slotGear) {
        int up = 0;
        for (const RE::NiAVObject* n = it.node.get(); n && up < 16; n = n->parent, ++up)
            if (n == o) return true;
    }
    return false;
}

void ScanExtra(const Actor& a, RE::NiAVObject* o, int depth, std::uint32_t& visited, std::vector<RE::NiAVObject*>& found) {
    if (!o || depth > 32 || visited > 6000 || found.size() >= kMaxExtraGear) return;
    ++visited;
    auto* node = o->AsNode();
    if (!node || IsSlotGear(a, node)) return;
    const char* nm = NameOf(node);
    if (_strnicmp(nm, "IED ", 4) == 0 && HasGeometry(node) && !HoldsSlotGear(a, node)) {
        found.push_back(node);
        return;
    }
    const bool attach = IsAttachName(nm);
    for (auto& ch : node->GetChildren()) {
        auto* c = ch.get();
        auto* cn = c ? c->AsNode() : nullptr;
        if (!cn) continue;
        if (attach && !IsSlotGear(a, cn) && !IsAttachName(NameOf(cn)) && HasGeometry(cn) && !HoldsSlotGear(a, cn)) {
            if (found.size() < kMaxExtraGear) found.push_back(cn);
            continue;
        }
        ScanExtra(a, cn, depth + 1, visited, found);
    }
}

constexpr float kArmsOff = 25.0f, kClavOff = 9.0f;
constexpr auto kArmsHold = std::chrono::milliseconds(700), kArmsEvery = std::chrono::milliseconds(2500), kArmsLongest = std::chrono::milliseconds(20000), kSceneOver = std::chrono::milliseconds(1500);
void WatchArms(Actor& a, const hs::M34& spine, Clock::time_point now) {
    if (a.id != 0x14 || !a.restArms || a.menuOpen) return;
    const bool scene = now - a.hookAt < kSceneOver;
    if (!scene) {
        a.arms.on = a.armsNext.on = false;
        a.armsWait = kArmsEvery;
        if (a.armsBaked.on && !a.job && !a.gather) a.armsDue = true;
        return;
    }

    const hs::V3 front{spine.m[0][1], spine.m[1][1], spine.m[2][1]};
    if (front.z < (a.armsBaked.on ? -0.75f : -0.6f) * hs::len(front)) {
        a.arms.on = false;
        if (!a.armsBaked.on || a.job || a.gather || a.armsDue || now - a.armsUp < kArmsHold || now - a.armsBake < a.armsWait) return;
        a.armsNext.on = false;
        a.armsWait = std::min(2 * a.armsWait, kArmsLongest);
        a.armsBake = now;
        a.armsDue = true;
        return;
    }
    a.armsUp = now;
    hs::shoulder::Turns t;
    for (int i = 0; i < 2; ++i) {
        auto* arm = a.upper[i].get();
        if (!arm || !arm->parent) return;
        const auto A = ToM34(arm->world), C = ToM34(arm->parent->world);
        if (!FiniteM(A) || !FiniteM(C)) return;
        t.clav[i] = hs::shoulder::TurnOf(a.restSpine, a.restClav[i], spine, C);
        t.arm[i] = hs::shoulder::TurnOf(a.restSpine, a.restArm[i], spine, A);
    }
    const float dt = std::chrono::duration<float>(now - a.armsAt).count();
    a.armsAt = now;
    if (!a.arms.on || dt > 0.5f) {
        a.arms = t;
        a.arms.on = true;
        a.armsOff = now;
        return;
    }
    bool off = false;
    const auto& id = a.female ? hs::shoulder::kIdleFemale : hs::shoulder::kIdleMale;
    for (int i = 0; i < 2; ++i) {
        a.arms.clav[i] = hs::shoulder::Blend(a.arms.clav[i], t.clav[i], std::clamp(dt, 0.0f, 0.2f));
        a.arms.arm[i] = hs::shoulder::Blend(a.arms.arm[i], t.arm[i], std::clamp(dt, 0.0f, 0.2f));
        const auto c = a.armsBaked.on ? a.armsBaked.clav[i] : hs::shoulder::FromQuat(id.clav[i]);
        const auto u = a.armsBaked.on ? a.armsBaked.arm[i] : hs::shoulder::FromQuat(id.arm[i]);
        off = off || hs::shoulder::AngleBetween(c, a.arms.clav[i]) > kClavOff || hs::shoulder::AngleBetween(u, a.arms.arm[i]) > kArmsOff;
    }
    if (!off) a.armsOff = now;
    if (a.job || a.gather || a.armsDue || now - a.armsOff < kArmsHold || now - a.armsBake < a.armsWait) return;
    a.armsWait = now - a.armsBake > 2 * kArmsLongest ? kArmsEvery : std::min(2 * a.armsWait, kArmsLongest);
    a.armsNext = a.arms;
    a.armsBake = now;
    a.armsDue = true;
}

bool MaintainGear(Actor& a, RE::Actor* actor, bool safe, Clock::time_point now) {
    bool wait = false;
    const auto& biped = actor->GetBiped(false);
    for (std::size_t k = 0; k < kGearSlotCount; ++k) {
        auto* node = biped ? biped->objects[kGearSlots[k]].partClone.get() : nullptr;
        GearItem& it = a.slotGear[k];
        if (node != it.node.get()) {
            it = GearItem{};
            it.node.reset(node);
        }
        if (!node || it.tried) continue;
        if (safe) FindBox(it, std::format("biped object {}", int(kGearSlots[k])));
        else wait = true;
    }
    if (now >= a.nextScan) {
        if (!safe) return true;
        a.nextScan = now + kScanEvery;
        std::vector<RE::NiAVObject*> found;
        std::uint32_t visited = 0;
        ScanExtra(a, a.root.get(), 0, visited, found);

        std::vector<GearItem> next;
        next.reserve(found.size());
        for (auto* n : found) {
            auto old = std::find_if(a.extra.begin(), a.extra.end(), [&](const GearItem& it) { return it.node.get() == n; });
            if (old != a.extra.end()) {
                next.push_back(std::move(*old));
            } else {
                GearItem it;
                it.node.reset(n);
                FindBox(it, std::format("on the node '{}'", NameOf(n->parent)));
                next.push_back(std::move(it));
            }
        }
        a.extra = std::move(next);
    }
    return wait;
}

}

bool Maintain(ActorPtr& ap, RE::Actor* actor, bool on, bool safe, bool shown, const std::string& label) {
    if (!on || !actor) {
        if (!ap) return false;
        if (!safe) {
            ap->stale = true;
            return true;
        }
        spdlog::info("body shell: '{}' ({:08X}): off: the shell and the gear boxes are dropped", ap->label, ap->id);
        ap.reset();
        return false;
    }
    const auto now = Clock::now();
    if (!ap) {
        ap.reset(new Actor());
        ap->id = actor->GetFormID();
        ap->label = label;
        ap->fpAt = now;
    }
    Actor& a = *ap;
    const bool player = a.id == 0x14;
    const bool ready = a.job && a.job->done.load(std::memory_order_acquire);
    if (!player && ready) FinishJob(a);
    const auto debounce = !player || a.retries ? kDebounce : (shown ? kPlayerDebounce : kHiddenDebounce);
    if (player) {
        if (!shown) a.shownChecked = false;
        else if (!a.shownChecked && a.bonesFound) a.nextWatch = {};
        if (!safe) a.fromHook = true;
    }

    auto* root = actor->Get3D(false);
    if (root != a.root.get()) a.stale = true;

    if (!shown && !player) {
        if (!a.gather) return false;
        if (!safe) return true;
        a.gather.reset();
        return false;
    }

    if (!safe) {
        a.hookAt = now;
        const bool changed = (a.fpWant != a.shellFp && a.fpWant != a.failFp) || a.armsDue;
        if (!shown && !a.gather && !a.job) return false;
        return (player && ready) || a.stale || a.gather || now >= a.nextWatch || (shown && now >= a.nextScan) ||
               (changed && !a.job && now - a.fpAt >= debounce);
    }

    const bool fromHook = a.fromHook;
    a.fromHook = false;
    if (a.stale) {
        if (player || root != a.root.get()) NewRoot(a, root);
        a.stale = false;
    }
    if (!root || !a.bonesFound) {
        a.nextWatch = a.nextScan = now + kWatchEvery;
        return false;
    }

    const bool due = !a.job && !a.gather && ((a.fpWant != a.shellFp && a.fpWant != a.failFp) || a.armsDue) && now - a.fpAt >= debounce;
    const bool watch = now >= a.nextWatch || (player && (ready || due));
    if (watch || a.gather) {
        if (watch) {
            auto* ui = RE::UI::GetSingleton();
            const bool menu = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
            if (a.menuOpen && !menu) ++a.salt;
            a.menuOpen = menu;
        }
        Observe(a, Fingerprint(actor, a), now);
        if (player) a.shownChecked = shown;
        if (watch) {
            const bool changed = a.fpWant != a.shellFp && a.fpWant != a.failFp;
            const auto interval = player ? (shown && !fromHook ? kPlayerWatch : kWatchEvery)
                                         : (changed && !a.job ? kWatchSoon : kWatchEvery);
            a.nextWatch = now + interval;
        }
    }
    if (player && ready && a.job) FinishJob(a);

    const bool changed = (a.fpWant != a.shellFp && a.fpWant != a.failFp) || a.armsDue;
    try {
        const bool first = player && !a.gather && changed && !a.job && now - a.fpAt >= debounce;
        if (first) BeginGather(a, actor);
        if (a.gather) {
            const Slice r = GatherSlice(a, first);
            if (a.gather->bytes > kMaxGatherBytes && (player || r == Slice::More)) {
                const auto fp = a.gather->fp;
                a.gather.reset();
                Fail(a, fp, "what is worn is too large to copy");
            } else if (r == Slice::Done) {
                if (player) Observe(a, Fingerprint(actor, a), now);
                if (a.gather) SubmitGather(a);
            } else if (r == Slice::Restart) {
                ++a.retries;
                a.gather.reset();
                a.fpAt = now;
                spdlog::info("body shell: '{}' ({:08X}): a worn shape changed while it was read: read again (retry {} of {})", a.label, a.id,
                             a.retries, kMaxRetries);
            }
        } else if (!player && changed && !a.job && now - a.fpAt >= kDebounce) {
            BeginGather(a, actor);
        }
    } catch (...) {
        const std::uint64_t fp = a.gather ? a.gather->fp : a.fpWant;
        a.gather.reset();
        Fail(a, fp, "reading what is worn threw an exception");
    }
    if (shown) MaintainGear(a, actor, true, now);
    return false;
}

std::shared_ptr<const hs::TorsoShell> Current(const Actor& a) { return HasCurrent(a) ? a.shell : nullptr; }

const char* StateName(const Actor& a) {
    const bool current = HasCurrent(a);
    if (a.gather) return current ? "baked, gathering again" : "gathering";
    if (a.job) return current ? "baked, baking again" : "baking";
    return current ? "baked" : (a.failFp ? "none (unreadable)" : "none yet");
}

bool FillPose(Actor& a, hs::M34* bones, hs::GearBox* gear, std::uint32_t& gearCount, hs::Capsule (&sleeves)[4], hs::shoulder::Follow& shoulders) {
    gearCount = 0;
    if (a.stale || !a.root || !a.bonesFound) return false;
    bool ok = true;
    for (int i = 0; i < kBones; ++i) {
        auto* b = a.bone[i].get();
        if (!b) { ok = false; break; }
        bones[i] = ToM34(b->world);
        ok = ok && FiniteM(bones[i]);
    }
    if (!ok) return false;
    WatchArms(a, bones[kSpine2], Clock::now());

    if (HasCurrent(a)) {
        unsigned n = 0;
        shoulders.wornRim = a.wornRim;
        hs::V3 live[2]{}, idle[2]{};
        unsigned mask = 0;
        for (int i = 0; i < 2; ++i) {
            if (auto* b = a.upper[i].get(); b && b->parent) {
                const auto bone = ToM34(b->world);
                if (!FiniteM(bone)) continue;
                live[i] = bone.point({});
                idle[i] = bones[kSpine2].point(a.idleShoulder[i]);
                const auto count = a.sleeves[i].append(bone, sleeves + n);

                if (count || (a.wornRim && hs::dot(a.idleShoulder[i], a.idleShoulder[i]) > 1.0f))
                    mask |= 1u << i;
                n += count;
            }
        }
        if (mask == 3) shoulders.set(idle, live, bones[kNeck].point({}) - bones[kSpine2].point({}));
    }
    const hs::V3 at{bones[kSpine2].m[0][3], bones[kSpine2].m[1][3], bones[kSpine2].m[2][3]};
    const float cap = std::max(Cfg().gearColliderSize, 0.5f);

    struct Cand {
        hs::GearBox b;
        float size = 0.0f;
    };
    Cand cand[kGearSlotCount + kMaxExtraGear];
    std::uint32_t n = 0;
    auto add = [&](const GearItem& it) {
        auto* node = it.node.get();
        if (!node || !(it.box || it.bound) || n >= std::size(cand)) return;
        if (!node->parent || node->GetAppCulled() || node->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return;
        hs::GearBox b;
        if (it.box) {
            const auto& w = node->world;
            const float s = std::isfinite(w.scale) && w.scale > 1e-3f ? w.scale : 1.0f;
            b.c = ToM34(w).point(it.c);
            for (int k = 0; k < 3; ++k) {
                const hs::V3 ax{w.rotate.entry[0][k], w.rotate.entry[1][k], w.rotate.entry[2][k]};
                const float l = hs::len(ax);
                if (!(l > 1e-6f) || !std::isfinite(l)) return;
                b.ax[k] = ax * (1.0f / l);
            }
            b.half = it.half * s;
        } else {
            const auto& wb = node->worldBound;
            if (!(wb.radius > 0.5f) || !std::isfinite(wb.radius)) return;
            const float h = std::min(wb.radius * 0.5f, cap);
            b.c = {wb.center.x, wb.center.y, wb.center.z};
            b.ax[0] = {1.0f, 0.0f, 0.0f};
            b.ax[1] = {0.0f, 1.0f, 0.0f};
            b.ax[2] = {0.0f, 0.0f, 1.0f};
            b.half = {h, h, h};
        }
        if (!hs::finite(b.c) || !hs::finite(b.half)) return;
        const hs::V3 d = b.c - at;
        if (!(hs::dot(d, d) <= kGearReach * kGearReach)) return;
        cand[n].b = b;
        cand[n].size = b.half.x * b.half.y * b.half.z;
        ++n;
    };
    for (const auto& it : a.slotGear) add(it);
    for (const auto& it : a.extra) add(it);

    const std::uint32_t take = std::min<std::uint32_t>(n, hs::kMaxGearBoxes);
    for (std::uint32_t i = 0; i < take; ++i) {
        std::uint32_t best = i;
        for (std::uint32_t k = i + 1; k < n; ++k)
            if (cand[k].size > cand[best].size) best = k;
        if (best != i) std::swap(cand[i], cand[best]);
        gear[i] = cand[i].b;
    }
    gearCount = take;
    return true;
}

}
