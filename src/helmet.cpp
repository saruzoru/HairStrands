// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "helmet.h"
#include "helmet_shell.h"
#include "ear_tables.h"
#include "headgear_words.h"
#include "kept_pieces.h"

#include <d3d11.h>

#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace hsp::helmet {
namespace {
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
    m.m[0][3] = t.translate.x;
    m.m[1][3] = t.translate.y;
    m.m[2][3] = t.translate.z;
    return m;
}

hs::M34 InvertRigid(const hs::M34& m) {
    hs::M3 inv;
    if (!hs::invertLinear(m, inv)) return hs::M34{};
    hs::M34 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out.m[r][c] = inv.m[r][c];
        const hs::V3 tr{m.m[0][3], m.m[1][3], m.m[2][3]};
        const hs::V3 nt = inv.mul(tr) * -1.0f;
        out.m[0][3] = nt.x;
        out.m[1][3] = nt.y;
        out.m[2][3] = nt.z;
    }
    return out;
}

inline hs::V3 Cross(const hs::V3& a, const hs::V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

const char* ActorName(RE::Actor* a) {
    if (!a) return "(actor gone)";
    const char* n = a->GetName();
    return n ? n : "";
}

using Slot = RE::BGSBipedObjectForm::BipedObjectSlot;
constexpr std::uint32_t kHeadSlotMask = static_cast<std::uint32_t>(Slot::kHead) | static_cast<std::uint32_t>(Slot::kHair) |
                                        static_cast<std::uint32_t>(Slot::kLongHair) | static_cast<std::uint32_t>(Slot::kCirclet);

std::mutex g_dirtyMutex;
std::unordered_map<RE::FormID, std::uint32_t> g_equipEpochs;
std::atomic<std::uint32_t> g_globalEpoch{1};
std::atomic<std::uint32_t> g_playerHeadSerial{0};
bool g_registered = false;

class EquipSink : public RE::BSTEventSink<RE::TESEquipEvent> {
public:
    RE::BSEventNotifyControl ProcessEvent(const RE::TESEquipEvent* ev,
                                          RE::BSTEventSource<RE::TESEquipEvent>*) override {
        if (!ev || !ev->actor) return RE::BSEventNotifyControl::kContinue;
        std::uint32_t slots = 0;
        if (ev->baseObject) {
            auto* form = RE::TESForm::LookupByID(ev->baseObject);
            if (!form || form->IsNot(RE::FormType::Armor)) return RE::BSEventNotifyControl::kContinue;
            if (auto* armo = form->As<RE::TESObjectARMO>()) {
                slots = armo->GetSlotMask().underlying();
                for (auto* arma : armo->armorAddons)
                    if (arma) slots |= arma->GetSlotMask().underlying();
            }
        }
        const RE::FormID id = ev->actor->GetFormID();
        {
            std::lock_guard lock(g_dirtyMutex);
            ++g_equipEpochs[id];
        }

        if (id == 0x14 && (slots & kHeadSlotMask) != 0) g_playerHeadSerial.fetch_add(1, std::memory_order_relaxed);
        return RE::BSEventNotifyControl::kContinue;
    }
};
EquipSink g_equipSink;

std::uint32_t GetEquipEpoch(RE::FormID id) {
    std::lock_guard lock(g_dirtyMutex);
    auto it = g_equipEpochs.find(id);
    return it != g_equipEpochs.end() ? it->second : 0u;
}

struct Worn {
    RE::Actor* actor = nullptr;
    std::uint32_t epoch = 0;
    std::chrono::steady_clock::time_point read{}, changed{};
    std::array<RE::TESObjectARMO*, 5> item{};
};
std::mutex g_wornMutex;
std::unordered_map<RE::FormID, Worn> g_worn;

enum class HeadgearKind { None, Open, Closed };

struct HeadgearInfo {
    HeadgearKind kind = HeadgearKind::None;
    int shelterClass = 0;
    bool isHood = false;
    bool hasBodySlot = false;
    bool isExplicitHelmet = false;
    std::uint32_t hairItemMask = 0;
    std::vector<RE::TESObjectARMO*> armors;
    std::uint64_t sig = 0;
};

void InspectArmorMetadata(RE::TESObjectARMO* armor, RE::TESRace* race, bool hasBodySlot, bool& outIsHood,
                          bool& outExplicitHelmet) {
    headgear::ItemFacts f;
    std::uint32_t mask = armor->GetSlotMask().underlying();
    for (auto* arma : armor->armorAddons) {
        if (!arma || (race && !arma->IsValidRace(race))) continue;
        mask |= arma->GetSlotMask().underlying();
        if (!race) continue;
        for (int sex = 0; sex < RE::SEXES::kTotal; ++sex)
            if (const char* m = arma->bipedModels[sex].GetModel(); m && *m) f.models.emplace_back(m);
    }
    f.body = hasBodySlot;
    f.clothing = armor->IsClothing();
    f.hair = (mask & static_cast<std::uint32_t>(Slot::kHair)) != 0;
    f.longHair = (mask & static_cast<std::uint32_t>(Slot::kLongHair)) != 0;
    if (const char* n = armor->GetFullName(); n) f.name = n;
    if (const char* e = armor->GetFormEditorID(); e) f.editorID = e;
    const headgear::ItemKind k = headgear::ClassifyItem(f);
    if (k.hood) outIsHood = true;
    if (k.explicitHelmet) outExplicitHelmet = true;
}

HeadgearInfo InspectHeadgear(RE::Actor* actor, const Config* cfg) {
    HeadgearInfo info;
    if (!actor) return info;
    auto* race = actor->GetRace();
    static constexpr Slot kInspectSlots[4] = {Slot::kHead, Slot::kHair, Slot::kLongHair, Slot::kCirclet};
    std::vector<RE::TESObjectARMO*> worn;
    RE::TESObjectARMO* hairItem = nullptr;
    for (Slot s : kInspectSlots) {
        if (auto* a = hsp::helmet::WornArmor(actor, s)) {
            if (s == Slot::kHair) hairItem = a;
            if (std::find(worn.begin(), worn.end(), a) == worn.end()) worn.push_back(a);
        }
    }
    if (worn.empty()) return info;

    std::uint32_t combinedMask = 0;
    for (auto* a : worn) {
        std::uint32_t mask = a->GetSlotMask().underlying();
        for (auto* arma : a->armorAddons) {
            if (!arma) continue;
            if (!race || arma->IsValidRace(race)) mask |= arma->GetSlotMask().underlying();
        }
        combinedMask |= mask;
        if (a == hairItem) info.hairItemMask = mask;
    }

    const bool hasHead = (combinedMask & static_cast<std::uint32_t>(Slot::kHead)) != 0;
    const bool hasHair = (combinedMask & (static_cast<std::uint32_t>(Slot::kHair) |
                                          static_cast<std::uint32_t>(Slot::kLongHair))) != 0;
    const bool hasBody = (combinedMask & static_cast<std::uint32_t>(Slot::kBody)) != 0;

    bool isHood = hasBody;
    bool isExplicitHelmet = false;
    for (auto* a : worn) InspectArmorMetadata(a, race, hasBody, isHood, isExplicitHelmet);

    if (hasHead) {
        info.kind = HeadgearKind::Closed;
        info.shelterClass = 2;
        info.isHood = isHood;
        info.hasBodySlot = hasBody;
        info.isExplicitHelmet = isExplicitHelmet && !hasBody;
        return info;
    }
    if (!hasHair) {
        info.kind = HeadgearKind::None;
        info.shelterClass = 0;
        return info;
    }

    info.isHood = isHood;
    info.hasBodySlot = hasBody;
    info.isExplicitHelmet = isExplicitHelmet && !hasBody;
    info.shelterClass = isHood ? 2 : 1;
    if (cfg && isHood && cfg->helmetHoodMode == 0) {
        info.kind = HeadgearKind::Closed;
        return info;
    }

    info.kind = HeadgearKind::Open;
    info.armors = std::move(worn);
    std::sort(info.armors.begin(), info.armors.end(), [](auto* x, auto* y) { return x->GetFormID() < y->GetFormID(); });
    std::uint64_t h = 14695981039346656037ull;
    for (auto* a : info.armors) {
        h ^= std::uint64_t(a->GetFormID());
        h *= 1099511628211ull;
    }
    h ^= (isHood ? 1ull : 0ull) | (hasBody ? 2ull : 0ull);
    info.sig = h;
    return info;
}

constexpr RE::BIPED_OBJECT kHeadgearBipedSlots[5] = {
    RE::BIPED_OBJECT::kHead, RE::BIPED_OBJECT::kHair, RE::BIPED_OBJECT::kLongHair,
    RE::BIPED_OBJECT::kCirclet, RE::BIPED_OBJECT::kBody,
};

bool IsWornHeadgear(const HeadgearInfo& info, const RE::TESForm* item) {
    for (auto* a : info.armors)
        if (item == a) return true;
    return false;
}

bool PartHasVisibleGeometry(RE::NiAVObject* part) {
    bool any = false;
    RE::BSVisit::TraverseScenegraphGeometries(part, [&](RE::BSGeometry* g) {
        if (!g || g->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;

        int d = 0;
        for (RE::NiAVObject* p = (g == part ? nullptr : g->parent); p && p != part && d < 64; p = p->parent, ++d) {
            if (p->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
        }
        const char* gn = g->name.c_str();
        if ((gn && _strnicmp(gn, "Virtual", 7) == 0) || !g->GetGeometryRuntimeData().shaderProperty)
            return RE::BSVisit::BSVisitControl::kContinue;
        any = true;
        return RE::BSVisit::BSVisitControl::kStop;
    });
    return any;
}

bool PartDrawn(RE::Actor* actor, RE::NiAVObject* part, bool checkAncestors = false) {
    if (!part || part->GetAppCulled()) return false;
    RE::NiAVObject* r3 = actor->Get3D(false);
    RE::NiAVObject* r1 = actor->Get3D(true);
    int depth = 0;
    for (RE::NiAVObject* n = part; n && depth < 64; n = n->parent, ++depth) {
        if (n == r3 || n == r1) return PartHasVisibleGeometry(part);
        if (checkAncestors && n != part && n->GetAppCulled()) return false;
    }
    return false;
}

struct Gear3DState {
    std::uint64_t fingerprint = 1469598103934665603ull;
    bool anyLoaded = false;
    bool anyDrawn = false;
};

Gear3DState InspectHeadgear3D(RE::Actor* actor, const HeadgearInfo& info, bool checkAncestors = false) {
    Gear3DState out;
    const auto& biped = actor->GetBiped(false);
    if (!biped) return out;
    for (auto slot : kHeadgearBipedSlots) {
        const auto& bo = biped->objects[slot];
        if (!bo.item || !bo.partClone || !IsWornHeadgear(info, bo.item)) continue;
        out.anyLoaded = true;
        const bool drawn = PartDrawn(actor, bo.partClone.get(), checkAncestors);
        if (drawn) out.anyDrawn = true;
        out.fingerprint ^= std::uint64_t(reinterpret_cast<std::uintptr_t>(bo.partClone.get()));
        out.fingerprint *= 1099511628211ull;
        out.fingerprint ^= std::uint64_t(reinterpret_cast<std::uintptr_t>(bo.addon)) ^ (drawn ? 0ull : 0x9E37ull);
        out.fingerprint *= 1099511628211ull;
    }
    return out;
}

std::string DescribeHeadgear3D(RE::Actor* actor, const HeadgearInfo& info) {
    std::string s;
    const auto& biped = actor->GetBiped(false);
    if (!biped) return "no biped";
    RE::NiAVObject* r3 = actor->Get3D(false);
    RE::NiAVObject* r1 = actor->Get3D(true);
    for (auto slot : kHeadgearBipedSlots) {
        const auto& bo = biped->objects[slot];
        if (!bo.item || !bo.partClone || !IsWornHeadgear(info, bo.item)) continue;
        RE::NiAVObject* part = bo.partClone.get();
        const char* pn = part->name.c_str();
        std::string culledAbove = "-";
        const char* top = "?";
        int reached = 0;
        int depth = 0;
        for (RE::NiAVObject* n = part; n && depth < 64; n = n->parent, ++depth) {
            if (n == r3) { reached = 3; break; }
            if (n == r1) { reached = 1; break; }
            if (n != part && n->GetAppCulled() && culledAbove == "-") culledAbove = n->name.c_str() ? n->name.c_str() : "(unnamed)";
            top = n->name.c_str() ? n->name.c_str() : "(unnamed)";
        }
        int geo = 0, geoCulled = 0, geoProxy = 0;
        RE::BSVisit::TraverseScenegraphGeometries(part, [&](RE::BSGeometry* g) {
            if (!g) return RE::BSVisit::BSVisitControl::kContinue;
            ++geo;
            bool hidden = g->GetAppCulled();
            for (RE::NiAVObject* p = (g == part ? nullptr : g->parent); p && p != part && !hidden; p = p->parent)
                hidden = p->GetAppCulled();
            const char* gn = g->name.c_str();
            if (hidden) ++geoCulled;
            else if ((gn && _strnicmp(gn, "Virtual", 7) == 0) || !g->GetGeometryRuntimeData().shaderProperty) ++geoProxy;
            return RE::BSVisit::BSVisitControl::kContinue;
        });
        s += fmt::format("{}[slot {} part '{}' {}culled, hidden above: {}, {}, geometries {} ({} hidden, {} proxy)]",
                         s.empty() ? "" : " ", int(slot), pn ? pn : "(unnamed)", part->GetAppCulled() ? "" : "not ",
                         culledAbove, reached == 3 ? "in the 3D tree" : reached == 1 ? "in the first-person tree"
                                                                       : fmt::format("NOT in the actor's tree (top '{}')", top),
                         geo, geoCulled, geoProxy);
    }
    return s.empty() ? "no worn headgear part loaded" : s;
}

struct Tri {
    hs::V3 a, b, c;
    hs::V3 lo, hi, cent;
};

class MeshBVH {
public:
    void build(std::vector<Tri> tris) {
        tris_ = std::move(tris);
        nodes_.clear();
        lo_ = {1e30f, 1e30f, 1e30f};
        hi_ = {-1e30f, -1e30f, -1e30f};
        if (tris_.empty()) return;
        nodes_.reserve(tris_.size() * 2);
        buildNode(0, std::uint32_t(tris_.size()), 0);
        lo_ = nodes_[0].lo;
        hi_ = nodes_[0].hi;
    }
    bool empty() const { return nodes_.empty(); }
    std::size_t triCount() const { return tris_.size(); }
    const std::vector<Tri>& tris() const { return tris_; }
    const hs::V3& min() const { return lo_; }
    const hs::V3& max() const { return hi_; }

    bool intersectClosest(const hs::V3& orig, const hs::V3& dir, float maxT, float& outT) const {
        return trace(orig, dir, maxT, true, outT);
    }
    bool intersectFarthest(const hs::V3& orig, const hs::V3& dir, float maxT, float& outT) const {
        return trace(orig, dir, maxT, false, outT);
    }

private:
    struct Node {
        hs::V3 lo, hi;
        std::uint32_t left = 0, right = 0, first = 0, count = 0;
    };
    std::vector<Tri> tris_;
    std::vector<Node> nodes_;
    hs::V3 lo_{}, hi_{};

    static bool rayTri(const hs::V3& o, const hs::V3& d, const Tri& tr, float maxT, float& outT) {
        const hs::V3 e1 = tr.b - tr.a;
        const hs::V3 e2 = tr.c - tr.a;
        const hs::V3 pv = Cross(d, e2);
        const float det = hs::dot(e1, pv);
        if (std::fabs(det) < 1e-6f) return false;
        const float inv = 1.0f / det;
        const hs::V3 tv = o - tr.a;
        const float u = hs::dot(tv, pv) * inv;
        if (u < -1e-4f || u > 1.0f + 1e-4f) return false;
        const hs::V3 qv = Cross(tv, e1);
        const float v = hs::dot(d, qv) * inv;
        if (v < -1e-4f || u + v > 1.0f + 1e-4f) return false;
        const float t = hs::dot(e2, qv) * inv;
        if (t <= 1e-4f || t > maxT) return false;
        outT = t;
        return true;
    }

    static bool rayBox(const hs::V3& o, const hs::V3& invD, const hs::V3& lo, const hs::V3& hi, float maxT, float& tMinOut) {
        float tmin = 0.0f, tmax = maxT;
        const float* op = &o.x;
        const float* id = &invD.x;
        const float* lp = &lo.x;
        const float* hp = &hi.x;
        for (int a = 0; a < 3; ++a) {
            const float t1 = (lp[a] - op[a]) * id[a];
            const float t2 = (hp[a] - op[a]) * id[a];
            tmin = std::max(tmin, std::min(t1, t2));
            tmax = std::min(tmax, std::max(t1, t2));
            if (tmax < tmin) return false;
        }
        tMinOut = tmin;
        return true;
    }

    std::uint32_t buildNode(std::uint32_t start, std::uint32_t count, int depth) {
        const std::uint32_t idx = std::uint32_t(nodes_.size());
        nodes_.push_back({});
        hs::V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        hs::V3 cLo{1e30f, 1e30f, 1e30f}, cHi{-1e30f, -1e30f, -1e30f};
        for (std::uint32_t i = start; i < start + count; ++i) {
            const Tri& t = tris_[i];
            lo = {std::min(lo.x, t.lo.x), std::min(lo.y, t.lo.y), std::min(lo.z, t.lo.z)};
            hi = {std::max(hi.x, t.hi.x), std::max(hi.y, t.hi.y), std::max(hi.z, t.hi.z)};
            cLo = {std::min(cLo.x, t.cent.x), std::min(cLo.y, t.cent.y), std::min(cLo.z, t.cent.z)};
            cHi = {std::max(cHi.x, t.cent.x), std::max(cHi.y, t.cent.y), std::max(cHi.z, t.cent.z)};
        }
        nodes_[idx].lo = lo;
        nodes_[idx].hi = hi;
        if (count <= 4 || depth >= 20) {
            nodes_[idx].first = start;
            nodes_[idx].count = count;
            return idx;
        }
        const hs::V3 ext = cHi - cLo;
        int axis = 0;
        if (ext.y > ext.x) axis = 1;
        if ((axis == 0 ? ext.x : ext.y) < ext.z) axis = 2;
        if ((axis == 0 ? ext.x : (axis == 1 ? ext.y : ext.z)) < 1e-4f) {
            nodes_[idx].first = start;
            nodes_[idx].count = count;
            return idx;
        }
        const std::uint32_t mid = start + count / 2;
        std::nth_element(tris_.begin() + start, tris_.begin() + mid, tris_.begin() + start + count,
                         [axis](const Tri& p, const Tri& q) {
                             const float a = axis == 0 ? p.cent.x : (axis == 1 ? p.cent.y : p.cent.z);
                             const float b = axis == 0 ? q.cent.x : (axis == 1 ? q.cent.y : q.cent.z);
                             return a < b;
                         });
        const std::uint32_t lc = buildNode(start, mid - start, depth + 1);
        const std::uint32_t rc = buildNode(mid, start + count - mid, depth + 1);
        nodes_[idx].left = lc;
        nodes_[idx].right = rc;
        return idx;
    }

    bool trace(const hs::V3& orig, const hs::V3& dir, float maxT, bool closest, float& outT) const {
        if (nodes_.empty()) return false;
        auto safeInv = [](float v) { return std::fabs(v) > 1e-8f ? (1.0f / v) : (v >= 0.0f ? 1e8f : -1e8f); };
        const hs::V3 invD{safeInv(dir.x), safeInv(dir.y), safeInv(dir.z)};
        std::uint32_t stack[64];
        int sp = 0;
        float tBox = 0.0f;
        if (!rayBox(orig, invD, nodes_[0].lo, nodes_[0].hi, maxT, tBox)) return false;
        stack[sp++] = 0;
        bool hit = false;
        float best = closest ? maxT : 0.0f;
        while (sp > 0) {
            const Node& nd = nodes_[stack[--sp]];
            const float limit = closest ? best : maxT;
            if (!rayBox(orig, invD, nd.lo, nd.hi, limit, tBox)) continue;
            if (nd.count > 0) {
                for (std::uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                    float t = 0.0f;
                    if (rayTri(orig, dir, tris_[i], limit, t)) {
                        if (closest) {
                            if (!hit || t < best) { best = t; hit = true; }
                        } else {
                            if (!hit || t > best) { best = t; hit = true; }
                        }
                    }
                }
            } else {
                if (sp + 2 <= 64) {
                    stack[sp++] = nd.left;
                    stack[sp++] = nd.right;
                }
            }
        }
        if (hit) outT = best;
        return hit;
    }
};

struct RimProfile {
    static constexpr int kBins = 180;
    std::array<bool, kBins> valid{};
    std::array<float, kBins> rimZ{};
    std::array<float, kBins> pushAtRim{};

    static int BinFor(const hs::V3& p, const hs::V3& O) {
        const float ang = std::atan2(p.y - O.y, p.x - O.x);
        constexpr float kPi = 3.14159265f;
        int b = int((ang + kPi) / (2.0f * kPi) * float(kBins));
        if (b < 0) b += kBins;
        if (b >= kBins) b %= kBins;
        return b;
    }

    void build(const MeshBVH& helmetBVH, const hs::V3& O) {
        valid.fill(false);
        rimZ.fill(O.z);
        pushAtRim.fill(0.0f);
        if (helmetBVH.empty()) return;
        const float zMin = helmetBVH.min().z + 0.1f;

        const float zMax = std::max(O.z + 4.0f, helmetBVH.max().z - 0.2f);
        constexpr int kSteps = 48;
        constexpr float kTau = 6.2831853f;
        constexpr float kPi = 3.14159265f;
        for (int b = 0; b < kBins; ++b) {
            const float ang = (float(b) + 0.5f) * (kTau / float(kBins)) - kPi;
            const hs::V3 dir{std::cos(ang), std::sin(ang), 0.0f};
            for (int s = 0; s < kSteps; ++s) {
                const float z = zMin + (zMax - zMin) * (float(s) / float(kSteps - 1));
                float tHit = 0.0f;
                if (helmetBVH.intersectClosest({O.x, O.y, z}, dir, 30.0f, tHit) && tHit > 1.5f) {
                    valid[b] = true;
                    rimZ[b] = z;
                    break;
                }
            }
        }

        auto orig = rimZ;
        for (int b = 0; b < kBins; ++b) {
            if (!valid[b]) continue;
            const int prev = (b + kBins - 1) % kBins;
            const int next = (b + 1) % kBins;
            if (!valid[prev] || !valid[next]) continue;
            const float avg = 0.5f * (orig[prev] + orig[next]);
            if (std::fabs(orig[b] - avg) < 2.5f) rimZ[b] = 0.5f * orig[b] + 0.5f * avg;
        }
    }
};

void PushTri(const hs::V3& a, const hs::V3& b, const hs::V3& c, bool bodySkip, std::vector<Tri>& out) {
    if (!hs::finite(a) || !hs::finite(b) || !hs::finite(c)) return;

    auto outOfRange = [](const hs::V3& v) {
        return std::fabs(v.x) > 200.0f || std::fabs(v.y) > 200.0f || std::fabs(v.z) > 200.0f;
    };
    if (outOfRange(a) || outOfRange(b) || outOfRange(c)) return;
    if (bodySkip && a.z < -24.0f && b.z < -24.0f && c.z < -24.0f) return;
    const hs::V3 e1 = b - a, e2 = c - a;
    if (hs::dot(Cross(e1, e2), Cross(e1, e2)) < 1e-8f) return;
    Tri tr;
    tr.a = a; tr.b = b; tr.c = c;
    tr.lo = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
    tr.hi = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
    tr.cent = (a + b + c) * (1.0f / 3.0f);
    out.push_back(tr);
}

bool ComputeSkinToHead(RE::BSGeometry* geom, RE::NiAVObject* headNode, hs::M34& outSkinToHead) {
    if (!geom || !headNode) return false;
    auto& g = geom->GetGeometryRuntimeData();
    auto* si = g.skinInstance.get();
    if (si && si->skinData && si->bones) {
        auto* sd = si->skinData.get();
        const std::uint32_t nb = sd->GetBoneCount();
        for (std::uint32_t b = 0; b < nb; ++b) {
            auto* bn = si->bones[b];
            if (bn && (bn == headNode || (bn->name.c_str() && std::strcmp(bn->name.c_str(), "NPC Head [Head]") == 0))) {
                outSkinToHead = ToM34(sd->GetBoneDataSkinToBone(b));
                return true;
            }
        }
        const RE::NiTransform invHead = headNode->world.Invert();
        for (std::uint32_t b = 0; b < nb; ++b) {
            auto* bn = si->bones[b];
            if (!bn) continue;
            outSkinToHead = ToM34(invHead * bn->world * sd->GetBoneDataSkinToBone(b));
            return true;
        }
    }
    outSkinToHead = ToM34(headNode->world.Invert() * geom->world);
    return true;
}

thread_local bool t_noGpuRead = false;
std::atomic<unsigned long> g_gpuReadTid{0};

bool ReadGpuBuffer(ID3D11Buffer* buf, std::vector<std::uint8_t>& bytes, std::uint32_t& byteWidth) {
    if (!buf || t_noGpuRead) return false;
    if (const unsigned long gt = g_gpuReadTid.load(std::memory_order_relaxed); gt == 0 || gt != ::GetCurrentThreadId()) return false;
    D3D11_BUFFER_DESC bd{};
    buf->GetDesc(&bd);
    if (bd.ByteWidth == 0) return false;
    ID3D11Device* dev = nullptr;
    buf->GetDevice(&dev);
    if (!dev) return false;
    ID3D11DeviceContext* ctx = nullptr;
    dev->GetImmediateContext(&ctx);
    bool ok = false;
    if (ctx) {
        D3D11_BUFFER_DESC sd = bd;
        sd.Usage = D3D11_USAGE_STAGING;
        sd.BindFlags = 0;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        sd.MiscFlags = 0;
        ID3D11Buffer* staging = nullptr;
        if (SUCCEEDED(dev->CreateBuffer(&sd, nullptr, &staging)) && staging) {
            ctx->CopyResource(staging, buf);
            D3D11_MAPPED_SUBRESOURCE ms{};
            if (SUCCEEDED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &ms)) && ms.pData) {
                bytes.assign(static_cast<const std::uint8_t*>(ms.pData),
                             static_cast<const std::uint8_t*>(ms.pData) + bd.ByteWidth);
                ok = true;
                ctx->Unmap(staging, 0);
            }
            staging->Release();
        }
        ctx->Release();
    }
    dev->Release();
    byteWidth = bd.ByteWidth;
    return ok;
}

bool ReadGpuIndexBuffer(ID3D11Buffer* ib, std::vector<std::uint16_t>& outIdx) {
    std::vector<std::uint8_t> bytes;
    std::uint32_t byteWidth = 0;
    if (!ReadGpuBuffer(ib, bytes, byteWidth) || bytes.size() < 2) return false;
    const std::size_t n = bytes.size() / 2;
    outIdx.resize(n);
    std::memcpy(outIdx.data(), bytes.data(), n * 2);
    return true;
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

std::uint32_t EstimateVertexStride(const RE::BSGraphics::VertexDesc& vd) {
    using V = RE::BSGraphics::Vertex;
    std::uint64_t rawDesc = 0;
    std::memcpy(&rawDesc, &vd, sizeof(rawDesc));
    const std::uint32_t descStride = static_cast<std::uint32_t>(rawDesc & 0xFu) * 4u;
    const std::uint32_t nonPos = NonPosVertexBytes(vd);
    if (descStride >= nonPos + 8u) return descStride;
    const std::uint32_t posBytes = (vd.HasFlag(V::VF_FULLPREC) || vd.HasFlag(V::VF_SKINNED)) ? 16u : 8u;
    return nonPos + posBytes;
}

bool ExtractVerticesFromBuffer(const RE::BSGraphics::VertexDesc& vd, const std::uint8_t* data, std::uint32_t byteSize,
                               std::uint32_t vertCount, std::vector<hs::V3>& outPos) {
    using V = RE::BSGraphics::Vertex;
    if (!data || vertCount == 0 || !vd.HasFlag(V::VF_VERTEX)) return false;
    std::uint64_t rawDesc = 0;
    std::memcpy(&rawDesc, &vd, sizeof(rawDesc));
    const std::uint32_t descStride = static_cast<std::uint32_t>(rawDesc & 0xFu) * 4u;
    const std::uint32_t nonPos = NonPosVertexBytes(vd);

    std::uint32_t stride = 0;
    if (byteSize > 0 && byteSize % vertCount == 0 && (byteSize / vertCount) >= nonPos + 8u) {
        stride = byteSize / vertCount;
    } else if (descStride >= nonPos + 8u) {
        stride = descStride;
    } else {
        stride = nonPos + ((vd.HasFlag(V::VF_FULLPREC) || vd.HasFlag(V::VF_SKINNED)) ? 16u : 8u);
    }

    const bool useFloat32 =
        (stride >= 12u) &&
        ((stride >= nonPos + 12u) || vd.HasFlag(V::VF_FULLPREC) || vd.HasFlag(V::VF_SKINNED));
    if (stride < (useFloat32 ? 12u : 8u) || std::uint64_t(vertCount) * stride > byteSize) return false;

    outPos.resize(vertCount);
    for (std::uint32_t v = 0; v < vertCount; ++v) {
        const std::uint8_t* p = data + std::size_t(v) * stride;
        if (useFloat32) {
            float xyz[3];
            std::memcpy(xyz, p, 12);
            outPos[v] = {xyz[0], xyz[1], xyz[2]};
        } else {
            std::uint16_t h[3];
            std::memcpy(h, p, 6);
            outPos[v] = {HalfToF32(h[0]), HalfToF32(h[1]), HalfToF32(h[2])};
        }
    }
    return true;
}

void EmitPartitionTriangles(const RE::NiSkinPartition::Partition& pt, const std::vector<hs::V3>& verts,
                            bool vertsPerPartition, const hs::M34& mToHead, bool bodySkip, std::vector<Tri>& out) {
    auto mapIdx = [&](std::uint16_t raw) -> std::int32_t { return raw < verts.size() ? std::int32_t(raw) : -1; };
    (void)vertsPerPartition;
    auto emitTri = [&](std::uint16_t r0, std::uint16_t r1, std::uint16_t r2) {
        const std::int32_t i0 = mapIdx(r0), i1 = mapIdx(r1), i2 = mapIdx(r2);
        if (i0 < 0 || i1 < 0 || i2 < 0 || i0 == i1 || i1 == i2 || i0 == i2) return;
        PushTri(mToHead.point(verts[std::size_t(i0)]),
                mToHead.point(verts[std::size_t(i1)]),
                mToHead.point(verts[std::size_t(i2)]),
                bodySkip, out);
    };

    const std::uint16_t* tris = pt.triList ? pt.triList : (pt.buffData ? pt.buffData->rawIndexData : nullptr);
    std::vector<std::uint16_t> gpuIdx;
    std::size_t trisCount = 0;
    if (!tris && pt.buffData && pt.buffData->indexBuffer &&
        ReadGpuIndexBuffer(reinterpret_cast<ID3D11Buffer*>(pt.buffData->indexBuffer), gpuIdx)) {
        tris = gpuIdx.data();
        trisCount = gpuIdx.size();
    }
    if (pt.triangles > 0 && tris && (trisCount == 0 || std::size_t(pt.triangles) * 3 <= trisCount)) {
        for (std::uint32_t t = 0; t < pt.triangles; ++t) {
            emitTri(tris[t * 3 + 0], tris[t * 3 + 1], tris[t * 3 + 2]);
        }
    } else if (pt.strips > 0 && pt.stripLengths && tris) {
        std::size_t off = 0;
        for (std::uint16_t s = 0; s < pt.strips; ++s) {
            const std::uint16_t lenS = pt.stripLengths[s];
            if (trisCount > 0 && off + lenS > trisCount) break;
            for (std::uint16_t k = 2; k < lenS; ++k) {
                const std::uint16_t a = tris[off + k - 2], b = tris[off + k - 1], c = tris[off + k];
                if (k & 1u) emitTri(b, a, c);
                else emitTri(a, b, c);
            }
            off += lenS;
        }
    }
}

void ExtractGeometryTriangles(RE::BSGeometry* geom, RE::NiAVObject* headNode, bool bodySkip, std::vector<Tri>& out) {
    if (!geom || !headNode || geom->GetAppCulled()) return;
    hs::M34 mToHead;
    if (!ComputeSkinToHead(geom, headNode, mToHead)) return;

    auto& g = geom->GetGeometryRuntimeData();
    auto* dyn = netimmerse_cast<RE::BSDynamicTriShape*>(geom);
    auto* triShape = geom->AsTriShape();
    const std::uint32_t shapeVerts = triShape ? triShape->GetTrishapeRuntimeData().vertexCount : 0;

    std::vector<hs::V3> dynVerts;
    if (dyn) {
        auto& d = dyn->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard lock(d.lock);
        if (d.dynamicData && shapeVerts > 0 && d.dataSize >= shapeVerts * 16u) {
            const auto* fp = static_cast<const float*>(d.dynamicData);
            dynVerts.resize(shapeVerts);
            for (std::uint32_t v = 0; v < shapeVerts; ++v) dynVerts[v] = {fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]};
        }
    }

    if (auto* si = g.skinInstance.get(); si && si->skinPartition) {
        auto* sp = si->skinPartition.get();
        auto* dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(si);
        const auto* dismRd = dism ? &dism->GetRuntimeData() : nullptr;

        for (std::uint32_t pi = 0; pi < sp->numPartitions; ++pi) {
            if (dismRd && pi < static_cast<std::uint32_t>(dismRd->numPartitions) && dismRd->partitions &&
                !dismRd->partitions[pi].visible) {
                continue;
            }
            const auto& pt = sp->partitions[pi];
            if (!dynVerts.empty()) {
                EmitPartitionTriangles(pt, dynVerts, false, mToHead, bodySkip, out);
                continue;
            }
            if (pt.vertices == 0 || !pt.buffData) continue;
            const auto* rd = pt.buffData;

            const RE::BSGraphics::VertexDesc useVd =
                rd->vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_VERTEX) ? rd->vertexDesc : pt.vertexDesc;
            std::vector<hs::V3> pos;
            std::vector<std::uint8_t> gpuBytes;
            const std::uint8_t* raw = rd->rawVertexData;
            std::uint32_t byteSize = 0;
            bool wholeShape = false;
            std::uint32_t bufCount = pt.vertices;
            if (!raw && rd->vertexBuffer) {
                if (ReadGpuBuffer(reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer), gpuBytes, byteSize)) {
                    raw = gpuBytes.data();
                }
            } else if (raw && rd->vertexBuffer) {
                D3D11_BUFFER_DESC bd{};
                reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer)->GetDesc(&bd);
                byteSize = bd.ByteWidth;
            }
            if (!raw) continue;
            const std::uint32_t nonPos = NonPosVertexBytes(useVd);
            if (byteSize == 0) {
                byteSize = pt.vertices * EstimateVertexStride(useVd);
            } else if (shapeVerts > 0 && byteSize % shapeVerts == 0 &&
                       (byteSize / shapeVerts) >= nonPos + 8u && pt.vertices != shapeVerts) {
                wholeShape = true;
                bufCount = shapeVerts;
            }
            if (!ExtractVerticesFromBuffer(useVd, raw, byteSize, bufCount, pos)) continue;
            EmitPartitionTriangles(pt, pos, !wholeShape, mToHead, bodySkip, out);
        }
        return;
    }

    if (!g.rendererData || !triShape) return;
    const auto* rd = g.rendererData;
    const std::uint32_t tc = triShape->GetTrishapeRuntimeData().triangleCount;
    if (tc == 0) return;

    std::vector<std::uint16_t> gpuIdx;
    const std::uint16_t* rawIdx = rd->rawIndexData;
    std::size_t idxCount = std::size_t(tc) * 3;
    if (!rawIdx && rd->indexBuffer && ReadGpuIndexBuffer(reinterpret_cast<ID3D11Buffer*>(rd->indexBuffer), gpuIdx)) {
        rawIdx = gpuIdx.data();
        idxCount = gpuIdx.size();
    }
    if (!rawIdx || idxCount < std::size_t(tc) * 3) return;

    std::vector<hs::V3> pos;
    if (!dynVerts.empty()) {
        pos = std::move(dynVerts);
    } else {
        std::vector<std::uint8_t> gpuBytes;
        const std::uint8_t* raw = rd->rawVertexData;
        std::uint32_t byteSize = 0;
        if (!raw && rd->vertexBuffer) {
            if (ReadGpuBuffer(reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer), gpuBytes, byteSize)) {
                raw = gpuBytes.data();
            }
        } else if (raw && rd->vertexBuffer) {
            D3D11_BUFFER_DESC bd{};
            reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer)->GetDesc(&bd);
            byteSize = bd.ByteWidth;
        }
        if (!raw || shapeVerts == 0) return;
        if (byteSize == 0) {
            byteSize = shapeVerts * EstimateVertexStride(rd->vertexDesc);
        }
        if (!ExtractVerticesFromBuffer(rd->vertexDesc, raw, byteSize, shapeVerts, pos)) return;
    }
    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint16_t i0 = rawIdx[t * 3 + 0];
        const std::uint16_t i1 = rawIdx[t * 3 + 1];
        const std::uint16_t i2 = rawIdx[t * 3 + 2];
        if (i0 < pos.size() && i1 < pos.size() && i2 < pos.size() && i0 != i1 && i1 != i2 && i0 != i2) {
            PushTri(mToHead.point(pos[i0]), mToHead.point(pos[i1]), mToHead.point(pos[i2]), bodySkip, out);
        }
    }
}

bool ExtractHeadSkullMesh(RE::Actor* actor, RE::NiAVObject* headNode, MeshBVH& outBVH, hs::V3& outOrigin) {
    std::vector<RE::BSDynamicTriShape*> candidates;
    if (auto* hpObj = actor->GetHeadPartObject(RE::BGSHeadPart::HeadPartType::kFace)) {
        RE::BSVisit::TraverseScenegraphGeometries(hpObj, [&](RE::BSGeometry* g) {
            if (auto* d = netimmerse_cast<RE::BSDynamicTriShape*>(g)) candidates.push_back(d);
            return RE::BSVisit::BSVisitControl::kContinue;
        });
    }
    if (candidates.empty()) {
        if (auto* face = actor->GetFaceNodeSkinned()) {
            RE::BSVisit::TraverseScenegraphGeometries(face, [&](RE::BSGeometry* g) {
                if (auto* d = netimmerse_cast<RE::BSDynamicTriShape*>(g)) {
                    if (d->GetTrishapeRuntimeData().vertexCount >= 400) candidates.push_back(d);
                }
                return RE::BSVisit::BSVisitControl::kContinue;
            });
        }
    }
    RE::BSDynamicTriShape* best = nullptr;
    std::uint32_t bestVerts = 0;
    for (auto* d : candidates) {
        const auto vc = d->GetTrishapeRuntimeData().vertexCount;
        if (vc > bestVerts) { bestVerts = vc; best = d; }
    }
    if (!best) return false;
    std::vector<Tri> tris;
    ExtractGeometryTriangles(best, headNode, false, tris);
    if (tris.empty()) return false;
    outBVH.build(std::move(tris));
    const hs::V3& lo = outBVH.min();
    const hs::V3& hi = outBVH.max();
    outOrigin = {0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), lo.z + 0.55f * (hi.z - lo.z)};
    return true;
}

bool ExtractHelmetMesh(RE::Actor* actor, const HeadgearInfo& info, RE::NiAVObject* headNode, MeshBVH& outBVH,
                       bool checkAncestors = false) {
    const auto& biped = actor->GetBiped(false);
    if (!biped) return false;
    std::unordered_set<RE::NiAVObject*> visitedRoots;
    std::vector<Tri> tris;
    for (auto slot : kHeadgearBipedSlots) {
        const auto& bo = biped->objects[slot];
        if (!bo.item || !bo.partClone) continue;
        if (!IsWornHeadgear(info, bo.item)) continue;
        if (!PartDrawn(actor, bo.partClone.get(), checkAncestors)) continue;
        if (!visitedRoots.insert(bo.partClone.get()).second) continue;
        const bool bodySkip = (slot == RE::BIPED_OBJECT::kBody) || info.hasBodySlot;
        RE::BSVisit::TraverseScenegraphGeometries(bo.partClone.get(), [&](RE::BSGeometry* g) {
            const char* gn = g->name.c_str();
            if ((gn && _strnicmp(gn, "Virtual", 7) == 0) || !g->GetGeometryRuntimeData().shaderProperty)
                return RE::BSVisit::BSVisitControl::kContinue;
            ExtractGeometryTriangles(g, headNode, bodySkip, tris);
            return RE::BSVisit::BSVisitControl::kContinue;
        });
    }
    if (tris.empty()) return false;
    outBVH.build(std::move(tris));
    return true;
}

struct FitEval {
    hs::V3 pos;
    float tuck = 0.0f;
    float push = 0.0f;
    bool hide = false;
    bool crown = false;
    bool brow = false;
    bool opening = false;
};

float SafeHeadFloor(float tHit, float tHead) {
    return (tHit > tHead + 0.24f)
        ? std::min(tHead + 0.16f, tHit - 0.08f)
        : std::max(tHead + 0.06f, 0.5f * (tHead + tHit));
}

float FitTuckRadius(float tHit, float tHead, bool hasHead, float distV, float margin) {
    float tFit = std::clamp(tHit - margin, 2.0f, distV);
    if (hasHead) tFit = std::max(tFit, SafeHeadFloor(tHit, tHead));
    return tFit;
}

constexpr float kTuckPinDepth = 1.5f;
float TuckFromDepth(float depth, float margin) {
    if (!(depth > 0.0f)) return 0.0f;
    return std::clamp(depth / (std::max(margin, 0.0f) + kTuckPinDepth), 0.0f, 1.0f);
}

FitEval EvaluatePoint(const hs::V3& V, const hs::V3& O, const MeshBVH& helmetBVH, const MeshBVH& headBVH,
                      const RimProfile& rim, bool hoodTrim, const Config& cfg, bool strand = false) {
    FitEval res{V, 0.0f, 0.0f, false};
    if (hoodTrim) {
        if (V.z < O.z - 8.0f || (V.y < O.y - 1.5f && V.z < O.z - 1.5f) || V.y < O.y - 6.0f) {
            res.pos = O;
            res.tuck = 1.0f;
            res.hide = true;
            return res;
        }
    }
    const hs::V3 ro{O.x, O.y, std::min(O.z, V.z)};
    const hs::V3 dv = V - ro;
    const float distV = hs::len(dv);
    if (distV < 1e-3f) return res;
    const hs::V3 dir = dv * (1.0f / distV);
    const float margin = std::max(cfg.helmetMargin, 0.0f);

    float tHead = 0.0f;
    const bool hasHead = !headBVH.empty() && headBVH.intersectFarthest(ro, dir, distV + 4.0f, tHead);

    float tHit = 0.0f;
    const bool brow = strand && hoodTrim && hasHead && dir.y > 0.43f && dir.z > 0.14f;
    const float reach = distV + (brow ? std::max(margin, 4.0f) : margin);
    const bool covered = helmetBVH.intersectClosest(ro, dir, reach, tHit);
    if (brow) {
        float outer = tHit;
        res.opening = !covered;
        res.brow = !covered || tHit >= tHead + 0.36f ||
            (helmetBVH.intersectFarthest(ro, dir, reach, outer) && outer >= tHead + 0.36f);
        if (res.brow && !covered && distV < tHead + 0.16f && distV > tHead - 0.45f)
            res.pos = ro + dir * (tHead + 0.16f);
    }
    if (covered && tHit <= distV + margin) {
        float tFit = FitTuckRadius(tHit, tHead, hasHead, distV, margin);
        if (res.brow) tFit = std::max(tFit, tHead + 0.18f);
        if (tFit < distV) {
            res.pos = ro + dir * tFit;
            res.push = distV - tFit;
        } else if (res.brow && distV > tHead - 0.45f) {
            res.pos = ro + dir * tFit;
        }
        res.tuck = TuckFromDepth(distV - (tHit - margin), margin);

        res.crown = dir.z >= 0.5f;
        return res;
    }

    if (!hoodTrim) {
        const int bin = RimProfile::BinFor(V, O);
        if (rim.valid[bin] && V.z < rim.rimZ[bin] && rim.pushAtRim[bin] > 1e-3f) {
            const float featherH = std::clamp(
                std::max(cfg.helmetRimFeather, rim.pushAtRim[bin] * cfg.helmetRimSlope),
                cfg.helmetRimFeather, 7.5f);
            const float dz = rim.rimZ[bin] - V.z;
            if (dz < featherH) {
                const float u = dz / featherH;
                const float w = 1.0f - u * u * (3.0f - 2.0f * u);
                float tFit = std::clamp(distV - rim.pushAtRim[bin] * w, 2.0f, distV);
                if (hasHead) tFit = std::max(tFit, tHead + 0.24f);
                if (tFit < distV) {
                    res.pos = ro + dir * tFit;
                    res.push = distV - tFit;
                }

                res.tuck = TuckFromDepth(res.push, margin);
            }
        }
    }
    return res;
}

bool ReadKeptTriangles(RE::BSDynamicTriShape* hair, std::uint32_t first, std::uint32_t count, std::vector<std::uint32_t>& out) {
    out.clear();
    auto* si = hair ? hair->GetGeometryRuntimeData().skinInstance.get() : nullptr;
    auto* sp = si ? si->skinPartition.get() : nullptr;
    if (!sp || !sp->partitions.data()) return false;
    const std::uint32_t end = first + count;
    for (std::uint32_t pi = 0; pi < sp->numPartitions; ++pi) {
        const auto& pt = sp->partitions[pi];
        const std::uint16_t* tris = pt.triList ? pt.triList : (pt.buffData ? pt.buffData->rawIndexData : nullptr);
        if (!tris) continue;
        for (std::uint32_t t = 0; t < pt.triangles; ++t) {
            const std::uint32_t a = tris[t * 3 + 0], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
            if (a < first || b < first || c < first || a >= end || b >= end || c >= end) continue;
            out.push_back(a - first);
            out.push_back(b - first);
            out.push_back(c - first);
        }
    }
    return !out.empty();
}

struct DismBackup {
    RE::NiPointer<RE::BSDismemberSkinInstance> dism;
    std::vector<std::uint16_t> slots;
    std::vector<bool> origVisible;
    bool origUnk98 = false;
};

struct DynBackup {
    RE::NiPointer<RE::BSDynamicTriShape> shape;
    std::uint32_t offsetVert = 0;
    std::vector<hs::V3> origXYZ;
    std::vector<hs::V3> fitXYZ;
};

constexpr std::array<int, 6> kFitRetryMs{100, 250, 500, 1000, 2000, 4000};
constexpr int kMaxFitTries = int(kFitRetryMs.size());

struct ShapeFitState {
    RE::BSDynamicTriShape* hairShape = nullptr;
    std::uint64_t builtSig = 0;
    std::uint32_t builtEpoch = 0;
    std::uint32_t builtEquipEpoch = 0;
    std::uint64_t builtGear3d = 0;

    std::uint64_t failSig = 0, failGear3d = 0;
    std::uint32_t failEpoch = 0, failEquipEpoch = 0;
    int failCount = 0;
    std::chrono::steady_clock::time_point nextTry{};
    bool active = false;

    std::shared_ptr<hs::ShellJob> shellJob;

    hs::KeptPieces keptPieces;
    std::uint64_t keptKey = 0;
    bool keptReadFailed = false;
    std::vector<std::uint8_t> keptGone;
    std::uint64_t keptGoneSig = 0;
    hs::M34 shellToSkin{};
};

struct ActorState {
    const void* root3d = nullptr;
    std::unordered_map<RE::BSDynamicTriShape*, ShapeFitState> shapes;
    std::vector<DismBackup> dismBackups;
    std::vector<RE::NiPointer<RE::NiAVObject>> unculledNodes;
    std::vector<DynBackup> dynBackups;

    std::uint64_t autoHoodSig = 0;
    std::uint32_t autoHoodEpoch = 0;

    struct HoodHid {
        RE::NiPointer<RE::BSDismemberSkinInstance> dism;
        std::uint16_t slot = 0;
    };
    std::vector<HoodHid> hoodHid;
    std::uint64_t hoodKey = 0;
    std::uint32_t hoodCalls = 0;
    bool hoodLogged = false;
};

auto& g_actors = *new std::unordered_map<RE::FormID, ActorState>();

bool HasRecords(const ActorState& st) {
    return !st.dismBackups.empty() || !st.unculledNodes.empty() || !st.dynBackups.empty();
}

std::mutex g_resetMutex;
std::unordered_set<RE::FormID> g_resetPending;
std::atomic<std::uint32_t> g_generation{1};

void QueueReset3D(RE::Actor* actor, std::uint32_t partitions, const char* why) {
    if (!actor) return;
    const RE::FormID id = actor->GetFormID();
    {
        std::lock_guard lock(g_resetMutex);
        if (!g_resetPending.insert(id).second) return;
    }
    auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) {
        std::lock_guard lock(g_resetMutex);
        g_resetPending.erase(id);
        return;
    }
    const RE::ObjectRefHandle handle = actor->GetHandle();
    const std::uint32_t gen = g_generation.load();
    const std::string name = std::format("{} {:08X}", ActorName(actor), id);
    spdlog::info("helmet: {} hair partition(s) of '{}' hidden again ({}): one 3D reset queued", partitions, name, why);
    tasks->AddTask([handle, gen, id, name]() {
        {
            std::lock_guard lock(g_resetMutex);
            g_resetPending.erase(id);
        }
        if (gen != g_generation.load()) {
            spdlog::info("helmet: 3D reset of '{}' skipped (a game was loaded)", name);
            return;
        }
        auto ref = handle.get();
        auto* a = ref ? ref->As<RE::Actor>() : nullptr;
        if (!a || !a->Get3D(false)) {
            spdlog::info("helmet: 3D reset of '{}' skipped (actor or 3D gone)", name);
            return;
        }
        if (a->IsDead()) {
            spdlog::info("helmet: 3D reset of '{}' skipped (dead)", name);
            return;
        }
        if (InspectHeadgear(a, nullptr).kind == HeadgearKind::None) {
            spdlog::info("helmet: 3D reset of '{}' skipped (the headgear came off again)", name);
            return;
        }
        spdlog::info("helmet: resetting the 3D of '{}' (its hair is hidden again under its headgear)", name);
        a->DoReset3D(false);
    });
}

auto& g_addedHair = *new std::unordered_map<RE::FormID, std::vector<RE::NiPointer<RE::BSDynamicTriShape>>>();

void CollectActorHairShapes(RE::Actor* actor, RE::BSDynamicTriShape* primary,
                            std::vector<RE::BSDynamicTriShape*>& out) {
    out.clear();
    if (primary) out.push_back(primary);
    auto addUnique = [&](RE::NiAVObject* obj) {
        if (auto* d = netimmerse_cast<RE::BSDynamicTriShape*>(obj)) {
            if (std::find(out.begin(), out.end(), d) == out.end()) out.push_back(d);
        }
    };
    if (auto it = g_addedHair.find(actor->GetFormID()); it != g_addedHair.end())
        for (auto& sp : it->second)
            if (sp && sp->parent) addUnique(sp.get());
    if (auto* hairRoot = actor->GetHeadPartObject(RE::BGSHeadPart::HeadPartType::kHair)) {
        RE::BSVisit::TraverseScenegraphGeometries(hairRoot, [&](RE::BSGeometry* g) {
            addUnique(g);
            return RE::BSVisit::BSVisitControl::kContinue;
        });
    }
    auto* npc = actor->GetActorBase();
    auto* hp = npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair) : nullptr;
    auto* face = actor->GetFaceNodeSkinned();
    if (hp && face) {
        if (hp->formEditorID.c_str() && *hp->formEditorID.c_str()) addUnique(face->GetObjectByName(hp->formEditorID));
        for (auto* x : hp->extraParts) {
            if (x && x->formEditorID.c_str() && *x->formEditorID.c_str()) addUnique(face->GetObjectByName(x->formEditorID));
        }
    }
}

void EnsureVisible(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, ActorState& st) {
    std::vector<RE::BSDynamicTriShape*> shapes;
    CollectActorHairShapes(actor, hairShape, shapes);
    auto* face = actor->GetFaceNodeSkinned();
    auto* root = actor->Get3D(false);
    std::vector<RE::NiAVObject*> chain;
    for (auto* s : shapes) {
        chain.clear();
        bool inTree = false;
        RE::NiAVObject* cur = s;
        for (int depth = 0; cur && depth < 12; ++depth) {
            if (cur == face || cur == root) {
                inTree = true;
                break;
            }
            chain.push_back(cur);
            cur = cur->parent;
        }
        if (!inTree) continue;

        if (auto* dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(s->GetGeometryRuntimeData().skinInstance.get())) {
            auto& rd = dism->GetRuntimeData();
            bool have = false;
            for (const auto& db : st.dismBackups) {
                if (db.dism.get() == dism) { have = true; break; }
            }
            if (!have && rd.numPartitions > 0 && rd.partitions) {
                DismBackup db;
                db.dism.reset(dism);
                db.origUnk98 = rd.unk98;
                for (std::int32_t i = 0; i < rd.numPartitions; ++i) {
                    db.slots.push_back(rd.partitions[i].slot);
                    db.origVisible.push_back(rd.partitions[i].visible);
                }
                st.dismBackups.push_back(std::move(db));
            }
            if (rd.numPartitions > 0 && rd.partitions) {
                for (std::int32_t i = 0; i < rd.numPartitions; ++i) {
                    if (!rd.partitions[i].visible) {
                        dism->UpdateDismemberPartion(rd.partitions[i].slot, true);
                        rd.partitions[i].visible = true;
                    }
                }
            }
        }
        for (auto* n : chain) {
            if (!n->GetAppCulled()) continue;
            n->SetAppCulled(false);
            bool known = false;
            for (const auto& u : st.unculledNodes) if (u.get() == n) { known = true; break; }
            if (!known) st.unculledNodes.emplace_back(n);
        }
    }
}

int BipedIndexOfPartition(std::uint16_t slot) {
    if (slot >= 130 && slot <= 161) return slot - 130;
    if (slot >= 230 && slot <= 261) return slot - 230;
    return -1;
}

void HideUnderHood(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, ActorState& st, std::uint32_t mask, const char* how) {
    if (!actor || !hairShape || mask == 0) return;
    const std::uint64_t key = (std::uint64_t(GetEquipEpoch(actor->GetFormID())) << 32) ^
                              std::uint64_t(g_globalEpoch.load(std::memory_order_relaxed)) ^
                              (std::uint64_t(reinterpret_cast<std::uintptr_t>(hairShape)) << 4);
    const bool full = key != st.hoodKey || (++st.hoodCalls % 15u) == 0;
    st.hoodKey = key;
    std::vector<RE::BSDynamicTriShape*> shapes;
    if (full) CollectActorHairShapes(actor, hairShape, shapes);
    else shapes.push_back(hairShape);
    auto* face = actor->GetFaceNodeSkinned();
    auto* root = actor->Get3D(false);
    std::uint32_t hid = 0, pieces = 0;
    for (auto* s : shapes) {
        bool inTree = false;
        RE::NiAVObject* cur = s;
        for (int depth = 0; cur && depth < 12; ++depth, cur = cur->parent)
            if (cur == face || cur == root) { inTree = true; break; }
        if (!inTree) continue;
        auto* dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(s->GetGeometryRuntimeData().skinInstance.get());
        if (!dism) continue;
        auto& rd = dism->GetRuntimeData();
        if (rd.numPartitions <= 0 || !rd.partitions) continue;
        ++pieces;
        for (std::int32_t i = 0; i < rd.numPartitions; ++i) {
            const int b = BipedIndexOfPartition(rd.partitions[i].slot);
            if (b < 0 || !(mask & (1u << b)) || !rd.partitions[i].visible) continue;
            const std::uint16_t slot = rd.partitions[i].slot;
            dism->UpdateDismemberPartion(slot, false);
            rd.partitions[i].visible = false;
            ++hid;
            bool have = false;
            for (const auto& h : st.hoodHid)
                if (h.dism.get() == dism && h.slot == slot) { have = true; break; }
            if (!have) st.hoodHid.push_back({RE::NiPointer<RE::BSDismemberSkinInstance>(dism), slot});
        }
    }
    if (!st.hoodLogged) {
        st.hoodLogged = true;
        spdlog::info("helmet: '{}' wears a hood ({}): its hair is hidden as the game hides it (hood mode 0; {} hair piece(s), "
                     "{} partition(s) hidden here, slots {:08X})", ActorName(actor), how, pieces, hid, mask);
    }
}

void ReleaseHoodHide(RE::Actor* actor, ActorState& st, const char* why) {
    st.hoodKey = 0;
    const bool logged = st.hoodLogged;
    st.hoodLogged = false;
    if (st.hoodHid.empty()) return;
    const bool show = actor && actor->Get3D(false) && !HeadgearHidesHair(actor);
    std::uint32_t shown = 0;
    if (show) {
        for (const auto& h : st.hoodHid) {
            if (!h.dism) continue;
            auto& rd = h.dism->GetRuntimeData();
            if (rd.numPartitions <= 0 || !rd.partitions) continue;
            for (std::int32_t i = 0; i < rd.numPartitions; ++i) {
                if (rd.partitions[i].slot != h.slot || rd.partitions[i].visible) continue;
                h.dism->UpdateDismemberPartion(h.slot, true);
                rd.partitions[i].visible = true;
                ++shown;
            }
        }
    }
    if (logged || shown)
        spdlog::info("helmet: '{}' {}: hood hiding ended ({} partition record(s); {} partition(s) shown again{})", ActorName(actor),
                     why, st.hoodHid.size(), shown, show ? "" : ", headgear still on the hair slot");
    st.hoodHid.clear();
}

std::size_t RestoreDynBackups(ActorState& st, RE::BSDynamicTriShape* only) {
    std::size_t restored = 0;
    for (auto it = st.dynBackups.begin(); it != st.dynBackups.end();) {
        if (only && it->shape.get() != only) {
            ++it;
            continue;
        }
        const auto& db = *it;
        if (db.shape && !db.origXYZ.empty()) {
            auto& dyn = db.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard lock(dyn.lock);
            const std::uint32_t vc = db.shape->GetTrishapeRuntimeData().vertexCount;
            if (dyn.dynamicData && dyn.dataSize >= vc * 16u) {
                auto* fp = static_cast<float*>(dyn.dynamicData);
                const std::size_t n = std::min<std::size_t>(db.origXYZ.size(), vc > db.offsetVert ? vc - db.offsetVert : 0);
                for (std::size_t k = 0; k < n; ++k) {
                    const std::size_t dst = (db.offsetVert + k) * 4;
                    fp[dst + 0] = db.origXYZ[k].x;
                    fp[dst + 1] = db.origXYZ[k].y;
                    fp[dst + 2] = db.origXYZ[k].z;
                }
                ++restored;
            }
        }
        it = st.dynBackups.erase(it);
    }
    return restored;
}

void DeformExtraShape(RE::BSDynamicTriShape* shape, std::uint32_t startVert, std::uint32_t count,
                      RE::NiAVObject* headNode, const hs::V3& O, const MeshBVH& helmetBVH, const MeshBVH& headBVH,
                      const RimProfile& rim, bool hoodTrim, const Config& cfg, ActorState& st) {
    if (!shape || count == 0) return;
    hs::M34 mToHead;
    if (!ComputeSkinToHead(shape, headNode, mToHead)) return;
    const hs::M34 mToSkin = InvertRigid(mToHead);

    auto& dyn = shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard lock(dyn.lock);
    const std::uint32_t vc = shape->GetTrishapeRuntimeData().vertexCount;
    if (!dyn.dynamicData || startVert >= vc || dyn.dataSize < vc * 16u) return;
    const std::uint32_t n = std::min(count, vc - startVert);
    auto* fp = static_cast<float*>(dyn.dynamicData);

    DynBackup* backup = nullptr;
    for (auto& db : st.dynBackups) {
        if (db.shape.get() == shape && db.offsetVert == startVert && db.origXYZ.size() == n) {
            backup = &db;
            break;
        }
    }
    if (!backup) {
        DynBackup db;
        db.shape.reset(shape);
        db.offsetVert = startVert;
        db.origXYZ.resize(n);
        for (std::uint32_t k = 0; k < n; ++k) {
            const std::size_t src = std::size_t(startVert + k) * 4;
            db.origXYZ[k] = {fp[src + 0], fp[src + 1], fp[src + 2]};
        }
        st.dynBackups.push_back(std::move(db));
        backup = &st.dynBackups.back();
    }

    backup->fitXYZ.resize(n);
    const hs::V3 originSkin = mToSkin.point(O);
    for (std::uint32_t k = 0; k < n; ++k) {
        const hs::V3 vHead = mToHead.point(backup->origXYZ[k]);
        const FitEval ev = EvaluatePoint(vHead, O, helmetBVH, headBVH, rim, hoodTrim, cfg);
        const hs::V3 dstSkin = ev.hide ? originSkin : mToSkin.point(ev.pos);
        backup->fitXYZ[k] = dstSkin;
        const std::size_t dst = std::size_t(startVert + k) * 4;
        fp[dst + 0] = dstSkin.x;
        fp[dst + 1] = dstSkin.y;
        fp[dst + 2] = dstSkin.z;
    }
}

void ReapplyDynFits(ActorState& st) {
    for (const auto& db : st.dynBackups) {
        if (!db.shape || db.fitXYZ.empty()) continue;
        auto& dyn = db.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard lock(dyn.lock);
        const std::uint32_t vc = db.shape->GetTrishapeRuntimeData().vertexCount;
        if (!dyn.dynamicData || dyn.dataSize < vc * 16u || db.offsetVert >= vc) continue;
        const std::size_t n = std::min<std::size_t>(db.fitXYZ.size(), vc - db.offsetVert);
        auto* fp = static_cast<float*>(dyn.dynamicData);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t dst = (db.offsetVert + k) * 4;
            fp[dst + 0] = db.fitXYZ[k].x;
            fp[dst + 1] = db.fitXYZ[k].y;
            fp[dst + 2] = db.fitXYZ[k].z;
        }
    }
}

enum class RestoreMode { Drop, Rehide, RehideIfHeadgear };

void RestoreVisibilityAndBackups(RE::Actor* actor, ActorState& st, RestoreMode mode, const char* why) {
    const std::size_t dynRestored = RestoreDynBackups(st, nullptr);
    if (st.dismBackups.empty() && st.unculledNodes.empty()) {
        if (dynRestored) spdlog::info("helmet: '{}' {}: {} extra-shape vertex backup(s) written back", ActorName(actor), why, dynRestored);
        return;
    }
    if (!actor) mode = RestoreMode::Drop;
    if (mode == RestoreMode::RehideIfHeadgear) {
        const bool hides = actor->Get3D(false) && InspectHeadgear(actor, nullptr).kind != HeadgearKind::None;
        mode = hides ? RestoreMode::Rehide : RestoreMode::Drop;
    }
    std::uint32_t rehid = 0, reculled = 0;
    if (mode == RestoreMode::Rehide) {
        for (const auto& db : st.dismBackups) {
            if (!db.dism) continue;
            auto& rd = db.dism->GetRuntimeData();
            for (std::size_t i = 0; i < db.slots.size(); ++i) {
                if (db.origVisible[i]) continue;

                if (i >= static_cast<std::size_t>(rd.numPartitions) || !rd.partitions || !rd.partitions[i].visible) continue;
                db.dism->UpdateDismemberPartion(db.slots[i], false);
                rd.partitions[i].visible = false;
                ++rehid;
            }
            rd.unk98 = db.origUnk98;
        }
        for (const auto& n : st.unculledNodes) {
            if (n && !n->GetAppCulled()) {
                n->SetAppCulled(true);
                ++reculled;
            }
        }
    }
    spdlog::info("helmet: '{}' {}: {} ({} partition record(s), {} un-culled node(s); {} partition(s) hidden again, "
                 "{} node(s) culled again, {} vertex backup(s) written back)",
                 ActorName(actor), why, mode == RestoreMode::Rehide ? "hair hidden again" : "records dropped without re-hiding",
                 st.dismBackups.size(), st.unculledNodes.size(), rehid, reculled, dynRestored);
    st.dismBackups.clear();
    st.unculledNodes.clear();
    if (rehid > 0) QueueReset3D(actor, rehid, why);
}

void RestoreState(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim* sim, ActorState& st,
                  RestoreMode mode, const char* why) {
    if (sim && sim->hasHelmetFit()) sim->clearHelmetFit();
    if (hairShape) {
        st.shapes.erase(hairShape);
        RestoreDynBackups(st, hairShape);
    } else {
        st.shapes.clear();
    }
    bool anyActive = false;
    for (const auto& [ptr, sfs] : st.shapes) {
        if (sfs.active) { anyActive = true; break; }
    }
    if (!anyActive) {
        RestoreVisibilityAndBackups(actor, st, mode, why);
    }
}

struct HelmetDebug {
    MeshBVH bvh;
    std::shared_ptr<const hs::HelmetShell> shell;
    std::vector<hs::V3> fit;
    std::vector<std::uint8_t> under;
    hs::V3 O{};
    float margin = 0.0f;
    std::chrono::steady_clock::time_point fitAt{}, nextAt{};
    int snaps = 0;
};
std::unordered_map<RE::FormID, HelmetDebug> g_helmetDbg;

std::filesystem::path HelmetDumpDir() {
    wchar_t* docs = nullptr;
    std::filesystem::path dir;
    if (::SHGetKnownFolderPath(FOLDERID_Documents, KF_FLAG_DEFAULT, nullptr, &docs) == S_OK && docs)
        dir = std::filesystem::path(docs) / "My Games" / "Skyrim Special Edition" / "SKSE";
    if (docs) ::CoTaskMemFree(docs);
    return dir;
}

void DbgChunk(std::vector<std::uint8_t>& out, const char* tag, const void* data, std::size_t bytes) {
    const std::uint32_t n = std::uint32_t(bytes);
    out.insert(out.end(), tag, tag + 4);
    out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(&n), reinterpret_cast<const std::uint8_t*>(&n) + 4);
    if (bytes) out.insert(out.end(), static_cast<const std::uint8_t*>(data), static_cast<const std::uint8_t*>(data) + bytes);
}

void DbgTris(std::vector<std::uint8_t>& out, const char* tag, const std::vector<Tri>& tris) {
    std::vector<float> f;
    f.reserve(tris.size() * 9);
    for (const Tri& t : tris)
        for (const hs::V3& v : {t.a, t.b, t.c}) { f.push_back(v.x); f.push_back(v.y); f.push_back(v.z); }
    DbgChunk(out, tag, f.data(), f.size() * 4);
}

void HelmetDebugFit(RE::Actor* actor, RE::NiAVObject* headNode, const hs::StrandSim& sim, const MeshBVH& helmetBVH,
                    const MeshBVH& headBVH, const hs::V3& O, float margin, const std::vector<hs::V3>& vhead,
                    const std::vector<hs::V3>& fitHead, const std::vector<float>& tuck, const std::vector<std::uint8_t>& hide,
                    const hs::M34& hairToHead) {
    const auto dir = HelmetDumpDir();
    if (dir.empty()) return;
    std::vector<std::uint8_t> bin;
    DbgTris(bin, "HTRI", helmetBVH.tris());
    DbgTris(bin, "FTRI", headBVH.tris());
    const float orig[4] = {O.x, O.y, O.z, margin};
    DbgChunk(bin, "ORIG", orig, sizeof(orig));
    const std::uint32_t lay[2] = {sim.layout().strands, sim.layout().points};
    DbgChunk(bin, "LAYT", lay, sizeof(lay));
    DbgChunk(bin, "VHED", vhead.data(), vhead.size() * sizeof(hs::V3));
    DbgChunk(bin, "FITP", fitHead.data(), fitHead.size() * sizeof(hs::V3));
    DbgChunk(bin, "TUCK", tuck.data(), tuck.size() * 4);
    DbgChunk(bin, "HIDE", hide.data(), hide.size());
    {
        std::vector<hs::V3> rv(sim.vertexCount());
        const auto& rest = sim.restVerts();
        for (std::size_t v = 0; v < rv.size() && v < rest.size(); ++v) rv[v] = hairToHead.point(rest[v]);
        DbgChunk(bin, "RVTX", rv.data(), rv.size() * sizeof(hs::V3));
    }
    {
        std::vector<float> m;
        for (const hs::M34& x : {hairToHead, ToM34(headNode->world)})
            for (const auto& r : x.m)
                for (float v : r) m.push_back(v);
        DbgChunk(bin, "MATS", m.data(), m.size() * 4);
    }
    const std::string base = std::format("HairStrands_helmet_{:08X}", actor->GetFormID());
    std::ofstream f(dir / (base + "_fit.bin"), std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    std::ofstream live(dir / (base + "_live.bin"), std::ios::binary | std::ios::trunc);
    auto& d = g_helmetDbg[actor->GetFormID()];
    d.bvh = helmetBVH;
    d.shell.reset();
    d.O = O;
    d.margin = margin;
    d.fitAt = std::chrono::steady_clock::now();
    d.nextAt = d.fitAt + std::chrono::milliseconds(500);
    d.snaps = 0;
    d.fit = fitHead;
    d.under.clear();
    spdlog::info("helmet dump: '{}' fit {} ({} KB)", ActorName(actor), bool(f) ? "written" : "NOT written", bin.size() / 1024);
}

void HelmetDebugSnapshot(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, const hs::StrandSim& sim, RE::NiAVObject* root) {
    auto it = g_helmetDbg.find(actor->GetFormID());
    if (it == g_helmetDbg.end()) return;
    HelmetDebug& d = it->second;
    const auto now = std::chrono::steady_clock::now();
    if (!d.shell || d.snaps >= 40 || now < d.nextAt) return;
    d.nextAt = now + std::chrono::seconds(1);
    auto* headNode = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
    auto* si = hairShape->GetGeometryRuntimeData().skinInstance.get();
    if (!headNode || !si || !si->skinData || !si->bones) return;
    const std::uint32_t nb = si->skinData->GetBoneCount();
    std::vector<hs::M34> mats(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        if (!si->bones[b]) return;
        mats[b] = ToM34(si->bones[b]->world * si->skinData->GetBoneDataSkinToBone(b));
    }
    const hs::M34 toHead = ToM34(headNode->world.Invert());
    const std::uint32_t S = sim.layout().strands, P = sim.layout().points, NV = sim.vertexCount();
    std::vector<hs::V3> hv(NV);
    {
        std::vector<float> buf((std::size_t(NV) + sim.layout().extra) * 4, 0.0f);
        const std::vector<hs::Capsule> noCols;
        const hs::WriteGuard wg{&mats, &noCols, nullptr, 0.3f, 0.15f};
        sim.write(buf.data(), &wg);
        const float* fp = buf.data();
        const auto& skin = sim.pointSkin();
        for (std::uint32_t v = 0; v < NV; ++v) {
            const hs::PointSkin& sk = skin[v / 2];
            hs::M34 m = hs::M34::zero();
            float ws = 0.0f;
            for (int k = 0; k < 4; ++k)
                if (sk.w[k] > 0.0f && sk.bone[k] < nb) { m.addScaled(mats[sk.bone[k]], sk.w[k]); ws += sk.w[k]; }
            if (ws < 1e-4f) continue;
            hv[v] = toHead.point(m.point({fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]}));
        }
    }

    const float oc = hs::ShellOptions{}.outClear;
    auto exposed = [&](const hs::V3& x) {
        hs::HelmetShell::Q q;
        return d.shell->query(x, q) && q.r > q.out - oc + 0.05f;
    };
    std::size_t expC = 0, expM = 0, expE = 0, strandsX = 0, bySide[3] = {0, 0, 0}, expUnder = 0;
    std::size_t exposedCrown = 0;
    const auto& sides = sim.shellSides();
    if (d.under.size() != d.fit.size()) {
        d.under.assign(d.fit.size(), 0);
        for (std::size_t i = 0; i < d.fit.size(); ++i) {
            hs::HelmetShell::Q q;
            d.under[i] = d.shell->query(d.fit[i], q) && d.shell->entersUnder(q) ? 1 : 0;
        }
    }
    for (std::uint32_t s = 0; s < S; ++s) {
        bool any = false;
        for (std::uint32_t j = 0; j < P; ++j) {
            const std::size_t i = std::size_t(s) * P + j;
            const hs::V3 a = hv[2 * i], b = hv[2 * i + 1], c = (a + b) * 0.5f;
            const bool ec = exposed(c);
            const int ee = int(exposed(a)) + int(exposed(b));
            const hs::V3 ray = c - d.shell->origin();
            if ((ec || ee) && ray.z >= 0.5f * hs::len(ray) && hs::dot(b - a, b - a) > 1.e-10f) ++exposedCrown;
            if (!j) continue;
            const hs::V3 c0 = (hv[2 * (i - 1)] + hv[2 * (i - 1) + 1]) * 0.5f;
            const bool em = exposed((c0 + c) * 0.5f);
            expC += ec; expM += em; expE += std::size_t(ee);
            if (ec && i < sides.size() && sides[i] < 3) ++bySide[sides[i]];
            if (ec && i < d.under.size() && d.under[i]) ++expUnder;
            any |= ec || em || ee > 0;
        }
        strandsX += any;
    }
    const float tSec = std::chrono::duration<float>(now - d.fitAt).count();
    std::vector<std::uint8_t> bin;
    struct { float t; std::uint32_t k; } hdr{tSec, std::uint32_t(d.snaps)};
    DbgChunk(bin, "SNAP", &hdr, sizeof(hdr));
    DbgChunk(bin, "DRAW", hv.data(), hv.size() * sizeof(hs::V3));
    const auto dir = HelmetDumpDir();
    if (!dir.empty()) {
        std::ofstream f(dir / std::format("HairStrands_helmet_{:08X}_live.bin", actor->GetFormID()), std::ios::binary | std::ios::app);
        f.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    }
    const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - now).count();
    const hs::Stats& stt = sim.stats();
    spdlog::info("helmet dump: '{}' snapshot {} at {:.1f} s: on top of the helmet {} strand points, {} segment midpoints, {} ribbon "
                 "edges in {} strands; shell in the solver {} (last step: {} points moved, largest move {:.2f}, {:.3f} ms thread "
                 "time; the step {:.2f} ms); of the points: fitted under the shell {}, kept under {}, kept outside {}, free {}; {:.1f} ms, "
                 "exposed crown rows with width {}",
                 ActorName(actor), d.snaps, tSec, expC, expM, expE, strandsX, sim.hasHelmetShell() ? "yes" : "no", stt.shellMoved,
                 stt.maxPushShell, stt.msShell, stt.msStep, expUnder, bySide[1], bySide[2], bySide[0], ms, exposedCrown);
    ++d.snaps;
}

void PollShell(RE::Actor* actor, ShapeFitState& sfs, hs::StrandSim& sim, const Config& cfg) {
    if (!cfg.helmetShell && sim.hasHelmetShell()) {
        sim.clearHelmetShell();
        spdlog::info("helmet shell for '{}': off (bHelmetShell=0)", ActorName(actor));
    }
    if (!sfs.shellJob || !sfs.shellJob->done.load(std::memory_order_acquire)) return;
    const std::shared_ptr<hs::ShellJob> job = std::move(sfs.shellJob);
    sfs.shellJob.reset();
    const hs::ShellInfo& in = job->info;
    if (!job->shell) {
        spdlog::info("helmet shell for '{}': not built ({}); the fit alone keeps the hair under it", ActorName(actor),
                     in.err.empty() ? "unknown" : in.err);
        return;
    }
    if (cfg.helmetShell) sim.setHelmetShell(job->shell, sfs.shellToSkin);
    if (auto it = g_helmetDbg.find(actor->GetFormID()); it != g_helmetDbg.end()) it->second.shell = job->shell;

    spdlog::info("helmet shell for '{}': {} helmet / {} face triangles, {} of {} ray cells under a visible surface ({} with "
                 "surfaces only inside the head, {} in side openings closed; strand points fitted under those {}, fitted "
                 "along their strand past an edge {}), {} KB, baked in {:.1f} ms on {} thread(s); {}",
                 ActorName(actor), in.tris, in.headTris, in.covered, in.rays, in.hiddenOnly, in.closed,
                 cfg.helmetShell ? sim.openRefit() : 0u, cfg.helmetShell ? sim.exitRefit() : 0u, job->shell->bytes() / 1024,
                 in.ms, in.threads, cfg.helmetShell ? "in use" : "not used (bHelmetShell=0)");
}

struct KeptCut {
    std::vector<std::uint8_t> gone;
    std::vector<hs::KeptLeft> left;
    std::vector<std::int32_t> endOf;
};
KeptCut HideCutPieces(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, const hs::StrandSim& sim, ShapeFitState& sfs,
                      std::uint64_t sig, const std::vector<hs::V3>& kHead, const std::vector<hs::V3>& Vhead, const hs::V3& O,
                      const MeshBVH& helmetBVH, const MeshBVH& headBVH, std::vector<std::uint8_t>& hide) {
    KeptCut cut;
    const auto& L = sim.layout();
    std::uint64_t key = 1469598103934665603ull;
    for (const hs::V3& v : sim.keptRest())
        for (const float f : {v.x, v.y, v.z}) key = (key ^ std::bit_cast<std::uint32_t>(f)) * 1099511628211ull;
    if (sfs.keptPieces.of.size() != kHead.size() || sfs.keptKey != key) {
        std::vector<std::uint32_t> tris;
        sfs.keptKey = key;
        sfs.keptGone.clear();
        if (L.extra > L.cap && !ReadKeptTriangles(hairShape, sim.vertexCount(), L.extra, tris)) {
            sfs.keptPieces = {};
            if (!sfs.keptReadFailed) spdlog::warn("helmet: '{}': missing kept triangles, retrying at next fit", ActorName(actor));
            sfs.keptReadFailed = true;
            return cut;
        }
        sfs.keptReadFailed = false;
        if (L.extra <= L.cap || !hs::findKeptPieces(kHead, L.cap, tris, sfs.keptPieces)) {
            sfs.keptPieces = {};
            sfs.keptPieces.of.assign(kHead.size(), -1);
            sfs.keptPieces.area.assign(kHead.size(), 0.0f);
        }
    }
    const hs::KeptPieces& p = sfs.keptPieces;
    if (p.count == 0) return cut;
    auto metal = [&](const hs::V3& from, const hs::V3& dir, float reach, float& t) {
        return helmetBVH.intersectClosest(from, dir, reach, t);
    };
    auto off = [&](const hs::V3& v) {
        const hs::V3 ro{O.x, O.y, std::min(O.z, v.z)};
        const float l = hs::len(v - ro);
        float t = 0.0f;
        if (l < 1e-3f || headBVH.empty() || !headBVH.intersectFarthest(ro, (v - ro) * (1.0f / l), l + 4.0f, t)) return l;
        return l - t;
    };
    cut.left = hs::keptLeft(p, kHead, hs::keptOpen(p, kHead, O, metal), cut.endOf);
    if (cut.left.size() != p.count) return {};
    const bool known = sfs.keptGoneSig == sig && sfs.keptGone.size() == p.count;
    cut.gone.assign(p.count, 0);
    std::uint32_t n = 0;
    for (std::uint32_t i = 0; i < p.count; ++i)
        n += cut.gone[i] = hs::keptSlab(p, i, cut.left[i], kHead, cut.endOf, O, Vhead, L.strands, L.points, known && sfs.keptGone[i], off) ? 1 : 0;
    sfs.keptGone = cut.gone;
    sfs.keptGoneSig = sig;
    if (n) {
        const std::uint32_t with = hs::hideWithKept(
            p, cut.gone, kHead, Vhead, L.strands, L.points,
            [&](const hs::V3& v) {
                const hs::V3 ro{O.x, O.y, std::min(O.z, v.z)};
                const float l = hs::len(v - ro);
                float t = 0.0f;
                return l > 1e-3f && !metal(ro, (v - ro) * (1.0f / l), 60.0f, t);
            },
            off, hide);
        spdlog::info("helmet: '{}': {} of {} pieces of the kept cards hidden whole (only a slab left below the rim), {} strands with them",
                     ActorName(actor), n, p.count, with);
    }
    return cut;
}

}

void RegisterEvents() {
    if (g_registered) return;
    if (auto* src = RE::ScriptEventSourceHolder::GetSingleton()) {
        src->AddEventSink<RE::TESEquipEvent>(&g_equipSink);
        g_registered = true;
        spdlog::info("helmet: TESEquipEvent sink registered");
    }
}

RE::TESObjectARMO* WornArmor(RE::Actor* actor, Slot slot) {
    static constexpr std::array<Slot, 5> kSlots{Slot::kHead, Slot::kHair, Slot::kLongHair, Slot::kCirclet, Slot::kBody};
    if (!actor) return nullptr;
    const std::size_t k = std::size_t(std::find(kSlots.begin(), kSlots.end(), slot) - kSlots.begin());
    if (k >= kSlots.size()) return actor->GetWornArmor(slot, false);
    using namespace std::chrono_literals;
    const RE::FormID id = actor->GetFormID();
    const std::uint32_t epoch = GetEquipEpoch(id);
    const auto now = std::chrono::steady_clock::now();
    Worn w;
    w.changed = now;
    {
        std::lock_guard lock(g_wornMutex);
        if (auto it = g_worn.find(id); it != g_worn.end() && it->second.actor == actor && it->second.epoch == epoch) {
            const auto keep = now - it->second.changed < 500ms ? 4ms : 250ms;
            if (now - it->second.read < keep) return it->second.item[k];
            w.changed = it->second.changed;
        }
    }
    w.actor = actor;
    w.epoch = epoch;
    w.read = now;
    for (const auto& [object, data] : actor->GetInventory([](RE::TESBoundObject& o) { return o.IsArmor(); }, false)) {
        if (data.first <= 0 || !data.second || !data.second->IsWorn()) continue;
        auto* armor = object->As<RE::TESObjectARMO>();
        for (std::size_t i = 0; armor && i < kSlots.size(); ++i)
            if (!w.item[i] && armor->HasPartOf(kSlots[i])) w.item[i] = armor;
    }
    std::lock_guard lock(g_wornMutex);
    if (g_worn.size() > 256) g_worn.clear();
    g_worn[id] = w;
    return w.item[k];
}

bool VisibleHairHelmet(RE::Actor* actor, const Config& cfg) {
    auto* item = WornArmor(actor, Slot::kHair);
    if (!item) return false;
    auto hg = InspectHeadgear(actor, &cfg);
    if (hg.kind != HeadgearKind::Open || hg.isHood || hg.hasBodySlot) return false;
    hg.armors = {item};
    auto* ui = RE::UI::GetSingleton();
    return InspectHeadgear3D(actor, hg, ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME)).anyDrawn;
}

bool HasOpenHeadgear(RE::Actor* actor, const Config& cfg) {
    if (!cfg.helmetHair || !actor) return false;
    const HeadgearInfo info = InspectHeadgear(actor, &cfg);
    if (info.kind != HeadgearKind::Open) return false;
    if (cfg.helmetHoodMode == 0) {
        auto it = g_actors.find(actor->GetFormID());
        if (it != g_actors.end() && it->second.autoHoodSig == info.sig &&
            it->second.autoHoodEpoch == g_globalEpoch.load(std::memory_order_relaxed)) {
            return false;
        }
    }
    return true;
}

int HeadgearShelterClass(RE::Actor* actor) {
    return InspectHeadgear(actor, nullptr).shelterClass;
}

bool HeadgearHidesHair(RE::Actor* actor) {
    if (!actor) return false;
    auto* race = actor->GetRace();
    static constexpr Slot kSlots[4] = {Slot::kHead, Slot::kHair, Slot::kLongHair, Slot::kCirclet};
    std::uint32_t mask = 0;
    for (Slot s : kSlots) {
        auto* a = WornArmor(actor, s);
        if (!a) continue;
        mask |= a->GetSlotMask().underlying();
        for (auto* arma : a->armorAddons)
            if (arma && (!race || arma->IsValidRace(race))) mask |= arma->GetSlotMask().underlying();
    }
    return (mask & static_cast<std::uint32_t>(Slot::kHair)) != 0;
}

bool HoodHidesHair(RE::Actor* actor, const Config& cfg) {
    if (!actor || cfg.helmetHoodMode != 0) return false;
    const HeadgearInfo info = InspectHeadgear(actor, &cfg);
    if (info.kind == HeadgearKind::Closed) return info.isHood && info.hairItemMask != 0;
    if (info.kind != HeadgearKind::Open || !cfg.helmetHair) return false;
    auto it = g_actors.find(actor->GetFormID());
    return it != g_actors.end() && it->second.autoHoodSig == info.sig &&
           it->second.autoHoodEpoch == g_globalEpoch.load(std::memory_order_relaxed);
}

bool HairShapeHidden(RE::BSGeometry* shape, bool sharedParent) {
    if (!shape) return true;
    if (shape->GetAppCulled() || shape->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return true;
    int depth = 0;
    for (RE::NiAVObject* p = sharedParent ? nullptr : shape->parent; p && depth < 16; p = p->parent, ++depth) {
        if (netimmerse_cast<RE::BSFadeNode*>(p)) break;
        const char* nm = p->name.c_str();
        if (nm && _stricmp(nm, "skeleton.nif") == 0) break;
        if (p->GetAppCulled() || p->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return true;
        if (netimmerse_cast<RE::BSFaceGenNiNode*>(p)) break;
    }
    auto* dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(shape->GetGeometryRuntimeData().skinInstance.get());
    if (!dism) return false;
    const auto& rd = dism->GetRuntimeData();
    if (rd.numPartitions <= 0 || !rd.partitions) return false;
    for (std::int32_t i = 0; i < rd.numPartitions; ++i)
        if (!rd.partitions[i].visible) return true;
    return false;
}

std::uint32_t HideLikeHeadgear(RE::Actor* actor, RE::NiAVObject* piece) {
    if (!actor || !piece) return 0;
    const HeadgearInfo info = InspectHeadgear(actor, nullptr);
    const std::uint32_t mask = info.hairItemMask;
    if (!(mask & static_cast<std::uint32_t>(Slot::kHair))) return 0;
    std::uint32_t hid = 0;
    RE::BSVisit::TraverseScenegraphGeometries(piece, [&](RE::BSGeometry* g) {
        auto* dism = g ? netimmerse_cast<RE::BSDismemberSkinInstance*>(g->GetGeometryRuntimeData().skinInstance.get()) : nullptr;
        if (!dism) return RE::BSVisit::BSVisitControl::kContinue;
        auto& rd = dism->GetRuntimeData();
        if (rd.numPartitions <= 0 || !rd.partitions) return RE::BSVisit::BSVisitControl::kContinue;
        for (std::int32_t i = 0; i < rd.numPartitions; ++i) {
            const int b = BipedIndexOfPartition(rd.partitions[i].slot);
            if (b < 0 || !(mask & (1u << b)) || !rd.partitions[i].visible) continue;
            dism->UpdateDismemberPartion(rd.partitions[i].slot, false);
            rd.partitions[i].visible = false;
            ++hid;
        }
        return RE::BSVisit::BSVisitControl::kContinue;
    });
    return hid;
}

std::uint32_t PlayerHeadEquipSerial() {
    return g_playerHeadSerial.load(std::memory_order_relaxed);
}

void SetGpuReadThread(unsigned long tid) { g_gpuReadTid.store(tid, std::memory_order_relaxed); }

void SyncActor(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim& sim,
               const Config& cfg, bool forceRebuild) {
    if (!actor || !hairShape) return;
    auto* root = actor->Get3D(false);
    if (!root) return;
    const RE::FormID id = actor->GetFormID();
    auto& st = g_actors[id];
    if (st.root3d != root) {
        const bool had = st.root3d && HasRecords(st);
        const std::size_t restored = RestoreDynBackups(st, nullptr);
        if (had)
            spdlog::info("helmet: '{}' has a new 3D tree: {} vertex backup(s) written back, visibility records dropped",
                         ActorName(actor), restored);
        st.dismBackups.clear();
        st.unculledNodes.clear();
        st.shapes.clear();
        st.hoodHid.clear();
        st.hoodKey = 0;
        st.hoodLogged = false;
        st.root3d = root;
    }
    auto& sfs = st.shapes[hairShape];
    sfs.hairShape = hairShape;
    auto anyState = [&] { return sfs.active || sim.hasHelmetFit() || HasRecords(st); };

    if (!cfg.helmetHair) {
        ReleaseHoodHide(actor, st, "helmet hair switched off");
        if (anyState()) RestoreState(actor, hairShape, &sim, st, RestoreMode::RehideIfHeadgear, "helmet hair switched off");
        return;
    }

    const HeadgearInfo hg = InspectHeadgear(actor, &cfg);
    if (hg.kind != HeadgearKind::Open) {
        if (anyState()) {
            if (hg.kind == HeadgearKind::Closed) RestoreState(actor, hairShape, &sim, st, RestoreMode::Rehide, "closed headgear or hidden hood");
            else RestoreState(actor, hairShape, &sim, st, RestoreMode::Drop, "headgear off");
        }

        if (hg.kind == HeadgearKind::Closed && hg.isHood && cfg.helmetHoodMode == 0)
            HideUnderHood(actor, hairShape, st, hg.hairItemMask, hg.hasBodySlot ? "hooded robes" : "named or made as a hood");
        else
            ReleaseHoodHide(actor, st, hg.kind == HeadgearKind::None ? "headgear off" : "closed headgear");
        return;
    }
    bool inRaceMenu = false;
    if (actor->IsPlayerRef()) {
        auto* ui = RE::UI::GetSingleton();
        inRaceMenu = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    }

    const Gear3DState g3 = InspectHeadgear3D(actor, hg, inRaceMenu);
    if (g3.anyLoaded && !g3.anyDrawn) {
        if (inRaceMenu) {
            static std::uint64_t s_rmCulledSig = 0;
            static std::chrono::steady_clock::time_point s_rmCulledAt{};
            const auto now = std::chrono::steady_clock::now();
            if (s_rmCulledSig != hg.sig || now - s_rmCulledAt > std::chrono::seconds(10)) {
                const bool again = s_rmCulledSig == hg.sig;
                s_rmCulledSig = hg.sig;
                s_rmCulledAt = now;
                spdlog::info("helmet: '{}' headgear hidden/culled in RaceMenu (sig {:016x}){}; hair left unfitted: {}",
                             ActorName(actor), hg.sig, again ? ", still" : "", DescribeHeadgear3D(actor, hg));
            }
        }
        if (anyState()) RestoreState(actor, hairShape, &sim, st, RestoreMode::Drop,
                                     inRaceMenu ? "headgear hidden in RaceMenu" : "headgear hidden (helmet toggle)");
        return;
    }

    const std::uint32_t epoch = g_globalEpoch.load(std::memory_order_relaxed);

    if (cfg.helmetHoodMode == 0 && !forceRebuild && st.autoHoodSig == hg.sig && st.autoHoodEpoch == epoch) {
        if (anyState()) RestoreState(actor, hairShape, &sim, st, RestoreMode::Rehide, "hood (found by its shape)");
        HideUnderHood(actor, hairShape, st, hg.hairItemMask, "found by its shape");
        return;
    }
    ReleaseHoodHide(actor, st, "open headgear");

    const std::uint32_t equipEpoch = GetEquipEpoch(id);
    const std::uint64_t gear3d = g3.fingerprint;
    const auto now = std::chrono::steady_clock::now();
    bool needBuild = forceRebuild || !sfs.active || !sim.hasHelmetFit() || sfs.builtEquipEpoch != equipEpoch ||
                     sfs.builtSig != hg.sig || sfs.builtEpoch != epoch || sfs.builtGear3d != gear3d;
    const bool sameAsFailed = sfs.failCount > 0 && sfs.failSig == hg.sig && sfs.failEpoch == epoch &&
                              sfs.failEquipEpoch == equipEpoch && sfs.failGear3d == gear3d;
    if (needBuild && !forceRebuild && sameAsFailed && (sfs.failCount >= kMaxFitTries || now < sfs.nextTry)) {
        needBuild = false;
    }
    if (!needBuild) {
        if (sfs.active) {
            EnsureVisible(actor, hairShape, st);
            ReapplyDynFits(st);
            PollShell(actor, sfs, sim, cfg);
        }
        if (sfs.active && cfg.helmetDump && id == 0x14) HelmetDebugSnapshot(actor, hairShape, sim, root);
        return;
    }

    auto fail = [&](const char* why) {
        sfs.failCount = sameAsFailed ? sfs.failCount + 1 : 1;
        sfs.failSig = hg.sig;
        sfs.failEpoch = epoch;
        sfs.failEquipEpoch = equipEpoch;
        sfs.failGear3d = gear3d;
        sfs.nextTry = now + std::chrono::milliseconds(kFitRetryMs[std::size_t(std::min(sfs.failCount, kMaxFitTries) - 1)]);
        if (sfs.failCount == 1) {
            spdlog::info("helmet: cannot fit '{}' yet ({}); retrying", ActorName(actor), why);
        } else if (sfs.failCount >= kMaxFitTries) {
            spdlog::info("helmet: gave up fitting '{}' after {} tries ({}); waiting for the next equip or 3D change",
                         ActorName(actor), sfs.failCount, why);

            if (sfs.active && (sfs.builtSig != hg.sig || sfs.builtEpoch != epoch || sfs.builtGear3d != gear3d)) {
                const ShapeFitState failed = sfs;
                const RestoreMode rm = (sfs.builtSig == hg.sig && gear3d == 1469598103934665603ull)
                                           ? RestoreMode::Drop
                                           : RestoreMode::Rehide;
                RestoreState(actor, hairShape, &sim, st, rm, "helmet mesh unreadable");
                auto& kept = st.shapes[hairShape];
                kept = failed;
                kept.active = false;
                kept.builtSig = 0;
            }
        }
    };

    auto* headNode = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
    if (!headNode) { fail("no head bone"); return; }

    MeshBVH helmetBVH;
    if (!ExtractHelmetMesh(actor, hg, headNode, helmetBVH, inRaceMenu)) {
        fail("no helmet triangles: 3D not loaded yet or unreadable");
        return;
    }
    if (sfs.failCount > 0) spdlog::info("helmet: '{}' fitted after {} failed tries", ActorName(actor), sfs.failCount);
    sfs.failCount = 0;

    const bool isHood = hg.isHood || (!hg.isExplicitHelmet && helmetBVH.min().z < -20.0f);
    if (isHood && cfg.helmetHoodMode == 0) {
        st.autoHoodSig = hg.sig;
        st.autoHoodEpoch = epoch;
        spdlog::info("helmet: '{}' wears a hood (found by its shape, down to z {:.1f}): hair stays hidden (hood mode 0)",
                     ActorName(actor), helmetBVH.min().z);
        RestoreState(actor, hairShape, &sim, st, RestoreMode::Rehide, "hood (found by its shape)");
        HideUnderHood(actor, hairShape, st, hg.hairItemMask, "found by its shape");
        return;
    }

    MeshBVH headBVH;
    hs::V3 O{0.0f, 0.0f, 3.5f};
    if (!ExtractHeadSkullMesh(actor, headNode, headBVH, O)) {
        O = {0.0f, 1.5f, 3.0f};
    }

    const bool hoodTrim = isHood && cfg.helmetHoodMode == 1;
    RimProfile rim;
    if (!hoodTrim) rim.build(helmetBVH, O);

    hs::M34 hairToHead;
    if (!ComputeSkinToHead(hairShape, headNode, hairToHead)) { fail("no hair skin transform"); return; }
    const hs::M34 headToHairSkin = InvertRigid(hairToHead);
    const hs::V3 originSkin = headToHairSkin.point(O);

    const auto& restC = sim.restCenters();
    const std::uint32_t S = sim.layout().strands, P = sim.layout().points;
    const std::size_t N = std::size_t(S) * P;
    if (restC.size() != N) { fail("rest size mismatch"); return; }
    const float margin = std::max(cfg.helmetMargin, 0.0f);

    std::vector<hs::V3> Vhead(N);
    for (std::size_t i = 0; i < N; ++i) Vhead[i] = hairToHead.point(restC[i]);

    if (!hoodTrim) {
        for (std::size_t i = 0; i < N; ++i) {
            const hs::V3& V = Vhead[i];
            const int bin = RimProfile::BinFor(V, O);
            if (!rim.valid[bin]) continue;
            if (V.z < rim.rimZ[bin] || V.z > rim.rimZ[bin] + 4.5f) continue;
            const hs::V3 ro{O.x, O.y, std::min(O.z, V.z)};
            const hs::V3 dv = V - ro;
            const float distV = hs::len(dv);
            if (distV < 1e-3f) continue;
            const hs::V3 dir = dv * (1.0f / distV);
            float tHit = 0.0f;
            if (helmetBVH.intersectClosest(ro, dir, distV + margin, tHit)) {
                float tHead = 0.0f;
                const bool hasHead = !headBVH.empty() && headBVH.intersectFarthest(ro, dir, distV + 4.0f, tHead);
                const float tFit = FitTuckRadius(tHit, tHead, hasHead, distV, margin);
                const float push = std::max(0.0f, distV - tFit);
                rim.pushAtRim[bin] = std::max(rim.pushAtRim[bin], push);
            }
        }
    }

    std::vector<hs::V3> deltaSkin(N);
    std::vector<float> tuck(N, 0.0f);
    std::vector<std::uint8_t> hide(N, 0);
    std::vector<std::uint8_t> crown(N, 0);
    std::vector<std::uint8_t> opening(hoodTrim ? N : 0, 0);
    std::size_t pinnedCount = 0, partCount = 0, hiddenCount = 0;
    float deepest = 0.0f;
    const bool dbg = cfg.helmetDump && id == 0x14;
    std::vector<hs::V3> fitHead(dbg ? N : 0);
    for (std::size_t i = 0; i < N; ++i) {
        const FitEval ev = EvaluatePoint(Vhead[i], O, helmetBVH, headBVH, rim, hoodTrim, cfg, true);
        if (dbg) fitHead[i] = ev.pos;
        tuck[i] = ev.tuck;
        hide[i] = ev.hide ? 1 : 0;
        crown[i] = ev.crown ? hs::StrandSim::kCoveredCrown : 0;
        if (ev.brow) {
            opening[i] = ev.opening;
            crown[i] |= hs::StrandSim::kHoodBrow;
        }
        if (ev.hide) {
            deltaSkin[i] = {};
            ++hiddenCount;
        } else {
            const hs::V3 fitSkin = headToHairSkin.point(ev.pos);
            deltaSkin[i] = fitSkin - restC[i];
            deepest = std::max(deepest, ev.push);
            if (ev.tuck >= 0.99f) ++pinnedCount;
            else if (ev.tuck > 0.01f) ++partCount;
        }
    }

    if (hoodTrim) {
        for (std::size_t i = 0; i < N; ++i) {
            if (!(crown[i] & hs::StrandSim::kHoodBrow) || opening[i]) continue;
            const std::size_t j = i % P;
            if ((j && opening[i - 1]) || (j + 1 < P && opening[i + 1]))
                crown[i] = hs::StrandSim::kHoodBrow;
            else
                crown[i] &= hs::StrandSim::kCoveredCrown;
        }

        const auto& ribbon = sim.restVerts();
        if (P >= 3 && ribbon.size() >= 2 * N) {
            auto width = [&](std::size_t i) { return hs::len(ribbon[2*i + 1] - ribbon[2*i]); };
            for (std::size_t first = 0; first < N; first += P) {
                if (!opening[first] || width(first) >= 0.25f * width(first + 1)) continue;
                const std::size_t lip = first + (opening[first + 1] ? 2 : 1);
                if (opening[lip] || !(crown[lip] & hs::StrandSim::kHoodBrow)) continue;
                const hs::V3 run = Vhead[lip] - Vhead[first];
                if (run.z < -0.15f * hs::len(run) || run.y >= 0.0f) continue;
                for (std::size_t i = first; i <= lip; ++i) crown[i] |= hs::StrandSim::kCoveredCrown;
            }
        }
    }

    const std::uint32_t strandVerts = sim.vertexCount();
    const bool simOwnsKept = sim.layout().extra > 0 && sim.keptRest().size() == sim.layout().extra;
    const auto& kRest = sim.keptRest();
    const std::size_t K = simOwnsKept ? kRest.size() : 0;
    std::vector<hs::V3> kDelta(K), kHead(K), kPos(K);
    std::vector<float> kTuck(K, 0.0f), kPush(K, 0.0f);
    std::vector<std::uint8_t> kHide(K, 0);
    for (std::size_t k = 0; k < K; ++k) {
        kHead[k] = hairToHead.point(kRest[k]);
        const FitEval ev = EvaluatePoint(kHead[k], O, helmetBVH, headBVH, rim, hoodTrim, cfg);
        kPos[k] = ev.hide ? kHead[k] : ev.pos;
        kPush[k] = ev.push;
        kTuck[k] = ev.tuck;
        kHide[k] = ev.hide ? 1 : 0;
        if (!ev.hide) {
            const hs::V3 fitSkin = headToHairSkin.point(ev.pos);
            kDelta[k] = fitSkin - kRest[k];
        }
    }

    std::vector<std::uint32_t> braidTufts;
    const auto keptStart = std::chrono::steady_clock::now();
    if (K && !hoodTrim) {
        const KeptCut cut = HideCutPieces(actor, hairShape, sim, sfs, hg.sig, kHead, Vhead, O, helmetBVH, headBVH, hide);
        if (!cut.gone.empty()) {
            auto skin = [&](const hs::V3& from, const hs::V3& dir, float reach, float& t) {
                return !headBVH.empty() && headBVH.intersectFarthest(from, dir, reach, t);
            };
            const std::vector<float> own = kPush;
            std::vector<std::uint8_t> led(K, 0);
            const std::uint32_t ends = hs::leadKeptEnds(sfs.keptPieces, kHead, cut.endOf, cut.left, cut.gone, O, skin, kPos, kPush);
            for (std::size_t k = 0; k < K; ++k) {
                if (kPush[k] > own[k]) {
                    led[k] = 1;
                    kTuck[k] = std::max(kTuck[k], TuckFromDepth(kPush[k], margin));
                    kDelta[k] = headToHairSkin.point(kPos[k]) - kRest[k];
                }
                if (sfs.keptPieces.of[k] >= 0 && cut.gone[std::size_t(sfs.keptPieces.of[k])]) kHide[k] = 1;
            }
            if (ends)
                hs::rideKept(kHead, kPos, led, Vhead, S, P, O, skin, [&](std::size_t i, const hs::V3& v) {
                    if (i % P == 0 && !hide[i]) braidTufts.push_back(std::uint32_t(i / P));
                    if (!hide[i]) deltaSkin[i] = headToHairSkin.point(v) - restC[i];
                });
        }
    }
    const float keptMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - keptStart).count();
    if (dbg) spdlog::info("helmet dump: {} rows under the crown", std::count(crown.begin(), crown.end(), std::uint8_t{1}));
    sim.setHelmetFit(deltaSkin, tuck, hide, originSkin, braidTufts, std::move(crown));
    if (simOwnsKept) {
        sim.setKeptHelmetFit(kDelta, kTuck, kHide);

        auto& dyn = hairShape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard lock(dyn.lock);
        const std::uint32_t vc = hairShape->GetTrishapeRuntimeData().vertexCount;
        if (dyn.dynamicData && strandVerts + K <= vc && dyn.dataSize >= std::size_t(strandVerts + K) * 16u) {
            auto* fp = static_cast<float*>(dyn.dynamicData);
            for (std::size_t k = 0; k < K; ++k) {
                const hs::V3 p = kHide[k] ? originSkin : (kRest[k] + kDelta[k]);
                if (!hs::finite(p)) continue;
                const std::size_t dst = (strandVerts + k) * 4;
                fp[dst + 0] = p.x;
                fp[dst + 1] = p.y;
                fp[dst + 2] = p.z;
            }
        }
    }

    {
        std::vector<hs::ShellTri> ht, ft;
        ht.reserve(helmetBVH.triCount());
        ft.reserve(headBVH.triCount());
        for (const Tri& t : helmetBVH.tris()) ht.push_back({t.a, t.b, t.c});
        for (const Tri& t : headBVH.tris()) ft.push_back({t.a, t.b, t.c});
        if (sim.hasHelmetShell()) sim.clearHelmetShell();
        sfs.shellToSkin = headToHairSkin;
        if (inRaceMenu && cfg.helmetShell) {
            struct PreviewShell {
                std::vector<hs::ShellTri> hat, face;
                hs::V3 origin{};
                float margin{};
                std::shared_ptr<hs::ShellJob> job;
            };
            static PreviewShell cache;
            auto same = [](const auto& a, const auto& b) {
                if (a.size() != b.size()) return false;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    if (!(hs::len(a[i].a-b[i].a) < 0.001f && hs::len(a[i].b-b[i].b) < 0.001f &&
                          hs::len(a[i].c-b[i].c) < 0.001f)) return false;
                }
                return true;
            };
            if (!cache.job || !cache.job->shell || cache.margin != margin ||
                !(hs::len(cache.origin-O) < 0.001f) || !same(ht, cache.hat) || !same(ft, cache.face)) {
                auto job = std::make_shared<hs::ShellJob>();
                auto sh = std::make_shared<hs::HelmetShell>();
                if (sh->build(ht, ft, O, hs::shellOptionsFor(margin), job->info, 3)) job->shell = std::move(sh);
                job->done.store(true, std::memory_order_release);
                cache = { std::move(ht), std::move(ft), O, margin, std::move(job) };
            }
            sfs.shellJob = cache.job;
            PollShell(actor, sfs, sim, cfg);
        } else {
            sfs.shellJob = hs::buildHelmetShellAsync(std::move(ht), std::move(ft), O, hs::shellOptionsFor(margin));
        }
    }

    EnsureVisible(actor, hairShape, st);
    sfs.active = true;

    if (sim.layout().extra > 0 && !simOwnsKept) {
        DeformExtraShape(hairShape, strandVerts, sim.layout().extra, headNode, O, helmetBVH, headBVH, rim, hoodTrim, cfg, st);
    }
    std::vector<RE::BSDynamicTriShape*> allShapes;
    CollectActorHairShapes(actor, hairShape, allShapes);
    for (auto* sibling : allShapes) {
        if (!sibling || sibling == hairShape) continue;
        if (st.shapes.contains(sibling)) continue;
        DeformExtraShape(sibling, 0, sibling->GetTrishapeRuntimeData().vertexCount, headNode, O, helmetBVH, headBVH, rim, hoodTrim, cfg, st);
    }

    sfs.builtSig = hg.sig;
    sfs.builtEpoch = epoch;
    sfs.builtEquipEpoch = equipEpoch;
    sfs.builtGear3d = gear3d;
    if (dbg) HelmetDebugFit(actor, headNode, sim, helmetBVH, headBVH, O, margin, Vhead, fitHead, tuck, hide, hairToHead);
    spdlog::info("helmet: fitted '{}' ({} pts: {} pinned, {} partly tucked, {} free, {} hidden; deepest push {:.2f}{}, "
                 "tris={}, headTris={}, x=[{:.1f},{:.1f}] y=[{:.1f},{:.1f}] z=[{:.1f},{:.1f}]), {:.2f} ms total, {:.2f} ms kept pieces ({} tufts)",
                 ActorName(actor), N, pinnedCount, partCount, N - pinnedCount - partCount - hiddenCount, hiddenCount, deepest,
                 isHood ? (hoodTrim ? ", hood trim" : ", hood open") : ", open helmet",
                 helmetBVH.triCount(), headBVH.triCount(),
                 helmetBVH.min().x, helmetBVH.max().x,
                 helmetBVH.min().y, helmetBVH.max().y,
                 helmetBVH.min().z, helmetBVH.max().z,
                 std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - now).count(), keptMs, braidTufts.size());
}

void RestoreActor(RE::FormID id, RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim* sim, bool mayRehide) {
    if (actor) id = actor->GetFormID();
    auto it = g_actors.find(id);
    if (it != g_actors.end()) {
        ReleaseHoodHide(actor && actor->Get3D(false) == it->second.root3d ? actor : nullptr, it->second,
                        mayRehide ? "fit ended" : "hair shape detached");

        RestoreState(actor, hairShape, sim, it->second,
                     (mayRehide && actor) ? RestoreMode::RehideIfHeadgear : RestoreMode::Drop,
                     mayRehide ? "fit ended" : "hair shape detached");
        if (it->second.shapes.empty() && !HasRecords(it->second) && it->second.autoHoodSig == 0) g_actors.erase(it);
    } else if (sim && sim->hasHelmetFit()) {
        sim->clearHelmetFit();
    }
}

void MarkAllDirty() {
    g_globalEpoch.fetch_add(1, std::memory_order_relaxed);
}

void ResetAll(bool mayRehide) {
    if (!mayRehide) g_generation.fetch_add(1);
    for (auto& [id, st] : g_actors) {
        RE::Actor* a = mayRehide ? RE::TESForm::LookupByID<RE::Actor>(id) : nullptr;
        const bool live = a && st.root3d && a->Get3D(false) == st.root3d;
        ReleaseHoodHide(live ? a : nullptr, st, mayRehide ? "helmet hair switched off" : "game load");
        RestoreVisibilityAndBackups(live ? a : nullptr, st, live ? RestoreMode::RehideIfHeadgear : RestoreMode::Drop,
                                    mayRehide ? "helmet hair switched off" : "game load");
        st.shapes.clear();
    }
    g_actors.clear();
    {
        std::lock_guard lock(g_wornMutex);
        g_worn.clear();
    }
    std::lock_guard lock(g_dirtyMutex);
    g_equipEpochs.clear();
}

namespace {
constexpr std::array<int, 5> kSdfRetryMs{500, 1000, 2000, 4000, 8000};

std::uint64_t MixKey(std::uint64_t h, std::uint64_t v) {
    return h ^ (v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2));
}

RE::BSDynamicTriShape* FindFaceShape(RE::Actor* actor, RE::BSDynamicTriShape* exclude) {
    RE::BSDynamicTriShape* best = nullptr;
    std::uint32_t bestVerts = 0;
    if (auto* hpObj = actor->GetHeadPartObject(RE::BGSHeadPart::HeadPartType::kFace)) {
        RE::BSVisit::TraverseScenegraphGeometries(hpObj, [&](RE::BSGeometry* g) {
            auto* d = netimmerse_cast<RE::BSDynamicTriShape*>(g);
            if (d && d != exclude) {
                const auto vc = d->GetTrishapeRuntimeData().vertexCount;
                if (vc >= 100 && vc <= 30000 && vc > bestVerts) { bestVerts = vc; best = d; }
            }
            return RE::BSVisit::BSVisitControl::kContinue;
        });
    }
    return best;
}

std::uint64_t SdfKey(RE::Actor* actor, RE::BSDynamicTriShape* face, RE::NiAVObject* headNode) {
    std::uint64_t h = 0x48534446ull;
    h = MixKey(h, reinterpret_cast<std::uintptr_t>(face));
    h = MixKey(h, face->GetTrishapeRuntimeData().vertexCount);
    h = MixKey(h, reinterpret_cast<std::uintptr_t>(headNode));
    auto* race = actor->GetRace();
    h = MixKey(h, race ? race->GetFormID() : 0u);
    return h | 1u;
}

bool ReadFaceVerts(RE::BSDynamicTriShape* face, std::vector<hs::V3>& out) {
    const std::uint32_t vc = face->GetTrishapeRuntimeData().vertexCount;
    auto& d = face->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard lock(d.lock);
    if (!d.dynamicData || vc == 0 || d.dataSize < vc * 16u) return false;
    const auto* fp = static_cast<const float*>(d.dynamicData);
    out.resize(vc);
    for (std::uint32_t v = 0; v < vc; ++v) out[v] = {fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]};
    return true;
}

bool ProbeMoved(RE::BSDynamicTriShape* face, const HeadSdfState& st) {
    const std::uint32_t vc = face->GetTrishapeRuntimeData().vertexCount;
    auto& d = face->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard lock(d.lock);
    if (!d.dynamicData || d.dataSize < vc * 16u) return false;
    const auto* fp = static_cast<const float*>(d.dynamicData);
    for (std::size_t k = 0; k < st.probe.size() && k < st.probePos.size(); ++k) {
        const std::uint32_t v = st.probe[k];
        if (v >= vc) return true;
        if (hs::len(hs::V3{fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]} - st.probePos[k]) > 0.05f) return true;
    }
    return false;
}

std::filesystem::path SdfDumpDir() {
    wchar_t* docs = nullptr;
    std::filesystem::path dir;
    if (::SHGetKnownFolderPath(FOLDERID_Documents, KF_FLAG_DEFAULT, nullptr, &docs) == S_OK && docs)
        dir = std::filesystem::path(docs) / "My Games" / "Skyrim Special Edition" / "SKSE";
    if (docs) ::CoTaskMemFree(docs);
    return dir;
}

void PutChunk(std::vector<std::uint8_t>& out, const char* tag, const void* data, std::size_t bytes) {
    const std::uint32_t n = std::uint32_t(bytes);
    out.insert(out.end(), tag, tag + 4);
    const auto* pn = reinterpret_cast<const std::uint8_t*>(&n);
    out.insert(out.end(), pn, pn + 4);
    const auto* pd = static_cast<const std::uint8_t*>(data);
    if (bytes) out.insert(out.end(), pd, pd + bytes);
}

void PutM(std::vector<float>& f, const hs::M34& m) {
    for (const auto& r : m.m)
        for (float v : r) f.push_back(v);
}

std::string MJson(const hs::M34& m) {
    std::string s = "[";
    for (int r = 0; r < 3; ++r)
        s += std::format("{}[{:.6f},{:.6f},{:.6f},{:.6f}]", r ? "," : "", m.m[r][0], m.m[r][1], m.m[r][2], m.m[r][3]);
    return s + "]";
}

std::string JsonSafe(const char* s) {
    std::string o;
    for (; s && *s; ++s) o += (*s == '"' || *s == '\\' || std::uint8_t(*s) < 0x20) ? '_' : *s;
    return o;
}

bool WriteSdfDump(const std::string& name, const std::vector<std::uint8_t>& bin, const std::string& json) {
    const auto dir = SdfDumpDir();
    if (dir.empty()) return false;
    std::ofstream b(dir / (name + ".bin"), std::ios::binary | std::ios::trunc);
    b.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    std::ofstream j(dir / (name + ".json"), std::ios::trunc);
    j << json;
    return bool(b) && bool(j);
}

void CaptureFaceRaw(RE::BSDynamicTriShape* face, std::vector<std::uint8_t>& out, std::string& js) {
    auto& g = face->GetGeometryRuntimeData();
    auto* si = g.skinInstance.get();
    js += std::format("\"face\":{{\"name\":\"{}\",\"verts\":{},\"tris\":{}", JsonSafe(face->name.c_str()),
                      face->GetTrishapeRuntimeData().vertexCount, face->GetTrishapeRuntimeData().triangleCount);
    if (si && si->skinData && si->bones) {
        auto* sd = si->skinData.get();
        const std::uint32_t nb = sd->GetBoneCount();
        std::vector<std::uint8_t> fb;
        js += ",\"bones\":[";
        for (std::uint32_t b = 0; b < nb; ++b) {
            char name[64]{};
            auto* bn = si->bones[b];
            if (bn && bn->name.c_str()) strncpy_s(name, bn->name.c_str(), _TRUNCATE);
            fb.insert(fb.end(), name, name + 64);
            std::vector<float> f;
            PutM(f, bn ? ToM34(bn->world) : hs::M34{});
            PutM(f, ToM34(sd->GetBoneDataSkinToBone(b)));
            const auto* pf = reinterpret_cast<const std::uint8_t*>(f.data());
            fb.insert(fb.end(), pf, pf + f.size() * 4);
            js += std::format("{}\"{}\"", b ? "," : "", JsonSafe(name));
        }
        js += "]";
        PutChunk(out, "FBON", fb.data(), fb.size());
    }
    if (si && si->skinPartition) {
        auto* sp = si->skinPartition.get();
        auto* dism = netimmerse_cast<RE::BSDismemberSkinInstance*>(si);
        const auto* dismRd = dism ? &dism->GetRuntimeData() : nullptr;
        js += std::format(",\"partitionVertexCount\":{},\"partitions\":[", sp->vertexCount);
        for (std::uint32_t pi = 0; pi < sp->numPartitions; ++pi) {
            const auto& pt = sp->partitions[pi];
            const bool haveD = dismRd && pi < std::uint32_t(dismRd->numPartitions) && dismRd->partitions;
            const bool vis = !(haveD && !dismRd->partitions[pi].visible);
            const std::uint32_t slot = haveD ? dismRd->partitions[pi].slot : 0u;
            std::size_t cnt = std::size_t(pt.triangles) * 3;
            if (pt.strips > 0 && pt.stripLengths) {
                cnt = 0;
                for (std::uint16_t k = 0; k < pt.strips; ++k) cnt += pt.stripLengths[k];
            }
            std::vector<std::uint16_t> idx;
            std::uint32_t src = 0;
            if (pt.triList) {
                src = 1;
                idx.assign(pt.triList, pt.triList + cnt);
            } else if (pt.buffData && pt.buffData->rawIndexData) {
                src = 2;
                idx.assign(pt.buffData->rawIndexData, pt.buffData->rawIndexData + cnt);
            } else if (pt.buffData && pt.buffData->indexBuffer &&
                       ReadGpuIndexBuffer(reinterpret_cast<ID3D11Buffer*>(pt.buffData->indexBuffer), idx)) {
                src = 3;
            }
            const std::uint32_t nmap = pt.vertexMap ? pt.vertices : 0u;
            const std::uint32_t hdr[10] = {pi, vis ? 1u : 0u, pt.vertices, pt.triangles, pt.strips, nmap, std::uint32_t(idx.size()), src, slot,
                                           pt.numBones};
            std::vector<std::uint8_t> pb(reinterpret_cast<const std::uint8_t*>(hdr), reinterpret_cast<const std::uint8_t*>(hdr) + sizeof(hdr));
            if (nmap) pb.insert(pb.end(), reinterpret_cast<const std::uint8_t*>(pt.vertexMap), reinterpret_cast<const std::uint8_t*>(pt.vertexMap) + nmap * 2);
            if (!idx.empty()) pb.insert(pb.end(), reinterpret_cast<const std::uint8_t*>(idx.data()), reinterpret_cast<const std::uint8_t*>(idx.data()) + idx.size() * 2);
            while (pb.size() % 4) pb.push_back(0);
            PutChunk(out, "PART", pb.data(), pb.size());
            std::uint32_t maxIdx = 0, mapId = 1;
            for (std::uint16_t v : idx) maxIdx = std::max<std::uint32_t>(maxIdx, v);
            for (std::uint32_t k = 0; k < nmap; ++k) mapId &= pt.vertexMap[k] == k ? 1u : 0u;
            js += std::format("{}{{\"i\":{},\"visible\":{},\"slot\":{},\"vertices\":{},\"triangles\":{},\"strips\":{},\"map\":{},\"mapIdentity\":{},"
                              "\"idx\":{},\"maxIdx\":{},\"src\":{},\"bones\":{}}}",
                              pi ? "," : "", pi, vis, slot, pt.vertices, pt.triangles, pt.strips, nmap, mapId != 0, idx.size(), maxIdx, src, pt.numBones);
        }
        js += "]";
    }
    js += "}";
}

bool SdfDistAt(const hs::HeadSDF& sdf, const hs::SdfFrame& f, const hs::V3& x, float& d) {
    const hs::V3 q = f.toSdf.point(x);
    if (!sdf.contains(q)) return false;
    d = sdf.distance(q) * f.scale;
    return true;
}

void SdfDumpSample(RE::Actor* actor, RE::NiAVObject* root, hs::StrandSim& sim, const Config& cfg, HeadSdfState& st,
                   std::chrono::steady_clock::time_point now) {
    const std::uint32_t every = std::max<std::uint32_t>(1u, sim.layout().strands * sim.layout().points / 2000u);
    if (st.dumpStage == 2) {
        if (now >= st.dumpLateAt) { sim.armSdfProbe(1); st.dumpStage = 3; }
        return;
    }
    if (st.dumpStage == 4 && (now >= st.dumpLateAt || st.dumpBig >= 3)) {
        st.dumpStage = 0;
        sim.clearSdfProbe();
        spdlog::info("head SDF dump for '{}': watch over ({} steps with a head SDF push over 1 unit written)", ActorName(actor), st.dumpBig);
        return;
    }
    if (!sim.sdfProbeReady()) return;
    std::string suffix;
    const char* label = "";
    std::uint32_t usedEvery = 1;
    if (st.dumpStage == 1) {
        suffix = "_f1"; label = "first step"; usedEvery = every;
        st.dumpStage = 2;
        st.dumpLateAt = now + std::chrono::seconds(5);
    } else if (st.dumpStage == 3) {
        suffix = "_late"; label = "5 s later";
        st.dumpStage = 4;
        st.dumpLateAt = now + std::chrono::seconds(60);
        st.dumpBig = 0;
    } else {
        if (!(sim.stats().maxPushHeadSdf > 1.0f)) { sim.armSdfProbe(1); return; }
        suffix = std::format("_big{}", ++st.dumpBig);
        label = "a step with a head SDF push over 1 unit";
    }
    const hs::HeadSDF* sdf = sim.headSDF();
    hs::SdfFrame f;
    hs::M34 W;
    if (!sdf || !sim.sdfLastFrame(f, W)) {
        spdlog::info("head SDF dump for '{}': no field in use in the sampled step", ActorName(actor));
        if (st.dumpStage == 4) sim.armSdfProbe(1);
        else sim.clearSdfProbe();
        return;
    }
    auto* headNode = root ? root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")) : nullptr;
    const hs::M34 headW = headNode ? ToM34(headNode->world) : hs::M34{};
    std::vector<std::uint8_t> bin;
    {
        std::vector<float> fr;
        PutM(fr, f.toSdf);
        for (const auto& r : f.nrm.m)
            for (float v : r) fr.push_back(v);
        fr.push_back(f.scale);
        for (float v : {f.lo.x, f.lo.y, f.lo.z, f.hi.x, f.hi.y, f.hi.z}) fr.push_back(v);
        PutM(fr, W);
        PutM(fr, headW);
        PutM(fr, sim.sdfToSkin());
        PutChunk(bin, "FRAM", fr.data(), fr.size() * 4);
    }
    const auto& pr = sim.sdfProbe();
    {
        std::vector<std::uint8_t> pb;
        pb.reserve(pr.size() * 88);
        for (const hs::SdfProbePoint& q : pr) {
            const std::uint32_t u[3] = {q.s, q.j, q.flags};
            const float v[19] = {q.x0.x, q.x0.y, q.x0.z, q.x1.x, q.x1.y, q.x1.z, q.t.x, q.t.y, q.t.z, q.tb.x, q.tb.y, q.tb.z,
                                 q.dx0, q.dx1, q.dt, q.dtb, q.need, q.push, q.pushSdf};
            pb.insert(pb.end(), reinterpret_cast<const std::uint8_t*>(u), reinterpret_cast<const std::uint8_t*>(u) + sizeof(u));
            pb.insert(pb.end(), reinterpret_cast<const std::uint8_t*>(v), reinterpret_cast<const std::uint8_t*>(v) + sizeof(v));
        }
        PutChunk(bin, "PRB1", pb.data(), pb.size());
    }

    const float margin = std::clamp(cfg.p.colliderMargin, 0.0f, std::max(std::min(sdf->pad(), sdf->band()) - 0.5f, 0.0f));
    const std::uint32_t S = sim.layout().strands, P = sim.layout().points;
    std::size_t total = 0, inB = 0, nearB = 0, inT = 0, nearT = 0, inX = 0;
    for (std::uint32_t s = 0; s < S; ++s)
        for (std::uint32_t j = 1; j < P; ++j) {
            ++total;
            float d = 0.0f;
            if (SdfDistAt(*sdf, f, sim.boneTarget(s, j), d)) { inB += d < 0.0f; nearB += d >= 0.0f && d < margin; }
            if (SdfDistAt(*sdf, f, sim.target(s, j), d)) { inT += d < 0.0f; nearT += d >= 0.0f && d < margin; }
            if (SdfDistAt(*sdf, f, sim.worldPoint(s, j), d)) inX += d < 0.0f;
        }
    float maxPush = 0.0f, maxSdf = 0.0f;
    std::size_t over1 = 0, nearSdf = 0;
    const hs::SdfProbePoint* top = nullptr;
    for (const hs::SdfProbePoint& q : pr) {
        maxPush = std::max(maxPush, q.push);
        if (q.pushSdf > maxSdf) { maxSdf = q.pushSdf; top = &q; }
        over1 += q.push > 1.0f;
        nearSdf += (q.flags & 1u) != 0;
    }
    if (top) {
        const hs::V3 hx = f.toSdf.point(top->x0), hb = f.toSdf.point(top->tb);
        spdlog::info("head SDF dump for '{}': largest head SDF push {:.2f} (all colliders {:.2f}) at strand {} point {}: head-bone space "
                     "({:.2f} {:.2f} {:.2f}) -> card ({:.2f} {:.2f} {:.2f}); d before {:.3f}, after {:.3f}, guide target {:.3f}, card {:.3f}, need {:.3f}",
                     ActorName(actor), top->pushSdf, top->push, top->s, top->j, hx.x, hx.y, hx.z, hb.x, hb.y, hb.z, top->dx0, top->dx1,
                     top->dt, top->dtb, top->need);
    }
    const float tot = float(std::max<std::size_t>(total, 1));
    const std::string name = std::format("HairStrands_sdf_{:08X}{}", actor->GetFormID(), suffix);
    const std::string js = std::format(
        "{{\"actor\":\"{}\",\"formid\":\"{:08X}\",\"sample\":\"{}\",\"every\":{},\"points\":{},\"probe\":{},\"probeNearSdf\":{},"
        "\"margin\":{:.4f},\"cardInside\":{:.5f},\"cardNear\":{:.5f},\"targetInside\":{:.5f},\"targetNear\":{:.5f},\"strandInside\":{:.5f},"
        "\"probeMaxPush\":{:.4f},\"probeMaxPushSdf\":{:.4f},\"probeOver1\":{},\"scale\":{:.6f},\"toSdf\":{},\"sdfToWorld\":{},\"headWorld\":{},"
        "\"sdfToSkin\":{},\"maxPushBody\":{:.4f},\"maxPushHeadSdf\":{:.4f},\"peakTip\":{:.4f},\"atBound\":{:.4f}}}\n",
        JsonSafe(ActorName(actor)), actor->GetFormID(), suffix.substr(1), usedEvery, total, pr.size(), nearSdf, margin, inB / tot,
        nearB / tot, inT / tot, nearT / tot, inX / tot, maxPush, maxSdf, over1, f.scale, MJson(f.toSdf), MJson(W), MJson(headW),
        MJson(sim.sdfToSkin()), sim.stats().maxPush[0], sim.stats().maxPushHeadSdf, sim.stats().maxTipOffset, sim.stats().atBound);
    const bool ok = WriteSdfDump(name, bin, js);
    spdlog::info("head SDF dump for '{}' ({}): of {} strand points, card points (bone-driven) {:.1f}% inside the head and {:.1f}% "
                 "within the margin {:.2f}, guide-bent targets {:.1f}% / {:.1f}%, strand points {:.1f}% inside; probe of {} points "
                 "({} near the field): largest collider push {:.2f} (head SDF {:.2f}), {} over 1 unit; {} {}",
                 ActorName(actor), label, total, 100.0f * inB / tot, 100.0f * nearB / tot, margin,
                 100.0f * inT / tot, 100.0f * nearT / tot, 100.0f * inX / tot, pr.size(), nearSdf, maxPush, maxSdf, over1,
                 ok ? "written" : "NOT written", name);
    if (st.dumpStage == 4) sim.armSdfProbe(1);
    else sim.clearSdfProbe();
}

}

void SyncHeadSdf(RE::Actor* actor, RE::BSDynamicTriShape* hairShape, hs::StrandSim& sim, const Config& cfg, HeadSdfState& st,
                 bool d3dOk) {
    if (!cfg.collisionsOn || !cfg.p.headSDF || !actor || !hairShape) {
        if (sim.hasHeadSDF() || st.job) {
            sim.clearHeadSDF();
            st.job.reset();
            if (!st.loggedOff)
                spdlog::info("head SDF: off for '{}' (setting or collisions off): the own head sphere again", ActorName(actor));
        }
        st.key = 0;
        st.loggedOff = true;
        return;
    }
    st.loggedOff = false;
    ++st.calls;
    auto* root = actor->Get3D(false);
    if (!root) return;
    const auto now = std::chrono::steady_clock::now();
    auto fail = [&](std::uint64_t key, const char* why) {
        st.fails = st.failKey == key ? st.fails + 1 : 1;
        st.failKey = key;
        st.retryAt = now + std::chrono::milliseconds(kSdfRetryMs[std::size_t(std::min(st.fails, int(kSdfRetryMs.size())) - 1)]);
        if (st.key != key && sim.hasHeadSDF()) {
            sim.clearHeadSDF();
            st.key = 0;
        }
        if (st.fails == 1 || st.fails == int(kSdfRetryMs.size()))
            spdlog::info("head SDF for '{}': {}; the own head sphere is used{}", ActorName(actor), why,
                         st.fails >= int(kSdfRetryMs.size()) ? " (given up until the face changes)" : " (retrying)");
    };

    if (st.dumpStage) {
        if (cfg.headSdfDump) SdfDumpSample(actor, root, sim, cfg, st, now);
        else { st.dumpStage = 0; sim.clearSdfProbe(); }
    }

    if (st.job && st.job->done.load(std::memory_order_acquire)) {
        const std::shared_ptr<hs::SdfBakeJob> job = std::move(st.job);
        st.job.reset();
        const hs::SdfInfo& in = job->info;
        if (job->sdf) {
            {
                auto* race = actor ? actor->GetRace() : nullptr;
                sim.setHideDeep(race && !race->HasKeywordString("IsBeastRace"));
            }
            sim.setHeadSDF(job->sdf, st.jobToSkin);
            st.key = st.jobKey;
            st.fails = 0;
            st.failKey = 0;
            if (cfg.headSdfDump && !st.dumpRaw.empty()) {
                const hs::HeadSDF& sd = *job->sdf;
                std::vector<std::uint8_t> grid(36);
                const float gf[4] = {sd.lo().x, sd.lo().y, sd.lo().z, sd.voxel()};
                const std::int32_t gi[3] = {sd.nx(), sd.ny(), sd.nz()};
                const float gb[2] = {sd.band(), sd.pad()};
                std::memcpy(grid.data(), gf, 16);
                std::memcpy(grid.data() + 16, gi, 12);
                std::memcpy(grid.data() + 28, gb, 8);
                const auto* gd = reinterpret_cast<const std::uint8_t*>(sd.raw().data());
                grid.insert(grid.end(), gd, gd + sd.raw().size() * 2);
                std::vector<std::uint8_t> bin = st.dumpRaw;
                PutChunk(bin, "GRID", grid.data(), grid.size());
                const std::string js = st.dumpJson + std::format(
                    ",\"field\":{{\"lo\":[{:.5f},{:.5f},{:.5f}],\"hi\":[{:.5f},{:.5f},{:.5f}],\"voxel\":{:.5f},\"dims\":[{},{},{}],\"band\":{:.3f},"
                    "\"pad\":{:.3f},\"trisIn\":{},\"tris\":{},\"verts\":{},\"openEdges\":{},\"nonManifold\":{},\"rewound\":{},\"pieces\":{},"
                    "\"droppedPieces\":{},\"droppedTris\":{},\"caps\":{},\"openAfter\":{},\"meshLo\":[{:.4f},{:.4f},{:.4f}],\"meshHi\":[{:.4f},{:.4f},{:.4f}]}}}}\n",
                    sd.lo().x, sd.lo().y, sd.lo().z, sd.hi().x, sd.hi().y, sd.hi().z, sd.voxel(), sd.nx(), sd.ny(), sd.nz(), sd.band(), sd.pad(),
                    in.trisIn, in.tris, in.verts, in.openEdges, in.nonManifold, in.rewound, in.pieces, in.droppedPieces, in.droppedTris, in.caps,
                    in.openAfter, in.lo.x, in.lo.y, in.lo.z, in.hi.x, in.hi.y, in.hi.z);
                const std::string name = std::format("HairStrands_sdf_{:08X}", actor->GetFormID());
                const bool ok = WriteSdfDump(name, bin, js);
                spdlog::info("head SDF dump for '{}': bake inputs {} {} ({} KB)", ActorName(actor), ok ? "written to" : "NOT written:", name,
                             bin.size() / 1024);
                sim.armSdfProbe(std::max<std::uint32_t>(1u, sim.layout().strands * sim.layout().points / 2000u));
                st.dumpStage = 1;
            }
            spdlog::info("head SDF for '{}': {} face triangles -> {} in the field ({} holes closed, {} open edges left, {} card "
                         "pieces / {} triangles left out), grid {}x{}x{} ({:.3f}-unit voxels, {} KB), baked in {:.1f} ms on the bake "
                         "thread ({} threads), {:.2f} ms reading the face on the main thread; ear triangles {} ({} facing out)",
                         ActorName(actor), in.trisIn, in.tris, in.caps, in.openAfter, in.droppedPieces, in.droppedTris, in.nx, in.ny,
                         in.nz, in.voxel, job->sdf->bytes() / 1024, in.ms, in.threads, st.extractMs, in.earTris, in.earOuter);
        } else {
            fail(st.jobKey, in.err.empty() ? "the bake failed" : ("the bake failed: " + in.err).c_str());
        }
    }
    if (st.job) return;

    const bool waiting = st.fails > 0 && (now < st.retryAt || st.fails >= int(kSdfRetryMs.size()));
    if ((st.key != 0 || waiting) && st.calls % 15u != 0u) return;
    auto* headNode = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
    auto* face = headNode ? FindFaceShape(actor, hairShape) : nullptr;
    if (!face) {
        if (st.failKey != 1u || (st.fails < int(kSdfRetryMs.size()) && now >= st.retryAt)) fail(1u, "no face mesh found");
        return;
    }

    bool menuClosed = false;
    if (st.calls % 15u == 0u) {
        auto* ui = RE::UI::GetSingleton();
        const bool open = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
        menuClosed = st.menuOpen && !open;
        st.menuOpen = open;
    }
    const std::uint64_t key = SdfKey(actor, face, headNode);
    const char* why = nullptr;
    if (key != st.key) {
        const bool backingOff = key == st.failKey && (st.fails >= int(kSdfRetryMs.size()) || now < st.retryAt);
        if (!backingOff) why = st.key ? "the face, head or race changed" : "new hair";
    } else if (menuClosed) {
        why = "RaceMenu closed";
    } else if (st.calls % 30u == 0u && now - st.lastBakeAt >= std::chrono::seconds(2) && ProbeMoved(face, st)) {
        why = "the head's shape changed";
    }
    if (!why) return;

    std::vector<Tri> tris;
    t_noGpuRead = !d3dOk;
    ExtractGeometryTriangles(face, headNode, false, tris);
    t_noGpuRead = false;
    hs::M34 hairToHead, faceToHead;
    std::vector<hs::V3> fv;
    if (tris.size() < 16 || !ComputeSkinToHead(hairShape, headNode, hairToHead) || !ComputeSkinToHead(face, headNode, faceToHead) ||
        !ReadFaceVerts(face, fv)) {
        fail(key, d3dOk ? "the face's triangles could not be read" : "the face's triangles are on the GPU only (not the render thread)");
        return;
    }
    std::vector<hs::SdfTri> soup;
    soup.reserve(tris.size());
    for (const Tri& t : tris) soup.push_back({t.a, t.b, t.c});

    {
        hs::V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        std::vector<hs::V3> fh(fv.size());
        for (std::size_t v = 0; v < fv.size(); ++v) {
            fh[v] = faceToHead.point(fv[v]);
            lo = {std::min(lo.x, fh[v].x), std::min(lo.y, fh[v].y), std::min(lo.z, fh[v].z)};
            hi = {std::max(hi.x, fh[v].x), std::max(hi.y, fh[v].y), std::max(hi.z, fh[v].z)};
        }
        const float yBack = lo.y + 0.45f * (hi.y - lo.y), xEar = 0.8f * std::max(std::fabs(lo.x), std::fabs(hi.x));
        std::vector<std::uint32_t> cand;
        for (std::size_t v = 0; v < fh.size(); ++v)
            if (hs::finite(fh[v]) && (fh[v].y < yBack || std::fabs(fh[v].x) > xEar)) cand.push_back(std::uint32_t(v));
        st.probe.clear();
        st.probePos.clear();
        const std::size_t n = std::min<std::size_t>(48, cand.size());
        for (std::size_t k = 0; k < n; ++k) {
            const std::uint32_t v = cand[k * cand.size() / n];
            st.probe.push_back(v);
            st.probePos.push_back(fv[v]);
        }
    }
    st.jobToSkin = InvertRigid(hairToHead);
    st.jobKey = key;
    st.lastBakeAt = now;
    st.extractMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - now).count();

    st.dumpRaw.clear();
    st.dumpJson.clear();
    if (cfg.headSdfDump) {
        auto& R = st.dumpRaw;
        PutChunk(R, "SOUP", soup.data(), soup.size() * sizeof(hs::SdfTri));
        PutChunk(R, "FVTX", fv.data(), fv.size() * sizeof(hs::V3));
        auto* race = actor->GetRace();
        std::string js = std::format("{{\"actor\":\"{}\",\"formid\":\"{:08X}\",\"race\":\"{:08X}\",\"why\":\"{}\",\"soupTris\":{},\"faceVerts\":{},",
                                     JsonSafe(ActorName(actor)), actor->GetFormID(), race ? race->GetFormID() : 0u, why, soup.size(), fv.size());
        t_noGpuRead = !d3dOk;
        CaptureFaceRaw(face, R, js);
        t_noGpuRead = false;
        auto* si = face->GetGeometryRuntimeData().skinInstance.get();
        const hs::M34 rootPW = (si && si->rootParent) ? ToM34(si->rootParent->world) : hs::M34{};
        std::vector<float> m;
        PutM(m, ToM34(headNode->world));
        PutM(m, hairToHead);
        PutM(m, faceToHead);
        PutM(m, st.jobToSkin);
        PutM(m, ToM34(face->world));
        PutM(m, rootPW);
        PutChunk(R, "MATS", m.data(), m.size() * 4);
        js += std::format(",\"headWorld\":{},\"hairToHead\":{},\"faceToHead\":{},\"sdfToHairSkin\":{},\"faceWorld\":{},\"faceRootParentWorld\":{}",
                          MJson(ToM34(headNode->world)), MJson(hairToHead), MJson(faceToHead), MJson(st.jobToSkin), MJson(ToM34(face->world)),
                          MJson(rootPW));
        st.dumpJson = std::move(js);
    }

    hs::SdfOptions opt;
    std::size_t earN = 0, earTrisIn = 0;
    if (const std::uint16_t* earIdx = hs::ears::ForVertexCount(fv.size(), earN)) {
        auto key3 = [](const hs::V3& p) {
            std::uint32_t b[3];
            std::memcpy(b, &p, 12);
            return (std::uint64_t(b[0]) * 0x9E3779B97F4A7C15ull) ^ (std::uint64_t(b[1]) * 0xC2B2AE3D27D4EB4Full) ^
                   (std::uint64_t(b[2]) * 0x165667B19E3779F9ull) ^ (std::uint64_t(b[2]) << 21);
        };
        std::unordered_map<std::uint64_t, hs::V3> earPos;
        earPos.reserve(earN * 2);
        for (std::size_t k = 0; k < earN; ++k) {
            const hs::V3 p = faceToHead.point(fv[earIdx[k]]);
            earPos.emplace(key3(p), p);
        }
        auto isEar = [&](const hs::V3& p) {
            const auto it = earPos.find(key3(p));
            return it != earPos.end() && std::memcmp(&it->second, &p, 12) == 0;
        };
        opt.ear.resize(soup.size(), 0);
        for (std::size_t t = 0; t < soup.size(); ++t)
            if (isEar(soup[t].a) && isEar(soup[t].b) && isEar(soup[t].c)) { opt.ear[t] = 1; ++earTrisIn; }
        if (!earTrisIn) opt.ear.clear();
        spdlog::info("head SDF for '{}': ear rule: {} ear triangles from the {}-vertex head's {} ear vertices{}", ActorName(actor), earTrisIn,
                     fv.size(), earN, earTrisIn ? "" : " (none matched: the rule is off for this face)");
    } else {
        spdlog::info("head SDF for '{}': ear rule: no ear table for a {}-vertex face (off)", ActorName(actor), fv.size());
    }
    spdlog::info("head SDF for '{}': baking ({}): {} triangles read in {:.2f} ms", ActorName(actor), why, soup.size(), st.extractMs);
    st.job = hs::bakeHeadSDFAsync(std::move(soup), opt);
}

void SetAddedHairShapes(RE::FormID id, const std::vector<RE::BSDynamicTriShape*>& shapes) {
    if (shapes.empty()) {
        g_addedHair.erase(id);
        return;
    }
    auto& v = g_addedHair[id];
    v.clear();
    for (auto* s : shapes)
        if (s) v.emplace_back(s);
}

bool FitCapToHead(RE::Actor* actor, RE::BSDynamicTriShape* cap, float clearance, bool d3dOk, CapFit& out, std::string& why) {
    out = CapFit{};
    const auto c0 = std::chrono::steady_clock::now();
    auto* root = actor ? actor->Get3D(false) : nullptr;
    auto* headNode = root ? root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")) : nullptr;
    if (!cap || !headNode) { why = "no head bone"; return false; }
    auto* face = FindFaceShape(actor, cap);
    if (!face) { why = "no face mesh found"; return false; }
    std::vector<Tri> tris;
    t_noGpuRead = !d3dOk;
    ExtractGeometryTriangles(face, headNode, false, tris);
    t_noGpuRead = false;
    if (tris.size() < 16) {
        why = d3dOk ? "the face's triangles could not be read" : "the face's triangles are on the GPU only (not the render thread)";
        return false;
    }
    hs::M34 capToHead;
    if (!ComputeSkinToHead(cap, headNode, capToHead)) { why = "no skin transform"; return false; }
    hs::M3 lin;
    if (!hs::invertLinear(capToHead, lin)) { why = "the skin transform cannot be inverted"; return false; }
    const hs::M34 headToCap = InvertRigid(capToHead);
    std::vector<hs::SdfTri> soup;
    soup.reserve(tris.size());
    for (const Tri& t : tris) soup.push_back({t.a, t.b, t.c});
    hs::SdfMesh mesh;
    hs::SdfInfo info;
    if (!mesh.build(soup, info)) { why = info.err.empty() ? "the face mesh could not be built" : "the face mesh: " + info.err; return false; }
    out.faceTris = std::uint32_t(mesh.triCount());

    const std::uint32_t vc = cap->GetTrishapeRuntimeData().vertexCount;
    auto& dyn = cap->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard lock(dyn.lock);
    if (!dyn.dynamicData || vc == 0 || dyn.dataSize < vc * 16u) { why = "no vertex data"; return false; }
    auto* fp = static_cast<float*>(dyn.dynamicData);
    std::vector<hs::V3> pts(vc);
    for (std::uint32_t v = 0; v < vc; ++v) pts[v] = capToHead.point({fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]});
    const std::vector<hs::V3> before = pts;
    hs::LiftInfo li;
    hs::liftOutOfMesh(pts, mesh, clearance, hs::kCapReach, hs::kCapIters, hs::kCapMaxMove, li);
    for (std::uint32_t v = 0; v < vc; ++v) {
        if (pts[v].x == before[v].x && pts[v].y == before[v].y && pts[v].z == before[v].z) continue;
        const hs::V3 q = headToCap.point(pts[v]);
        if (!hs::finite(q)) continue;
        fp[v * 4] = q.x;
        fp[v * 4 + 1] = q.y;
        fp[v * 4 + 2] = q.z;
    }
    out.verts = vc;
    out.inside = li.inside;
    out.lifted = li.lifted;
    out.left = li.left;
    out.skipped = li.skipped;
    out.deepest = li.deepest;
    out.maxMove = li.maxMoved;
    out.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - c0).count();
    return true;
}

bool ReportHeadTris(RE::Actor* actor, std::vector<float>& worldTris, std::string& what) {
    worldTris.clear();
    auto* root = actor ? actor->Get3D(false) : nullptr;
    auto* headNode = root ? root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")) : nullptr;
    if (!headNode) { what = "no head bone"; return false; }
    RE::BSDynamicTriShape* face = FindFaceShape(actor, nullptr);
    if (!face) { what = "no face shape"; return false; }
    what = face->name.c_str() ? face->name.c_str() : "";
    std::vector<Tri> tris;
    ExtractGeometryTriangles(face, headNode, false, tris);
    if (tris.empty()) { what += " (no triangles read)"; return false; }
    const hs::M34 hw = ToM34(headNode->world);
    worldTris.reserve(tris.size() * 9);
    for (const Tri& t : tris)
        for (const hs::V3& v : {t.a, t.b, t.c}) {
            const hs::V3 w = hw.point(v);
            worldTris.push_back(w.x); worldTris.push_back(w.y); worldTris.push_back(w.z);
        }
    return true;
}

}
