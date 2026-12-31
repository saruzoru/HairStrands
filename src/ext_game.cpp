// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "ext_game.h"
#include "drip_clock.h"
#include "gpu_game.h"
#include "npc_length.h"
#include "braid_drape.h"
#include "hair_report.h"
#include "config.h"
#include "helmet.h"
#include "render.h"
#include "tan_gpu.h"
#include "park.h"
#include "cape_link.h"
#include "wet_rules.h"
#include "trace.h"
#include "draw_ahead.h"

#include <atomic>
#include <cctype>
#include <fstream>
#include <iterator>
#include <unordered_map>
#include <cstdlib>

namespace hsp::ext {
using hsp::layers::D3D;

struct Part;

namespace {
bool g_safePoint = true;

using hsp::Cfg;

constexpr const char* kTemplate = "HairStrands\\hairext.nif";
constexpr const char* kFineTemplate = "HairStrands\\hairfine.nif";
constexpr const char* kSplitTemplate = "HairStrands\\hairsplit.nif";
constexpr const char* kTagName = "HairStrandsExt";
constexpr const char* kSpineName = "NPC Spine2 [Spn2]";
constexpr std::uint32_t kBufTries = 20;
constexpr std::uint32_t kBufEvery = 60;
constexpr std::uint32_t kShowAfter = 2;

hs::M34 ToM34(const RE::NiTransform& t) {
    hs::M34 m;
    const float s = std::isfinite(t.scale) ? t.scale : 1.0f;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) m.m[r][c] = t.rotate.entry[r][c] * s;
    m.m[0][3] = t.translate.x; m.m[1][3] = t.translate.y; m.m[2][3] = t.translate.z;
    return m;
}

ID3D11DeviceContext* D3DContext(ID3D11Device** dev = nullptr) {
    auto* r = RE::BSGraphics::Renderer::GetSingleton();
    if (!r) return nullptr;
    if (dev) *dev = reinterpret_cast<ID3D11Device*>(r->GetRuntimeData().forwarder);
    return reinterpret_cast<ID3D11DeviceContext*>(r->GetRuntimeData().context);
}

std::uint16_t FloatToHalf(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x47800000u) return std::uint16_t(sign | (x > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (x < 0x38800000u) {
        if (x < 0x33000000u) return std::uint16_t(sign);
        const std::uint32_t shift = 126u - (x >> 23);
        const std::uint32_t m = (x & 0x7FFFFFu) | 0x800000u;
        std::uint32_t h = shift >= 24 ? 0u : m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return std::uint16_t(sign | h);
    }
    std::uint32_t h = (x - 0x38000000u) >> 13;
    const std::uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return std::uint16_t(sign | h);
}

RE::NiPointer<RE::NiNode> Demand(const std::string& model, int& rc) {
    RE::BSModelDB::DBTraits::ArgsType args{};
    RE::NiPointer<RE::NiNode> root;
    auto r = RE::BSModelDB::Demand(model.c_str(), root, args);
    if (r != RE::BSResource::ErrorCode::kNone || !root) {
        const std::string withPrefix = "meshes\\" + model;
        r = RE::BSModelDB::Demand(withPrefix.c_str(), root, args);
    }
    rc = int(r);
    return r == RE::BSResource::ErrorCode::kNone ? root : RE::NiPointer<RE::NiNode>();
}

void CollectDyn(RE::NiAVObject* o, int depth, std::vector<RE::BSDynamicTriShape*>& out) {
    if (!o || depth > 12) return;
    if (auto* d = o->AsDynamicTriShape()) { out.push_back(d); return; }
    if (auto* n = o->AsNode())
        for (auto& c : n->GetChildren()) CollectDyn(c.get(), depth + 1, out);
}

bool CopyMaterial(RE::BSGeometry* shape, RE::BSLightingShaderMaterialBase* src) {
    auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get());
    if (!lp || !src) return false;
    auto* nm = static_cast<RE::BSLightingShaderMaterialBase*>(src->Create());
    if (!nm) return false;
    nm->CopyMembers(src);
    lp->SetMaterial(nm, true);
    lp->SetupGeometry(shape);
    lp->FinishSetupGeometry(shape);
    nm->~BSLightingShaderMaterialBase();
    RE::free(nm);
    return true;
}

RE::BSLightingShaderMaterialBase* MaterialOf(RE::BSGeometry* g) {
    auto* lp = g ? netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().shaderProperty.get()) : nullptr;
    return lp ? static_cast<RE::BSLightingShaderMaterialBase*>(lp->material) : nullptr;
}

bool ParseTag(const std::string& tag, std::uint32_t& points, std::uint32_t& strands, std::uint32_t& slots) {
    if (tag.rfind("v1;", 0) != 0) return false;
    auto num = [&](const char* key) -> std::uint32_t {
        const std::string k = std::string(";") + key + "=";
        const auto at = tag.find(k);
        return at == std::string::npos ? 0u : std::uint32_t(std::strtoul(tag.c_str() + at + k.size(), nullptr, 10));
    };
    points = num("points");
    strands = num("strands");
    slots = num("slots");

    return points >= 2 && points <= 64 && strands > 0 && slots > 0 && slots <= 64 && std::uint64_t(strands) * points * 2 <= 65535;
}

struct SlotBuf {
    ID3D11Buffer* game = nullptr;
    ID3D11Buffer* target = nullptr;
    ID3D11Buffer* orig = nullptr;
    bool swapped = false;
    std::vector<RE::BSGraphics::TriShape*> owners;
    std::vector<std::uint8_t> data;
    std::uint32_t stride = 0, count = 0, uvOff = 0, nbtOff = 0, colOff = 0;
    bool nbtOk = false, colOk = false;
    int usage = 0;
    std::vector<std::uint8_t> rest8;
    std::shared_ptr<hs::tanq::Queue> q;
    std::atomic<hs::tanq::Queue*> qp{nullptr};
    RE::FormID uvActor = 0;
    std::string uvModel;
    std::uint32_t uvPart = ~0u;
    float uvLen = -1.0f, uvEndZ = 0.0f, uvRag = 0.0f, uvWidth = 0.0f, uvVar = -1.0f, uvTaper = -1.0f;
    bool uvValid = false;
    std::vector<float> uvF;
    SlotBuf() = default;
    SlotBuf(const SlotBuf&) = delete;
    SlotBuf& operator=(const SlotBuf&) = delete;
};

struct Slot {
    RE::BSDynamicTriShape* proto = nullptr;
    std::string name;
    Part* user = nullptr;
    std::shared_ptr<SlotBuf> buf;
};

struct Pool {
    bool tried = false;
    std::string why;
    RE::NiPointer<RE::NiNode> root;
    std::vector<Slot> slots;
    std::uint32_t strands = 0, points = 0, verts = 0;
    double loadMs = 0;
};

constexpr int kFirstNpcPool = 3;
Pool& ThePool(int which = 0) {
    static auto* p = new Pool[kFirstNpcPool + npc_length::kBanks];
    return p[which];
}

bool LoadPool(std::string& why, int which = 0) {
    Pool& pl = ThePool(which);
    if (pl.tried) {
        if (pl.slots.empty()) why = pl.why;
        return !pl.slots.empty();
    }
    const bool npc = which >= kFirstNpcPool;
    const std::string file = npc ? std::format("HairStrands\\hairext_npc{}.nif", which - kFirstNpcPool + 1)
                                 : which == 2 ? kSplitTemplate : which ? kFineTemplate : kTemplate;
    pl.tried = true;
    auto bad = [&](std::string w) {
        pl.why = std::move(w);
        pl.slots.clear();
        pl.root.reset();
        why = pl.why;
        spdlog::info("hair length: template refused: {}", pl.why);
        return false;
    };
    const auto c0 = std::chrono::steady_clock::now();
    int rc = 0;
    auto root = Demand(file, rc);
    if (!root) return bad(std::format("could not load 'meshes\\{}' (error {})", file, rc));
    std::uint32_t points = 0, strands = 0, slots = 0;
    bool tagOk = false;
    for (std::uint16_t i = 0; i < root->GetExtraDataSize(); ++i) {
        auto* x = root->GetExtraDataAt(i);
        const char* nm = x ? x->name.c_str() : nullptr;
        const RE::NiRTTI* rt = x ? x->GetRTTI() : nullptr;
        if (!nm || std::strcmp(nm, kTagName) != 0 || !rt || !rt->GetName() || std::strcmp(rt->GetName(), "NiStringExtraData") != 0) continue;
        const char* v = static_cast<RE::NiStringExtraData*>(x)->value;
        tagOk = v && ParseTag(v, points, strands, slots);
        break;
    }
    if (!tagOk) {
        points = which && !npc ? 24 : 16;
        strands = which && !npc ? 1365 : 640;
        slots = which == 1 ? 2 : 4;
        spdlog::info("hair length: '{}' has no readable {} data on its root: taking {} slots of {} x {} points", file, kTagName, slots, strands, points);
    }
    if (npc && (slots != npc_length::kSlotsPerBank || strands != 640 || points != 16))
        return bad(std::format("unexpected NPC length template layout in '{}'", file));
    const std::uint32_t verts = strands * points * 2;
    std::vector<RE::BSDynamicTriShape*> shapes;
    CollectDyn(root.get(), 0, shapes);
    pl.slots.resize(slots);
    for (std::uint32_t k = 0; k < slots; ++k) {
        const std::string want = std::format("HairExt{}", k);
        RE::BSDynamicTriShape* sh = nullptr;
        for (auto* c : shapes) {
            const char* nm = c->name.c_str();
            if (nm && want == nm) { sh = c; break; }
        }
        if (!sh) return bad(std::format("'{}' has no shape {}", file, want));
        if (sh->GetTrishapeRuntimeData().vertexCount != verts)
            return bad(std::format("{} has {} vertices, its layout {} x {} x 2", want, sh->GetTrishapeRuntimeData().vertexCount, strands, points));
        auto* skin = sh->GetGeometryRuntimeData().skinInstance.get();
        if (!skin || !skin->skinData || !skin->skinPartition || skin->skinData->GetBoneCount() != 1)
            return bad(std::format("{} is not skinned to exactly one bone", want));
        if (npc || which == 0) {
            for (int other = 0; other < kFirstNpcPool + npc_length::kBanks; ++other) {
                if (other == which) continue;
                for (const auto& slot : ThePool(other).slots)
                    if (slot.proto->GetGeometryRuntimeData().skinInstance->skinPartition.get() == skin->skinPartition.get())
                        return bad(std::format("shared hair partition in '{}'", file));
            }
        }
        for (std::uint32_t j = 0; j < k; ++j)
            if (pl.slots[j].proto && pl.slots[j].proto->GetGeometryRuntimeData().skinInstance &&
                pl.slots[j].proto->GetGeometryRuntimeData().skinInstance->skinPartition.get() == skin->skinPartition.get())
                return bad(std::format("{} and HairExt{} share one skin partition", want, j));
        {
            auto& dyn = sh->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if (!dyn.dynamicData || dyn.dataSize < verts * 16u) return bad(std::format("{} has no dynamic vertex data", want));
        }
        pl.slots[k].proto = sh;
        pl.slots[k].name = want;
    }
    pl.root = root;
    pl.strands = strands;
    pl.points = points;
    pl.verts = verts;
    pl.loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    spdlog::info("hair length: template '{}' loaded in {:.1f} ms: {} slots, {} ribbons x {} points = {} vertices each", file, pl.loadMs,
                 slots, strands, points, verts);
    return true;
}

}

struct Part {
    Part() = default;
    Part(const Part&) = delete;
    Part& operator=(const Part&) = delete;
    ~Part() {
        if (gpuHandle.ref) gpuHandle.Clear();
        Pool& pl = ThePool(pool);
        for (auto& sl : pl.slots)
            if (sl.user == this) sl.user = nullptr;
    }
    int pool = 0;
    bool fine = false;
    std::shared_ptr<hs::split::Page> page;
    hs::FineRibbons ribs;
    Set* group = nullptr;
    std::uint32_t part = 0;
    std::string name, model;
    RE::FormID actorID = 0;
    bool player = false;
    int slot = -1;
    bool dead = false;
    RE::NiPointer<RE::NiNode> cloneRoot;
    RE::NiPointer<RE::BSDynamicTriShape> shape;
    RE::NiPointer<RE::NiAVObject> headBone;
    RE::NiPointer<RE::NiAVObject> skinBone;
    RE::NiPointer<RE::NiAVObject> spine;
    RE::NiPointer<RE::NiNode> parent;
    RE::NiPointer<RE::NiNode> layer0Parent;
    RE::NiPointer<RE::BSDynamicTriShape> layer0;
    RE::NiTransform skinToBone{};
    std::uint32_t headIdx = 0;
    std::uint32_t skinBoneIdx = 0;
    const void* matSeen = nullptr;
    std::uint32_t verts = 0, strands = 0, points = 0;
    std::vector<float> restDyn;
    std::vector<float> out;
    hs::PoseTrack track;
    std::vector<std::int32_t> fineId, fineIdWas;

    std::shared_ptr<const hs::TorsoShell> shellUse, shellOld;
    bool ran = false;
    hs::GearBox jobGear[hs::kMaxGearBoxes];

    hs::Hang hang;
    bool hangOk = false;
    hs::HangParams params;

    bool jobWant = false;
    bool jobUv = false;
    hs::HangParams jobParams;
    hs::HangPose jobPose;
    bool resultReady = false;
    bool anyShown = false;
    hs::HangStats st{};

    bool bufTried = false;
    std::uint32_t bufTries = 0, bufNext = 0;
    std::shared_ptr<SlotBuf> buf;
    gpu::Handle gpuHandle;
    std::vector<RE::NiPointer<RE::NiAVObject>> gpuBones;
    std::vector<RE::NiTransform> gpuBind;
    bool gpuDirty = true;
    std::shared_ptr<hs::tanq::Readback> rbReq;
    hs::TangentRest tanRest;
    std::vector<std::uint8_t> dirty;
    std::uint32_t turn = 0;
    bool tanReady = false;
    bool tanOn = false;
    bool tanWriting = false;

    float wetSeen = 0.0f;

    bool coatSent = false;

    bool coatHanded = false;
    std::vector<std::uint32_t> ribCol;
    std::vector<float> uvF;
    bool uvHave = false;
    std::uint32_t uvSeen = 0;
    bool uvFresh = false;
    bool fullPending = false;
    bool uvUp = false;
    std::uint32_t showAt = 0;
    bool culled = true;
    bool readyToShow = false;
    std::uint8_t hideFrames = 0;
    bool tempCulled = false;

    std::uintptr_t mvKey = 0;
    std::uint32_t mvRetry = 0;
    std::uint32_t mvUvVersion = 0, mvUvPending = 0, mvUvTick = 0;

    bool wantNow = false, wantPrev = false;
    bool raceMenu = false;
    std::uint32_t tick = 0;
    std::uint32_t headgearTick = 0;
    bool headgear = false;
    std::uint32_t serial = 0;

    double msStep = 0, msUv = 0, msWrite = 0, msMain = 0, upKB = 0;
    std::uint32_t runs = 0, presents = 0, frames = 0, shownFrames = 0, fullUploads = 0, uvBuilds = 0;
    float maxPush = 0.0f;
    float partnerPush = 0.0f;
    std::uint32_t helmThroughMax = 0;

    float segMax = 0.0f, segLong = 0.0f, chainSegMax = 0.0f;
    std::uint32_t segCut = 0, chainCut = 0, easeSeen = 0;
    std::chrono::steady_clock::time_point logAt{};
};

struct Set {
    Set() = default;
    Set(const Set&) = delete;
    Set& operator=(const Set&) = delete;
    static inline std::uint32_t made = 0;
    const std::uint32_t serial = ++made;
    std::string name;
    RE::FormID actorID = 0;
    bool player = false;

    hsp::shell::ActorPtr shellAct;
    hsp::cape::State cape;
    std::vector<std::unique_ptr<Part>> parts;
    std::uint32_t asked = 1;
    bool lively = false;
    std::uint32_t useParts = 1;
    std::uint32_t skinBoneIdx = 0;
    bool skinBoneChosen = false;
    bool rigidTie = false;
    std::unique_ptr<hs::BraidDrape> drape;
    bool moreDone = true;
    std::uint32_t moreTick = 0, moreTries = 0;
    std::uint32_t tick = 0;
    bool paced = false, cut = false, paceParallel = false;
    double poseTime = 0.0, poseWant = 0.0;

    double msWorker = 0, msMain = 0;
    std::uint32_t runs = 0, frames = 0;
    std::chrono::steady_clock::time_point logAt{};
};

void SetDeleter::operator()(Set* s) const { delete s; }

namespace {
std::vector<SetPtr>& Deferred() {
    static auto* v = new std::vector<SetPtr>();
    return *v;
}
std::atomic<bool> g_taskQueued{false};

void SetCulled(Part& s, bool cull) {
    if (cull && s.gpuHandle.ref) s.gpuHandle.Clear();
    if (!s.shape) return;
    if (s.shape->GetAppCulled() != cull) s.shape->SetAppCulled(cull);
    s.culled = cull;
}

void ReleaseSlot(Part& s) {
    s.gpuHandle.Clear();
    Pool& pl = ThePool(s.pool);
    if (s.slot >= 0 && std::size_t(s.slot) < pl.slots.size() && pl.slots[s.slot].user == &s) pl.slots[s.slot].user = nullptr;
    s.slot = -1;
    s.buf.reset();
    s.rbReq.reset();
    s.tanOn = s.tanWriting = s.tanReady = false;
    s.jobWant = s.jobUv = false;
    s.uvFresh = s.fullPending = s.uvUp = false;
}

struct WarmExt {
    std::string model;
    std::chrono::steady_clock::time_point savedAt{};
    hsp::shell::ActorPtr shellAct;
    std::vector<hs::Hang::WarmState> parts;
};
std::unordered_map<RE::FormID, WarmExt>& WarmCache() {
    static auto* m = new std::unordered_map<RE::FormID, WarmExt>();
    return *m;
}
void PurgeWarmCache() {
    if (!g_safePoint) return;
    const auto now = std::chrono::steady_clock::now();
    auto& m = WarmCache();
    for (auto it = m.begin(); it != m.end();) {
        if (now - it->second.savedAt > std::chrono::seconds(5)) it = m.erase(it);
        else ++it;
    }
}

int TakeSlot(Part* s, RE::FormID preferActor, const std::string& preferModel, std::uint32_t preferPart) {
    Pool& pl = ThePool(s->pool);
    if (preferActor && !preferModel.empty()) {
        for (std::size_t i = 0; i < pl.slots.size(); ++i) {
            auto& sl = pl.slots[i];
            if (!sl.user && sl.buf && sl.buf->uvValid && sl.buf->uvActor == preferActor &&
                sl.buf->uvModel == preferModel && sl.buf->uvPart == preferPart) {
                sl.user = s;
                return int(i);
            }
        }
    }
    for (std::size_t i = 0; i < pl.slots.size(); ++i)
        if (!pl.slots[i].user) {
            pl.slots[i].user = s;
            return int(i);
        }
    return -1;
}

void DropBuf(Slot& slot) {
    auto b = std::move(slot.buf);
    slot.buf.reset();
    if (!b) return;
    if (b->q) hs::tanq::Close(*b->q);
    b->qp.store(nullptr, std::memory_order_release);
    b->uvValid = false;
    if (b->swapped && b->target) { b->target->Release(); b->target = nullptr; }
    if (b->game) { b->game->Release(); b->game = nullptr; }
}

void UploadNow(Part& s, const std::vector<std::uint8_t>& now) {
    if (!s.buf || !s.buf->target) return;
    auto* ctx = D3DContext();
    if (!ctx) return;
    auto& b = *s.buf;
    if (auto* q = b.qp.load(std::memory_order_acquire)) hsp::tangpu::Drain(*q);
    static std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
    hs::dirtyRuns(now.data(), std::uint32_t(now.size()), 16, runs);
    if (!runs.empty()) s.gpuDirty = true;
    const std::uint32_t per = s.points * 2;
    for (const auto& [a, e] : runs) {
        const std::uint32_t v0 = a * per, v1 = std::min(e * per, b.count);
        if (v1 <= v0) continue;
        const D3D11_BOX box{v0 * b.stride, 0, 0, v1 * b.stride, 1, 1};
        ctx->UpdateSubresource(b.target, 0, &box, b.data.data() + std::size_t(v0) * b.stride, 0, 0);
        s.upKB += double(v1 - v0) * b.stride / 1024.0;
    }
}
void UploadDirty(Part& s) {
    if (!s.buf || !s.buf->target || s.dirty.empty()) return;
    static std::vector<std::uint8_t> now;
    hs::takeDirty(s.dirty, s.turn++, 3, now);
    UploadNow(s, now);
}

void QueueDirty(Part& s, std::uint8_t* dirty, std::uint32_t units, std::uint32_t per) {
    if (!s.buf || !s.buf->target || !units) return;
    auto& b = *s.buf;
    if (!b.q) {
        b.q = hsp::tangpu::Open(b.target);
        b.qp.store(b.q.get(), std::memory_order_release);
    }
    const auto st = b.q->publish(b.data.data(), b.stride, b.count, per, dirty, units, 16);
    if (!st.runs) return;
    s.gpuDirty = true;
    hsp::tangpu::NotePath(true, ::GetCurrentThreadId(), 0);
    s.upKB += double(st.bytes) / 1024.0;
}

bool UploadAll(Part& s, D3D d3d) {
    if (!s.buf || !s.buf->target || d3d == D3D::kNone) return false;
    auto& b = *s.buf;
    if (d3d == D3D::kQueue) {
        std::uint8_t all = 1;
        QueueDirty(s, &all, 1, b.count);
    } else {
        auto* ctx = D3DContext();
        if (!ctx) return false;
        if (auto* q = b.qp.load(std::memory_order_acquire)) hsp::tangpu::Drain(*q);
        ctx->UpdateSubresource(b.target, 0, nullptr, b.data.data(), 0, 0);
        s.upKB += double(b.count) * b.stride / 1024.0;
    }
    std::fill(s.dirty.begin(), s.dirty.end(), std::uint8_t(0));
    s.gpuDirty = true;
    ++s.fullUploads;
    if (s.uvHave && !s.fine) {
        b.uvActor = s.actorID;
        b.uvModel = s.model;
        b.uvPart = s.part;
        b.uvLen = s.hang.lengthNow();
        b.uvEndZ = s.params.endZ;
        b.uvRag = s.params.ragged;
        b.uvWidth = s.params.width;
        b.uvVar = s.params.variation;
        b.uvTaper = s.params.taper;
        b.uvF = s.uvF;
        b.uvValid = true;
    }
    return true;
}

void StopTangents(Part& s, const char* why) {
    if (!s.tanWriting) return;
    s.tanWriting = false;
    s.tanOn = false;
    s.track.clear();
    if (s.buf && s.buf->nbtOk && s.buf->rest8.size() >= std::size_t(s.verts) * 8 && s.buf->data.size() >= std::size_t(s.verts) * s.buf->stride) {
        auto& b = *s.buf;
        for (std::uint32_t v = 0; v < s.verts; ++v) std::memcpy(&b.data[std::size_t(v) * b.stride + b.nbtOff], &b.rest8[std::size_t(v) * 8], 8);
        s.fullPending = true;
    }
    for (std::uint32_t v = 0; v < s.verts && std::size_t(v) * 4 + 3 < s.out.size(); ++v) s.out[v * 4 + 3] = s.restDyn[v * 4 + 3];
    if (s.shape) {
        auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= s.verts * 16u) {
            auto* d = static_cast<float*>(dyn.dynamicData);
            for (std::uint32_t v = 0; v < s.verts; ++v) d[v * 4 + 3] = s.restDyn[v * 4 + 3];
        }
    }
    spdlog::info("hair length: '{}': live tangents stopped ({}): the template's tangent bytes and w are back", s.name, why);
}

void SetupBuffer(Part& s, D3D d3d) {
    s.bufTried = true;
    ++s.bufTries;
    s.bufNext = s.serial + kBufEvery;
    auto fail = [&](const std::string& why) {
        s.dead = s.bufTried;
        spdlog::info("hair length: '{}': no copy of slot {}'s vertex buffer{}: {}", s.name, s.slot,
                     s.bufTried ? " (the added hair has no texture coordinates of its own: it is not drawn)" : " yet", why);
    };
    Pool& pl = ThePool(s.pool);
    if (s.slot < 0 || std::size_t(s.slot) >= pl.slots.size() || pl.slots[s.slot].user != &s) return fail("no slot");
    Slot& slot = pl.slots[s.slot];
    auto* skin = s.shape ? s.shape->GetGeometryRuntimeData().skinInstance.get() : nullptr;
    auto* part = skin ? skin->skinPartition.get() : nullptr;
    if (!part || part->numPartitions == 0) return fail("no skin partition");
    ID3D11Buffer* vb = nullptr;
    std::vector<RE::BSGraphics::TriShape*> owners;
    for (std::uint32_t pi = 0; pi < part->numPartitions; ++pi) {
        auto* rd = part->partitions[pi].buffData;
        auto* b = rd ? reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer) : nullptr;
        if (!b) {
            s.bufTried = s.bufTries >= kBufTries;
            return fail(std::format("partition {} has no vertex buffer yet (try {} of {})", pi, s.bufTries, kBufTries));
        }
        if (vb && b != vb) return fail("the partitions draw from different vertex buffers");
        vb = b;
        if (std::find(owners.begin(), owners.end(), rd) == owners.end()) owners.push_back(rd);
    }
    bool kept = false;
    if (slot.buf && slot.buf->target == vb && slot.buf->count == s.verts && slot.buf->data.size() >= std::size_t(s.verts) * slot.buf->stride) {
        kept = true;
        s.rbReq.reset();
    } else {
        if (slot.buf) DropBuf(slot);
        ID3D11Device* dev = nullptr;
        auto* ctx = D3DContext(&dev);
        if (!ctx || !dev) return fail("no D3D11 device");
        RE::BSGraphics::VertexDesc vd = owners[0]->vertexDesc;
        D3D11_BUFFER_DESC bd{};
        vb->GetDesc(&bd);
        if (!s.verts || bd.ByteWidth % s.verts != 0 || bd.ByteWidth / s.verts < 12)
            return fail(std::format("buffer of {} bytes does not hold {} vertices", bd.ByteWidth, s.verts));

        std::vector<std::uint8_t> hookCopy;
        if (d3d == D3D::kQueue) {
            if (!s.rbReq || s.rbReq->src != static_cast<void*>(vb)) s.rbReq = hsp::tangpu::RequestReadback(vb);
            const int st = s.rbReq->state.load(std::memory_order_acquire);
            if (st == 0) {
                s.bufTried = false;
                --s.bufTries;
                s.bufNext = s.serial + 1;
                return;
            }
            const auto req = std::move(s.rbReq);
            if (st != 1) return fail("render hook readback: " + req->why);
            hookCopy = std::move(req->bytes);
            if (hookCopy.size() != bd.ByteWidth) return fail(std::format("render hook readback: {} bytes, the buffer has {}", hookCopy.size(), bd.ByteWidth));
        }
        auto b = std::make_shared<SlotBuf>();
        b->count = s.verts;
        b->stride = bd.ByteWidth / s.verts;
        b->usage = int(bd.Usage);
        const std::uint32_t full = vd.GetSize();
        std::uint32_t uvOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
        std::uint32_t nOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_NORMAL), tOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_BINORMAL);
        std::uint32_t cOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_COLOR);
        if (b->stride != full) {
            const std::uint32_t pos = full > b->stride ? full - b->stride : 0;
            if (b->stride > full) return fail(std::format("vertex size {} vs format {}", b->stride, full));
            uvOff = uvOff >= pos ? uvOff - pos : 0;
            nOff = nOff >= pos ? nOff - pos : 0;
            tOff = tOff >= pos ? tOff - pos : 0;
            cOff = cOff >= pos ? cOff - pos : 0;
        }
        if (!vd.HasFlag(RE::BSGraphics::Vertex::VF_UV) || uvOff + 4 > b->stride) return fail("the vertex format has no UVs where expected");
        b->uvOff = uvOff;
        b->colOk = vd.HasFlag(RE::BSGraphics::Vertex::VF_COLORS) && cOff + 4 <= b->stride && cOff >= uvOff + 4;
        b->colOff = cOff;
        const bool hasNbt = vd.HasFlag(RE::BSGraphics::Vertex::VF_NORMAL) && vd.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT) && tOff == nOff + 4 &&
                            nOff + 8 <= b->stride;
        if (d3d == D3D::kQueue) {
            b->data = std::move(hookCopy);
        } else {
            D3D11_BUFFER_DESC sd = bd;
            sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0;
            ID3D11Buffer* staging = nullptr;
            if (FAILED(dev->CreateBuffer(&sd, nullptr, &staging)) || !staging) return fail("could not create a staging buffer");
            ctx->CopyResource(staging, vb);
            D3D11_MAPPED_SUBRESOURCE ms{};
            if (FAILED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &ms))) { staging->Release(); return fail("could not read the vertex buffer"); }
            b->data.assign(static_cast<const std::uint8_t*>(ms.pData), static_cast<const std::uint8_t*>(ms.pData) + bd.ByteWidth);
            ctx->Unmap(staging, 0);
            staging->Release();
        }
        std::uint32_t unitN = 0;
        if (hasNbt)
            for (std::uint32_t v = 0; v < b->count; ++v) {
                const std::uint8_t* q = &b->data[std::size_t(v) * b->stride + nOff];
                auto d = [](std::uint8_t x) { return float(x) / 127.5f - 1.0f; };
                const hs::V3 n{d(q[0]), d(q[1]), d(q[2])}, t{d(q[4]), d(q[5]), d(q[6])};
                if (std::fabs(hs::len(n) - 1.0f) < 0.05f && std::fabs(hs::len(t) - 1.0f) < 0.05f && std::fabs(hs::dot(n, t)) < 0.2f) ++unitN;
            }
        b->nbtOk = hasNbt && unitN >= b->count - b->count / 100;
        if (b->nbtOk) {
            b->nbtOff = nOff;
            b->rest8.resize(std::size_t(b->count) * 8);
            for (std::uint32_t v = 0; v < b->count; ++v) std::memcpy(&b->rest8[std::size_t(v) * 8], &b->data[std::size_t(v) * b->stride + nOff], 8);
        }
        b->owners = owners;
        if (bd.Usage == D3D11_USAGE_DEFAULT) {
            b->target = vb;
        } else {
            D3D11_BUFFER_DESC od = bd;
            od.Usage = D3D11_USAGE_DEFAULT; od.CPUAccessFlags = 0;
            D3D11_SUBRESOURCE_DATA init{b->data.data(), 0, 0};
            if (SUCCEEDED(dev->CreateBuffer(&od, &init, &b->target)) && b->target) {
                b->orig = vb;
                b->swapped = true;
                for (auto* rd : owners) rd->vertexBuffer = reinterpret_cast<REX::W32::ID3D11Buffer*>(b->target);
            } else {
                b->target = nullptr;
            }
        }
        if (!b->target) return fail(std::format("the buffer is not updatable (usage {})", int(bd.Usage)));
        vb->AddRef();
        b->game = vb;
        slot.buf = b;
        if (!b->nbtOk)
            spdlog::info("hair length: slot {}: the normal / tangent bytes are not where the format says ({} of {} unit): no live tangents", s.slot,
                         unitN, b->count);
    }
    auto& b = *slot.buf;

    if (b.nbtOk)
        for (std::uint32_t v = 0; v < b.count; ++v) std::memcpy(&b.data[std::size_t(v) * b.stride + b.nbtOff], &b.rest8[std::size_t(v) * 8], 8);
    s.buf = slot.buf;
    s.uvHave = s.uvFresh = s.uvUp = false;
    s.fullPending = false;
    std::string tan = "no live tangents";
    if (b.nbtOk) {
        std::vector<hs::V3> rest(s.verts);
        std::vector<float> restW(s.verts);
        for (std::uint32_t v = 0; v < s.verts; ++v) {
            rest[v] = {s.restDyn[v * 4], s.restDyn[v * 4 + 1], s.restDyn[v * 4 + 2]};
            restW[v] = s.restDyn[v * 4 + 3];
        }
        std::string why;
        if (hs::buildTangentRest(rest, s.strands, s.points, b.rest8.data(), restW.data(), s.verts, s.tanRest, why)) {
            s.tanReady = true;
            tan = std::format("live tangents ready ({} handedness +1, {} degenerate rest points){}", s.tanRest.posHand, s.tanRest.degen,
                              Cfg().liveTangents ? "" : ", off in the settings");
        } else {
            tan = "no live tangents: " + why;
        }
    }
    s.dirty.assign(s.strands, 0);
    vb->AddRef();
    const ULONG d3dRefs = vb->Release();
    const std::uint32_t triRefs = owners[0]->refCount, partRefs = part->GetRefCount();
    spdlog::info("hair length: '{}': slot {} vertex buffer {} (D3D refs {}, TriShape refs {}, NiSkinPartition {} refs {}){}: {} vertices, {} bytes "
                 "each, UV at {}, normal/tangent at {}, colour at {}{}, usage {}{}; {}",
                 s.name, s.slot, static_cast<const void*>(vb), d3dRefs, triRefs, static_cast<const void*>(part), partRefs,
                 kept ? ", record kept from the slot's last user" : "", b.count, b.stride, b.uvOff, b.nbtOff, b.colOff, b.colOk ? "" : " (not used)",
                 b.usage, b.swapped ? ", updatable copy" : "", tan);
}

bool WriteUV(Part& s) {
    auto& b = *s.buf;
    b.uvValid = false;
    s.hang.buildUV(s.uvF);
    if (s.uvF.size() != std::size_t(s.verts) * 2 || b.data.size() < std::size_t(s.verts) * b.stride) return false;
    for (std::uint32_t v = 0; v < s.verts; ++v) {
        float u = s.uvF[std::size_t(v) * 2], w = s.uvF[std::size_t(v) * 2 + 1];
        if (!(std::fabs(u) < 16.0f)) u = s.uvF[std::size_t(v) * 2] = 0.0f;
        if (!(std::fabs(w) < 16.0f)) w = s.uvF[std::size_t(v) * 2 + 1] = 0.0f;
        const std::uint16_t h[2] = {FloatToHalf(u), FloatToHalf(w)};
        std::uint8_t* p = &b.data[std::size_t(v) * b.stride];
        std::memcpy(p + b.uvOff, h, 4);
        if (b.colOk) {
            const std::size_t k = s.points ? std::size_t(v) / (std::size_t(s.points) * 2) : 0;
            const std::uint32_t c = k < s.ribCol.size() ? s.ribCol[k] : 0xFFFFFFFFu;
            std::memcpy(p + b.colOff, &c, 4);
        }
    }
    return true;
}

void MirrorLook(Part& s) {
    if (!s.shape || !s.layer0) return;
    auto* hm = MaterialOf(s.layer0.get());
    if (!hm) return;
    if (hm != s.matSeen && g_safePoint) {
        const bool ok = CopyMaterial(s.shape.get(), hm);
        if (s.matSeen) spdlog::info("hair length: '{}': the hair got a new material: {}", s.name, ok ? "copied" : "NOT copied");
        s.matSeen = hm;
    }
    if (!hsp::render::CommunityShadersLoaded()) hsp::render::MirrorShade(s.layer0.get(), s.shape.get());
    if (auto* lm = MaterialOf(s.shape.get())) {
        lm->specularPower = hm->specularPower;
        lm->specularColorScale = hm->specularColorScale;
        lm->specularColor = hm->specularColor;
        if (hm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint && lm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint)
            static_cast<RE::BSLightingShaderMaterialHairTint*>(lm)->tintColor = static_cast<RE::BSLightingShaderMaterialHairTint*>(hm)->tintColor;

        if (s.player && Cfg().coatPass && !s.coatSent && s.wetSeen > 0.01f && lm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
            auto& t = static_cast<RE::BSLightingShaderMaterialHairTint*>(lm)->tintColor;
            const float w = s.wetSeen, k = 1.0f - std::clamp(Cfg().coatSky, 0.0f, 0.9f) * w;
            const float mx = std::max({t.red, t.green, t.blue, 1e-3f});
            const bool cs = hsp::render::CommunityShadersLoaded();
            const float tk = cs ? 1.0f : hs::wet::TintScaleVanilla(w, Cfg().wetDarkenVanilla);
            const float dry = cs ? 1.0f : hs::wet::PartLight(t.red / tk, t.green / tk, t.blue / tk, hsp::render::SceneLight(Cfg().shadeLight));
            auto f = [&](float c) {
                const float pass = k * std::pow(std::max(c / mx, 0.05f), 0.6f * w);
                return c * (cs ? pass : hs::wet::WetFade(tk, pass, dry, Cfg().shadeLight));
            };
            t = {f(t.red), f(t.green), f(t.blue)};
        }

        if (Cfg().hairLengthDebugTint && lm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint)
            static_cast<RE::BSLightingShaderMaterialHairTint*>(lm)->tintColor = {2.0f, 0.0f, 0.0f};
    }

    auto* hp = s.layer0->GetGeometryRuntimeData().shaderProperty.get();
    auto* ep = s.shape->GetGeometryRuntimeData().shaderProperty.get();
    if (hp && ep) {
        using F = RE::BSShaderProperty::EShaderPropertyFlag;
        using F8 = RE::BSShaderProperty::EShaderPropertyFlag8;
        const bool cast = hp->flags.all(F::kCastShadows), recv = hp->flags.all(F::kReceiveShadows);
        if (ep->flags.all(F::kCastShadows) != cast) ep->SetFlags(F8::kCastShadows, cast);
        if (ep->flags.all(F::kReceiveShadows) != recv) ep->SetFlags(F8::kReceiveShadows, recv);
        const bool character = hp->flags.all(F::kCharacterLighting);
        if (hp != ep && s.hangOk && !s.fine && !s.page && ep->flags.all(F::kCharacterLighting) != character)
            ep->SetFlags(F8::kCharacterLighting, character);
    }
}

RE::NiNode* AttachParentFor(const AttachIn& in) { return in.layer0 ? in.layer0->parent : nullptr; }

void FinishDetach(Part& s) {
    if (!s.shape) return;
    if (auto* p = s.shape->parent) p->DetachChild(s.shape.get());
    hsp::ParkSkinBones(s.shape.get());
}

}

static std::unique_ptr<Part> AttachPart(Set& grp, const AttachIn& in, std::uint32_t partIdx, std::string& why, bool* final) {
    if (final) *final = false;
    if (!in.actor || !in.layer0 || !in.headNode || !in.layer0->parent || !in.sim) { why = "no hair shape, head bone, face node or solver"; return nullptr; }
    int pool = in.page ? 2 : in.fine ? 1 : 0;
    if (!pool && !in.player) {
        for (pool = kFirstNpcPool; pool < kFirstNpcPool + npc_length::kBanks; ++pool) {
            if (!LoadPool(why, pool)) continue;
            const auto& slots = ThePool(pool).slots;
            if (std::any_of(slots.begin(), slots.end(), [](const auto& slot) { return !slot.user; })) break;
        }
        if (pool == kFirstNpcPool + npc_length::kBanks) {
            if (why.empty()) why = "no free NPC length slot";
            return nullptr;
        }
    } else if (!LoadPool(why, pool)) {
        if (final) *final = true;
        return nullptr;
    }
    Pool& pl = ThePool(pool);
    std::unique_ptr<Part> set(new Part());
    set->fine = in.fine;
    set->pool = pool;
    set->group = &grp;
    set->part = partIdx;
    set->name = in.name;
    set->model = in.model;
    set->actorID = in.actor->GetFormID();
    set->player = in.player;
    set->strands = pl.strands;
    set->points = pl.points;
    set->verts = pl.verts;
    set->params = in.params;

    const auto c0 = std::chrono::steady_clock::now();
    if (in.page) {
        in.page->init(pl.strands, pl.points);
        set->page = in.page;
        set->name = std::format("{} [split ends {}]", in.name, partIdx + 1);
    } else if (in.fine) {
        if (!set->ribs.init(pl.strands, pl.points)) { why = "the template has too few points"; if (final) *final = true; return nullptr; }
        set->name = in.name + " [bent strands]";
    } else {
        hs::HangInit hi;
        hi.sim = in.sim;
        hi.skinToHead = in.skinToHead;
        hi.uv = in.uv;
        hi.strandCard = in.strandCard;
        hi.strands = pl.strands;
        hi.points = pl.points;
        hi.seed = in.actor->GetFormID();
        hi.marks = in.marks;

        hi.part = partIdx;
        hi.parts = in.player ? std::clamp<std::uint32_t>(in.parts, 1u, std::uint32_t(pl.slots.size())) : 1u;
        if (!set->hang.init(hi, in.params, why)) { if (final) *final = true; return nullptr; }
        if (set->hang.strands() != pl.strands || set->hang.points() != pl.points) {
            why = std::format("the hanging hair was built for {} x {} points, the template has {} x {}", set->hang.strands(), set->hang.points(),
                              pl.strands, pl.points);
            return nullptr;
        }
        set->hangOk = true;

        set->ribCol.assign(pl.strands, 0xFFFFFFFFu);
        if (in.col && in.sim) {
            const std::uint32_t P0 = in.sim->layout().points, S0 = in.sim->layout().strands;
            for (std::uint32_t k = 0; k < pl.strands; ++k) {
                const std::int32_t par = set->hang.parentOf(k), cut = set->hang.startOf(k);
                if (par >= 0 && cut >= 0 && std::uint32_t(par) < S0 && std::uint32_t(cut) < P0)
                    set->ribCol[k] = in.col[(std::size_t(par) * P0 + std::size_t(cut)) * 2];
            }
        }
        set->st = set->hang.stats();
        if (set->st.parts > 1) set->name = std::format("{} [part {} of {}]", in.name, partIdx + 1, set->st.parts);

        if (partIdx == 0) {
            std::uint32_t bestIdx = in.headIdx;
            if (auto* s0 = in.layer0->GetGeometryRuntimeData().skinInstance.get();
                !set->st.tailBundle && s0 && s0->skinData && s0->bones && in.sim) {
                const std::uint32_t nb0 = s0->skinData->GetBoneCount();
                const auto& pskin = in.sim->pointSkin();
                const std::uint32_t P0 = in.sim->layout().points, S0 = in.sim->layout().strands;
                if (nb0 > 1 && nb0 <= 512 && pskin.size() == std::size_t(S0) * P0) {
                    std::vector<double> bw(nb0, 0.0);
                    double wTot = 0.0;
                    for (std::uint32_t k = 0; k < pl.strands; ++k) {
                        const std::int32_t par = set->hang.parentOf(k), ja = set->hang.startOf(k);
                        if (par < 0 || ja < 0 || std::uint32_t(par) >= S0 || std::uint32_t(ja) >= P0) continue;
                        const hs::PointSkin& ps = pskin[std::size_t(par) * P0 + std::size_t(ja)];
                        for (int m = 0; m < 4; ++m) {
                            if (ps.w[m] > 0.0f && ps.bone[m] < nb0) {
                                bw[ps.bone[m]] += double(ps.w[m]);
                                wTot += double(ps.w[m]);
                            }
                        }
                    }
                    if (wTot > 1e-6) {
                        std::uint32_t topB = in.headIdx;
                        double topW = 0.0, nonHeadW = 0.0;
                        for (std::uint32_t b = 0; b < nb0; ++b) {
                            if (b == in.headIdx || !s0->bones[b]) continue;
                            nonHeadW += bw[b];
                            if (bw[b] > topW) { topW = bw[b]; topB = b; }
                        }
                        if (topB != in.headIdx && topW >= 0.60 * wTot) {
                            bestIdx = topB;
                        } else if (topB != in.headIdx && nonHeadW >= 0.60 * wTot) {
                            std::uint32_t ancB = topB;
                            double ancW = topW;
                            auto isAncestorOf = [](RE::NiAVObject* anc, RE::NiAVObject* node) -> bool {
                                for (int depth = 0; node && depth < 16; ++depth, node = node->parent)
                                    if (node == anc) return true;
                                return false;
                            };
                            for (std::uint32_t b = 0; b < nb0; ++b) {
                                if (b == in.headIdx || !s0->bones[b] || bw[b] < 0.05 * wTot) continue;
                                double subW = 0.0;
                                for (std::uint32_t o = 0; o < nb0; ++o)
                                    if (o != in.headIdx && s0->bones[o] && bw[o] > 0.0 && isAncestorOf(s0->bones[b], s0->bones[o]))
                                        subW += bw[o];
                                if (subW > ancW + 1e-6) { ancW = subW; ancB = b; }
                            }
                            bestIdx = ancB;
                        }
                    }
                }
            }

            std::string meshKey = in.model;
            for (char& c : meshKey) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (meshKey.ends_with("femaledarkelfhair03.nif"))
                bestIdx = in.headIdx;
            grp.skinBoneIdx = bestIdx;
            grp.skinBoneChosen = true;
        }
    }
    const double initMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    auto* parent = AttachParentFor(in);
    if (!parent) { why = "no node to attach to"; return nullptr; }
    set->slot = TakeSlot(set.get(), set->actorID, set->model, partIdx);
    if (set->slot < 0) { why = std::format("all {} slots of the template are in use", pl.slots.size()); return nullptr; }
    Slot& slot = pl.slots[set->slot];
    auto refuse = [&](std::string w) {
        why = std::move(w);
        ReleaseSlot(*set);
        return std::unique_ptr<Part>();
    };

    RE::NiPointer<RE::NiObject> cl(pl.root->Clone());
    auto* clRoot = cl ? cl->AsNode() : nullptr;
    if (!clRoot) return refuse("the clone has no root node");
    std::vector<RE::BSDynamicTriShape*> mine;
    CollectDyn(clRoot, 0, mine);
    RE::BSDynamicTriShape* sh = nullptr;
    for (auto* c : mine) {
        const char* nm = c->name.c_str();
        if (nm && slot.name == nm) { sh = c; break; }
    }
    auto* ps = slot.proto;
    if (!sh || sh == ps) return refuse(std::format("the clone has no shape {}", slot.name));
    set->shape = RE::NiPointer<RE::BSDynamicTriShape>(sh);
    set->cloneRoot = RE::NiPointer<RE::NiNode>(clRoot);

    for (auto* c : mine) {
        if (c == sh) continue;
        const char* nm = c->name.c_str();
        RE::BSDynamicTriShape* cp = nullptr;
        for (auto& o : pl.slots)
            if (nm && o.name == nm) { cp = o.proto; break; }
        auto* cs = c->GetGeometryRuntimeData().skinInstance.get();
        auto* cps = cp ? cp->GetGeometryRuntimeData().skinInstance.get() : nullptr;
        if (!cs || !cps || cs == cps || !cs->skinData || cs->skinData->GetBoneCount() != 1 || !cs->boneWorldTransforms) continue;
        hsp::OwnBoneTransforms(cs, cps, 1);
    }
    mine.clear();
    const std::uint32_t nv = sh->GetTrishapeRuntimeData().vertexCount;
    if (nv != pl.verts) return refuse(std::format("the clone has {} vertices, the template {}", nv, pl.verts));
    auto& g = sh->GetGeometryRuntimeData();
    auto& pg = ps->GetGeometryRuntimeData();
    auto* skin = g.skinInstance.get();
    auto* pskin = pg.skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms || skin == pskin || (pskin && skin->bones == pskin->bones))
        return refuse("the clone shares its skin with the loaded template");
    if (skin->skinData->GetBoneCount() != 1) return refuse(std::format("the template is skinned to {} bones (expected 1)", skin->skinData->GetBoneCount()));

    const bool ownedList = hsp::OwnBoneTransforms(skin, pskin, 1);
    {
        auto& d1 = sh->GetDynamicTrishapeRuntimeData();
        auto& d0 = ps->GetDynamicTrishapeRuntimeData();
        if (!d1.dynamicData || d1.dynamicData == d0.dynamicData || d1.dataSize < nv * 16u) return refuse("the clone shares its vertex data with the loaded template");
    }
    if (g.shaderProperty && g.shaderProperty == pg.shaderProperty) {
        RE::NiPointer<RE::NiObject> pc(g.shaderProperty->Clone());
        auto* np = netimmerse_cast<RE::BSShaderProperty*>(pc.get());
        if (!np || np == pg.shaderProperty.get()) return refuse("could not copy the template's shader property");
        g.shaderProperty = RE::NiPointer<RE::BSShaderProperty>(np);
    }
    if (!netimmerse_cast<RE::BSLightingShaderProperty*>(g.shaderProperty.get())) return refuse("the template has no lighting shader");
    {
        auto& dyn = sh->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        const float* src = static_cast<const float*>(dyn.dynamicData);
        set->restDyn.assign(src, src + std::size_t(nv) * 4);
    }
    set->out = set->restDyn;
    if (!in.fine) set->uvF.reserve(std::size_t(nv) * 2);
    auto* part = skin->skinPartition.get();
    auto* rd = part && part->numPartitions ? part->partitions[0].buffData : nullptr;
    auto* vb = rd ? reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer) : nullptr;
    D3D11_BUFFER_DESC bd{};
    if (vb) vb->GetDesc(&bd);

    auto& g0 = in.layer0->GetGeometryRuntimeData();
    auto* hairMat = MaterialOf(in.layer0);
    auto* s0 = g0.skinInstance.get();
    auto* head = in.headNode;
    std::uint32_t skinIdx = in.headIdx;
    RE::NiAVObject* skinNode = head;
    if (grp.skinBoneChosen && grp.skinBoneIdx != in.headIdx && s0 && s0->skinData && s0->bones &&
        grp.skinBoneIdx < s0->skinData->GetBoneCount() && s0->bones[grp.skinBoneIdx]) {
        skinIdx = grp.skinBoneIdx;
        skinNode = s0->bones[skinIdx];
    }
    set->headBone = RE::NiPointer<RE::NiAVObject>(head);
    set->skinBone = RE::NiPointer<RE::NiAVObject>(skinNode);
    set->headIdx = in.headIdx;
    set->skinBoneIdx = skinIdx;
    if (auto* root3d = in.actor->Get3D(false)) {
        const RE::BSFixedString spineName(kSpineName);
        set->spine = RE::NiPointer<RE::NiAVObject>(root3d->GetObjectByName(spineName));
    }
    skin->bones[0] = skinNode;
    skin->boneWorldTransforms[0] = &skinNode->world;
    skin->rootParent = (s0 && s0->rootParent) ? s0->rootParent : static_cast<RE::NiAVObject*>(parent);
    set->skinToBone = skin->skinData->GetBoneDataSkinToBone(0);
    const float boneBoundR = skin->skinData->GetBoneDataBound(0).radius;
    g.alphaProperty = g0.alphaProperty;
    const bool matOk = hairMat && CopyMaterial(sh, hairMat);
    set->matSeen = hairMat;
    sh->GetFlags().set(RE::NiAVObject::Flag::kNoDecals);
    set->parent = RE::NiPointer<RE::NiNode>(parent);
    set->layer0Parent = RE::NiPointer<RE::NiNode>(in.layer0->parent);
    set->layer0 = RE::NiPointer<RE::BSDynamicTriShape>(in.layer0);
    MirrorLook(*set);

    if (sh->parent) sh->parent->DetachChild(sh);
    sh->SetAppCulled(true);
    set->culled = true;
    set->parent->AttachChild(sh, true);
    RE::NiUpdateData ud{};
    sh->Update(ud);
    bool cast = false, recv = false;
    if (auto* ep = g.shaderProperty.get()) {
        cast = ep->flags.all(RE::BSShaderProperty::EShaderPropertyFlag::kCastShadows);
        recv = ep->flags.all(RE::BSShaderProperty::EShaderPropertyFlag::kReceiveShadows);
    }
    const auto& wb = sh->worldBound;
    const auto& hp = head->world.translate;
    const char* pn = set->parent->name.c_str();
    bool uvCacheHit = false;
    if (!in.fine && slot.buf && slot.buf->target && slot.buf->target == vb && slot.buf->count == nv &&
        slot.buf->data.size() >= std::size_t(nv) * slot.buf->stride) {
        auto& b = *slot.buf;
        set->buf = slot.buf;
        set->bufTried = true;
        set->dirty.assign(set->strands, 0);
        if (b.nbtOk) {
            std::vector<hs::V3> rest(set->verts);
            std::vector<float> restW(set->verts);
            for (std::uint32_t v = 0; v < set->verts; ++v) {
                rest[v] = {set->restDyn[v * 4], set->restDyn[v * 4 + 1], set->restDyn[v * 4 + 2]};
                restW[v] = set->restDyn[v * 4 + 3];
            }
            std::string twhy;
            if (hs::buildTangentRest(rest, set->strands, set->points, b.rest8.data(), restW.data(), set->verts, set->tanRest, twhy))
                set->tanReady = true;
        }
        auto closeF = [](float a, float b2) { return std::fabs(a - b2) < 1e-4f; };
        if (b.uvValid && b.uvActor == set->actorID && b.uvModel == set->model && b.uvPart == partIdx &&
            closeF(set->params.length, b.uvLen) && closeF(set->params.endZ, b.uvEndZ) &&
            closeF(set->params.ragged, b.uvRag) && closeF(set->params.width, b.uvWidth) &&
            closeF(set->params.variation, b.uvVar) && closeF(set->params.taper, b.uvTaper) &&
            b.uvF.size() == std::size_t(nv) * 2) {
            set->uvF = b.uvF;
            set->uvHave = true;
            set->uvSeen = set->hang.uvVersion();
            set->uvUp = true;
            set->showAt = 0;
            set->uvFresh = false;
            set->fullPending = false;
            uvCacheHit = true;
        } else {
            if (b.nbtOk)
                for (std::uint32_t v = 0; v < b.count; ++v)
                    std::memcpy(&b.data[std::size_t(v) * b.stride + b.nbtOff], &b.rest8[std::size_t(v) * 8], 8);
            set->uvHave = set->uvFresh = set->uvUp = false;
            set->fullPending = false;
        }
    }
    (void)uvCacheHit;
    spdlog::info("hair length: '{}' ({:08X}): slot {} of {} ('{}': {} ribbons x {} points, {} vertices) attached under '{}' (flags {:#x}); "
                 "{} chains, {} ribbons with a parent{}, {:.0f}% of the hair's strands fall, longest {:.1f} units, built in {:.1f} ms; head bone "
                 "'{}'{}, spine {}; hair material {}, shadows cast {} / receive {}{}; vertex buffer {} ({} bytes, D3D usage {}), NiSkinPartition {} "
                 "({}); world bound centre ({:.1f}, {:.1f}, {:.1f}) radius {:.1f}, model bound radius {:.1f}, bone bound radius {:.1f}, head at "
                 "({:.1f}, {:.1f}, {:.1f})",
                 set->name, set->actorID, set->slot, pl.slots.size(), slot.name, pl.strands, pl.points, nv, pn ? pn : "",
                 set->parent->GetFlags().underlying(), set->st.chains, set->st.ribbons,

                 set->st.faceKept ? std::format(" ({} strands at the face keep their length, {} of them marked to grow)", set->st.faceKept,
                                                set->st.markedFace)
                                  : std::string(),
                 set->st.fallShare * 100.0f, set->st.maxLength, initMs,
                 head->name.c_str() ? head->name.c_str() : "",
                 skinNode != head ? std::format(" (skin bone '{}' [{}])", skinNode->name.c_str() ? skinNode->name.c_str() : "", skinIdx) : std::string(),
                 set->spine ? "found" : "NOT FOUND (the head alone carries the inertia)",
                 matOk ? "copied" : "NOT COPIED", cast ? "on" : "off", recv ? "on" : "off", ownedList ? "; own bone transform list made" : "",
                 static_cast<const void*>(vb), bd.ByteWidth, int(bd.Usage), static_cast<const void*>(part),
                 pskin && part == pskin->skinPartition.get() ? "shared with the template" : "own", wb.center.x, wb.center.y, wb.center.z, wb.radius,
                 sh->GetModelData().modelBound.radius, boneBoundR, hp.x, hp.y, hp.z);
    return set;
}

static bool PartAlive(const Part& s) {
    if (!s.layer0 || !s.layer0Parent || s.layer0->parent != s.layer0Parent.get() || !s.headBone || !s.skinBone) return false;
    if (s.skinBoneIdx != s.headIdx) {
        auto* s0 = s.layer0->GetGeometryRuntimeData().skinInstance.get();
        if (!s0 || !s0->skinData || !s0->bones || s.skinBoneIdx >= s0->skinData->GetBoneCount() || s0->bones[s.skinBoneIdx] != s.skinBone.get())
            return false;
    }
    return s.shape && s.parent && s.shape->parent == s.parent.get();
}

bool Alive(const Set& g) {
    if (g.parts.empty()) return false;
    for (const auto& pp : g.parts)
        if (!PartAlive(*pp)) return false;
    return true;
}

void Detach(SetPtr sp, const std::string& why, bool safePoint, bool preserveWarm) {
    if (!sp) return;
    if (preserveWarm && sp->player && !sp->parts.empty()) {
        WarmExt w;
        w.model = sp->parts[0]->model;
        w.savedAt = std::chrono::steady_clock::now();
        w.parts.reserve(sp->parts.size());
        for (const auto& pp : sp->parts) {
            hs::Hang::WarmState ws;
            if (pp && pp->hangOk) pp->hang.saveWarmState(ws);
            w.parts.push_back(std::move(ws));
        }
        if (safePoint && sp->shellAct) w.shellAct = std::move(sp->shellAct);
        WarmCache()[sp->actorID] = std::move(w);
    }
    for (auto& pp : sp->parts) {
        Part& s = *pp;
        SetCulled(s, true);
        if (s.mvKey) { hsp::render::RemoveHairMesh(s.mvKey); s.mvKey = 0; }
        const int was = s.slot;
        ReleaseSlot(s);
        s.wantNow = false;
        s.readyToShow = false;
        spdlog::info("hair length: '{}' ({:08X}): detached ({}), slot {} released{}", s.name, s.actorID, why, was,
                     safePoint ? "" : "; taken out of the scene at the next safe point");
    }
    sp->moreDone = true;

    if (safePoint) {
        sp->shellAct.reset();
        for (auto& pp : sp->parts) FinishDetach(*pp);
        return;
    }
    Deferred().push_back(std::move(sp));
    if (g_taskQueued.exchange(true)) return;
    if (auto* tasks = SKSE::GetTaskInterface()) tasks->AddTask([] { FlushDeferred(); });
    else g_taskQueued = false;
}

void ClearWarmCache() {
    WarmCache().clear();
}

void SetSafePoint(bool safe) { g_safePoint = safe; }

void FlushDeferred() {
    g_taskQueued = false;
    auto& d = Deferred();
    for (auto& s : d)
        if (s)
            for (auto& pp : s->parts) FinishDetach(*pp);
    d.clear();
}

static float PartLengthNow(const Part& s) {
    return (s.hangOk && s.wantNow && !s.dead && s.slot >= 0) ? s.hang.lengthNow() : 0.0f;
}

std::uint32_t ParentCuts(const Set& s, std::uint32_t strands, std::vector<std::uint8_t>& out) {
    out.assign(strands, 255);
    std::uint32_t n = 0;
    for (const auto& pp : s.parts) {
        if (!pp || !pp->hangOk || (pp->culled && !pp->tempCulled)) continue;
        const std::uint32_t K = pp->hang.strands();
        for (std::uint32_t k = 0; k < K; ++k) {
            if (!pp->hang.ribbonDrawn(k)) continue;
            const std::int32_t par = pp->hang.parentOf(k), cut = pp->hang.startOf(k);
            if (par < 0 || cut < 0 || std::uint32_t(par) >= strands) continue;
            n += out[par] == 255;
            out[par] = std::uint8_t(std::min<std::int32_t>(out[par], std::min<std::int32_t>(cut, 254)));
        }

        for (std::uint32_t ms = 0; ms < strands; ++ms) {
            const std::int32_t cut = pp->hang.coverCutOf(ms);
            if (cut < 0) continue;
            n += out[ms] == 255;
            out[ms] = std::uint8_t(std::min<std::int32_t>(out[ms], std::min<std::int32_t>(cut, 254)));
        }
    }
    return n;
}

void ReportParts(const Set& g, std::vector<hsp::report::Shape>& out) {
    for (const auto& pp : g.parts) {
        if (!pp) continue;
        const Part& s = *pp;
        if (!s.shape || !s.headBone || !s.skinBone || s.slot < 0 || s.dead) continue;
        const std::uint32_t K = s.hangOk ? s.hang.strands() : s.strands, Q = s.hangOk ? s.hang.points() : s.points;
        const std::size_t nv = std::size_t(K) * Q * 2;
        if (!K || !Q || nv > s.verts) continue;
        hsp::report::Shape r;
        r.name = s.shape->name.c_str() ? s.shape->name.c_str() : "";
        r.kind = hsp::report::kRibbon;
        r.part = s.part;
        r.units = K;
        r.points = Q;
        r.visible = (s.wantNow && !s.culled && !s.shape->GetAppCulled()) ? 1u : 0u;
        r.source = hsp::report::kSourceDynamic;
        const hs::M34 m = ToM34(s.skinBone->world * s.skinToBone);
        r.world.resize(nv * 3);
        {
            auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if (!dyn.dynamicData || dyn.dataSize < nv * 16u) continue;
            const float* fp = static_cast<const float*>(dyn.dynamicData);
            for (std::size_t v = 0; v < nv; ++v) {
                const hs::V3 w = m.point({fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]});
                r.world[v * 3] = w.x; r.world[v * 3 + 1] = w.y; r.world[v * 3 + 2] = w.z;
            }
        }
        r.unit.resize(K);
        if (s.hangOk) {
            for (std::uint32_t k = 0; k < K; ++k) {
                r.unit[k].parent = s.hang.parentOf(k);
                r.unit[k].start = s.hang.startOf(k);
                if (s.hang.ribbonDrawn(k)) r.unit[k].flags |= hsp::report::kUnitRibbonDrawn;
            }
        }
        out.push_back(std::move(r));
    }
}

void Tails(const Set& s, std::uint32_t strands, std::vector<hs::layers::Tail>& out) {
    out.assign(strands, {});
    for (const auto& pp : s.parts) {
        if (!pp || !pp->jobWant || !pp->hangOk || !pp->anyShown) continue;
        const std::uint32_t K = pp->hang.strands(), Q = pp->hang.points();
        if (Q < 2 || std::size_t(K) * Q * 8 > pp->out.size()) continue;
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::int32_t par = pp->hang.parentOf(k), at = pp->hang.startOf(k);
            if (par < 0 || at < 0 || at > 126 || std::uint32_t(par) >= strands || !pp->hang.ribbonDrawn(k)) continue;
            out[par] = {pp->out.data() + std::size_t(k) * Q * 8, Q, std::uint8_t(at), pp->hang.ribbonContact(k)};
        }
    }
}

float LengthNow(const Set& g) {
    float l = 0.0f;
    for (const auto& pp : g.parts) l = std::max(l, PartLengthNow(*pp));
    return l;
}

void ResetSim(Set& g) {
    if (g.drape) g.drape->reset();
    for (auto& pp : g.parts) {
        pp->resultReady = false;
        if (pp->hangOk) pp->hang.reset();
    }
}

static bool PartShown(const Part& s) { return s.hangOk && !s.dead && s.slot >= 0 && s.wantNow && !s.culled; }

std::uint32_t TipCount(const Set& g) {
    std::uint32_t n = 0;
    for (const auto& pp : g.parts)
        if (pp && PartShown(*pp)) n += pp->hang.strands();
    return n;
}

bool TipOf(const Set& g, std::uint32_t pick, hs::V3& tip, hs::V3& above) {
    for (const auto& pp : g.parts) {
        if (!pp || !PartShown(*pp)) continue;
        const std::uint32_t K = pp->hang.strands(), Q = pp->hang.points();
        if (pick >= K) { pick -= K; continue; }
        if (!pp->shape || !pp->skinBone || pp->shape->GetAppCulled() ||
            pp->shape->GetFlags().any(RE::NiAVObject::Flag::kHidden) || !pp->hang.ribbonDrawn(pick)) return false;
        {
            auto& dyn = pp->shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            std::size_t end, prior;
            if (!hs::readDripTip(dyn.dynamicData, dyn.dataSize, pick, Q, false, tip, above, end, prior)) return false;
        }
        const auto m = ToM34(pp->skinBone->world * pp->skinToBone);
        tip = m.point(tip);
        above = m.point(above);
        return hs::finite(tip) && hs::finite(above);
    }
    return false;
}

bool Bounds(const Set& g, hs::V3& lo, hs::V3& hi) {
    bool any = false;
    for (const auto& pp : g.parts) {
        const Part& s = *pp;
        hs::V3 a, b;
        if (!s.hangOk || s.culled || !s.hang.bounds(a, b)) continue;
        if (!any) { lo = a; hi = b; any = true; continue; }
        lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
        hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
    }
    return any;
}

static bool PartMaintain(Part& s, RE::Actor* actor, const hs::StrandSim& sim, const hs::HangParams& p) {
    const auto& c = Cfg();
    ++s.tick;
    ++s.frames;
    s.params = p;
    const bool hardOk = c.enabled && actor && s.hangOk && !s.dead && s.slot >= 0 && PartAlive(s);
    s.raceMenu = false;
    if (hardOk && s.player) {
        auto* ui = RE::UI::GetSingleton();
        s.raceMenu = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    }
    bool hiddenNow = false;
    if (hardOk && s.player && !s.raceMenu)
        if (auto* pc = RE::PlayerCamera::GetSingleton(); pc && pc->IsInFirstPerson()) hiddenNow = true;

    (void)sim;
    if (hardOk && !hiddenNow && hsp::helmet::HairShapeHidden(s.layer0.get(), s.player && s.parent.get() == s.layer0Parent.get())) hiddenNow = true;
    bool want = false;
    if (!hardOk) {
        want = false;
        s.hideFrames = 0;
        s.tempCulled = false;
    } else if (hiddenNow) {
        SetCulled(s, true);
        s.tempCulled = true;
        if (s.hideFrames < 255) ++s.hideFrames;
        want = s.wantPrev && s.hideFrames < 10;
    } else {
        want = true;
        s.hideFrames = 0;
        if (s.tempCulled) {
            s.tempCulled = false;
            if (s.readyToShow && s.anyShown) SetCulled(s, false);
        }
    }

    if (want && !s.wantPrev) s.hang.reset();
    s.wantPrev = want;
    s.wantNow = want;
    if (!want) {
        SetCulled(s, true);
        s.jobWant = false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (c.logEverySeconds > 0 && now - s.logAt > std::chrono::seconds(c.logEverySeconds)) {
        if (s.logAt.time_since_epoch().count() != 0 && s.frames) {
            const double r = std::max<std::uint32_t>(s.runs, 1), f = std::max<std::uint32_t>(s.frames, 1);
            const auto& wb = s.shape->worldBound;
            const auto& hp = s.headBone->world.translate;
            spdlog::info("'{}': hair length {:.2f} (slider {:.2f}): shown {:.0f}% of {} frames; {} chains ({} asleep), {} of {} ribbons drawn; "
                         "worker {:.3f} ms/step (chains {:.3f}, texture coordinates {:.3f} ({} builds), ribbons {:.3f}) over {} steps; main "
                         "thread {:.3f} ms/frame (copy + uploads); uploaded {:.0f} KB/frame ({} whole-buffer uploads); largest collider push "
                         "{:.2f} units, non-finite {}; world bound centre ({:.1f}, {:.1f}, {:.1f}) radius {:.1f}, head at ({:.1f}, {:.1f}, {:.1f}); "
                         "body shell {} (in the last step: id {}, {} lookups, {:.0f} ns each, deepest point {:.2f} units inside, {:.0f}% eased "
                         "in), {} gear boxes; longest drawn segment {:.2f}x its rest length ({:.1f} units), longest chain segment {:.2f}x, "
                         "hard limit shortened {} drawn and {} chain segments, speed limit of a change started {} times",
                         s.name, s.hang.lengthNow(), p.length, 100.0 * s.shownFrames / f, s.frames, s.st.chains, s.st.asleep, s.st.shown,
                         s.st.ribbons, (s.msStep + s.msUv + s.msWrite) / r, s.msStep / r, s.msUv / r, s.uvBuilds, s.msWrite / r, s.runs,
                         s.msMain / f, s.upKB / f, s.fullUploads, s.maxPush, s.st.nonFinite, wb.center.x, wb.center.y, wb.center.z, wb.radius,
                         hp.x, hp.y, hp.z, s.group->shellAct ? hsp::shell::StateName(*s.group->shellAct) : "off", s.st.shellId, s.st.shellLookups, s.st.shellNs,
                         s.st.shellDeep, s.st.shellEase * 100.0f, s.jobPose.gearCount, s.segMax, s.segLong, s.chainSegMax, s.segCut,
                         s.chainCut, s.st.easeStarts >= s.easeSeen ? s.st.easeStarts - s.easeSeen : s.st.easeStarts);
            if (s.partnerPush > 0.0f)
                spdlog::info("'{}': hair length: peak push from nearby hair {:.3f} units", s.name, s.partnerPush);

            if (sim.hasHelmetShell())
                spdlog::info("'{}': hair length under headgear: {} of {} drawn ribbons start under the helmet shell, the shell holds {} drawn "
                             "points; extension ribbon points inside the headgear shell: {} (at most {} in one frame since the last line)",
                             s.name, s.st.helmUnder, s.st.shown, s.st.helmHeld, s.st.helmThrough, s.helmThroughMax);

            if (s.st.capeTris)
                spdlog::info("'{}': cape of Dynamic Cloaks: {} triangles in the body shell's table, hair points behind it: {} chain nodes "
                             "(deepest {:.2f} units), the rise limit holds {} grid points back, largest push {:.2f} units; {}",
                             s.name, s.st.capeTris, s.st.capeBehind, s.st.capeDeep, s.st.capeHeld, s.maxPush, hsp::cape::Line(s.group->cape));
        }
        s.logAt = now;
        s.msStep = s.msUv = s.msWrite = s.msMain = s.upKB = 0;
        s.runs = s.presents = s.frames = s.shownFrames = s.fullUploads = s.uvBuilds = 0;
        s.maxPush = 0.0f;
        s.partnerPush = 0.0f;
        s.helmThroughMax = 0;
        s.segMax = s.segLong = s.chainSegMax = 0.0f;
        s.segCut = s.chainCut = 0;
        s.easeSeen = s.st.easeStarts;
    }
    return want;
}

bool Maintain(Set& g, RE::Actor* actor, const hs::StrandSim& sim, const hs::HangParams& p) {
    ++g.tick;
    ++g.frames;
    PurgeWarmCache();
    bool want = false;
    for (auto& pp : g.parts) want = PartMaintain(*pp, actor, sim, p) || want;

    const auto& c = Cfg();
    const auto now = std::chrono::steady_clock::now();
    if (c.logEverySeconds > 0 && now - g.logAt > std::chrono::seconds(c.logEverySeconds)) {
        if (g.logAt.time_since_epoch().count() != 0 && g.parts.size() > 1) {
            std::uint32_t shown = 0, ribbons = 0, chains = 0;
            for (const auto& pp : g.parts) { shown += pp->st.shown; ribbons += pp->st.ribbons; chains += pp->st.chains; }
            spdlog::info("'{}': hair length, {} of {} parts together: {} of {} ribbons drawn ({} strands of the hair can carry one), {} chains; "
                         "worker {:.3f} ms/step over {} steps; main thread {:.3f} ms/frame over {} frames",
                         g.name, g.parts.size(), g.useParts, shown, ribbons, g.parts[0]->st.candidates, chains,
                         g.msWorker / std::max<std::uint32_t>(g.runs, 1), g.runs, g.msMain / std::max<std::uint32_t>(g.frames, 1), g.frames);
        }
        g.logAt = now;
        g.msWorker = g.msMain = 0;
        g.runs = g.frames = 0;
    }
    return want;
}

bool MaintainShell(Set& g, RE::Actor* actor, bool safe) {
    const auto& c = Cfg();
    bool usable = false, shown = false;
    for (const auto& pp : g.parts) {
        usable = usable || (pp->hangOk && !pp->dead && pp->slot >= 0);
        shown = shown || pp->wantNow;
    }
    const bool on = c.enabled && c.collisionsOn && (g.player || c.npcCollisions) && c.bodyShell && actor && usable;
    return hsp::shell::Maintain(g.shellAct, actor, on, safe, shown, g.name);
}

static void PartPrepare(Part& s, D3D d3d) {
    {
        if (s.shellOld && s.hang.shellInUse() != s.shellOld.get()) s.shellOld.reset();
        std::shared_ptr<const hs::TorsoShell> cur;
        if (s.group->shellAct) cur = hsp::shell::Current(*s.group->shellAct);
        if (cur != s.shellUse) {
            if (s.shellUse && s.hang.shellInUse() == s.shellUse.get()) s.shellOld = std::move(s.shellUse);
            s.shellUse = std::move(cur);
        }
    }
    s.jobWant = s.wantNow && s.headBone && s.skinBone && s.hangOk && s.slot >= 0 && !s.dead;
    if (!s.jobWant) return;
    const auto& c = Cfg();
    hs::HangPose ps;
    ps.head = ToM34(s.headBone->world);
    if (s.spine) {
        ps.torso = ToM34(s.spine->world);
        ps.hasTorso = true;
    }
    ps.shapeBone = ToM34(s.skinBone->world * s.skinToBone);
    if (auto* cam = RE::Main::WorldRootCamera()) {
        ps.cam = {cam->world.translate.x, cam->world.translate.y, cam->world.translate.z};
        const float d = cam->world.translate.GetDistance(s.headBone->world.translate);
        ps.cameraDist = (std::isfinite(d) && !s.raceMenu) ? d : 0.0f;
        if (c.faceCamera > 0.0f || c.minPixelWidth > 0.0f) {
            float f = hsp::render::RenderFocalPx();
            if (!(f > 0.0f)) {
                const float top = cam->GetRuntimeData2().viewFrustum.fTop;
                f = (top > 0.05f && top < 5.0f) ? 540.0f / top : 1048.0f;
            }
            ps.view = true;
            ps.focalPx = f;
            ps.faceCamera = c.faceCamera;
            ps.minPixelWidth = c.minPixelWidth;
        }
    }
    ps.widthScale = 1.0f;

    if (s.group->shellAct) {
        std::uint32_t boxes = 0;
        const bool bones = hsp::shell::FillPose(*s.group->shellAct, ps.shellBones, s.jobGear, boxes, ps.sleeves, ps.shoulders);
        if (boxes) {
            ps.gear = s.jobGear;
            ps.gearCount = boxes;
        }
        if (bones && s.shellUse) ps.shell = s.shellUse.get();
    }
    s.jobPose = ps;
    s.jobParams = s.params;
    s.jobUv = s.buf && s.buf->target;
    s.tanOn = d3d != D3D::kNone && c.liveTangents && s.tanReady && s.buf && s.buf->target && s.buf->nbtOk;
}

const hs::HangPose* TiePose(const Set& g) {
    for (const auto& part : g.parts) {
        if (part->jobWant && part->jobParams.shell && part->jobPose.shell &&
            part->jobPose.shell == part->shellUse.get()) return &part->jobPose;
    }
    return nullptr;
}

void Prepare(Set& g, D3D d3d) {
    for (auto& pp : g.parts) PartPrepare(*pp, d3d);

    const auto& c = Cfg();
    const Part* first = nullptr;
    for (const auto& pp : g.parts)
        if (pp->jobWant && pp->jobPose.shell) {
            first = pp.get();
            break;
        }
    if (!first || !c.capeCollision) {
        hsp::cape::None(g.cape);
        return;
    }
    hs::V3 lo, hi;
    const bool box = Bounds(g, lo, hi);
    const hs::V3 low{0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), lo.z};

    const hs::TorsoShell::Overlay* ov = hsp::cape::Build(g.cape, g.actorID, *first->jobPose.shell, first->jobPose.shellBones,
                                                         box ? &low : nullptr, c.async ? 2.0f : 1.0f);
    if (!ov) return;
    for (auto& pp : g.parts)
        if (pp->jobWant && pp->jobPose.shell == first->jobPose.shell) pp->jobPose.cape = ov;
}

static void PartRun(Part& s, const hs::StrandSim& sim, const std::vector<hs::M34>& mats, float dt, const hs::Params& p, const hs::FrameInput& in,
                    hs::split::SplitHair* split, std::size_t part) {
    if (!s.jobWant || !s.hangOk) return;
    if (dt == 0.0f && !s.ran) return;
    const auto t0 = std::chrono::steady_clock::now();
    s.wetSeen = hs::wet::LookWet(in.wetness, in.grease);
    if (split) split->stepAdded(part, s.hang, sim, mats, dt, p, s.jobParams, in, s.jobPose);
    else s.hang.step(sim, mats, dt, p, s.jobParams, in, s.jobPose);
    if (dt > 0.0f && sim.stepPlan().mode != hs::StepPlan::kNone) s.ran = true;
    const auto t1 = std::chrono::steady_clock::now();
    if (s.jobUv && s.buf) {
        const std::uint32_t ver = s.hang.uvVersion();
        if (!s.uvHave || ver != s.uvSeen) {
            if (WriteUV(s)) {
                s.uvSeen = ver;
                s.uvHave = true;
                s.uvFresh = true;
                ++s.uvBuilds;
            }
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    hs::layers::ShapeOut so;
    so.dyn4 = s.out.data();
    if (s.tanOn && s.buf) {
        so.tanRest = &s.tanRest;
        so.tan = hs::TangentOut{s.buf->data.data() + s.buf->nbtOff, s.buf->stride, s.dirty.data()};
        so.tan.ownSide = hsp::render::OwnSideNormals(Cfg().shadingNormals);
    }
    const hs::RibbonHand* hand = split ? split->hand(part) : nullptr;
    s.hang.write(s.jobPose, so, hand);
    if (hand) split->written(part, s.hang, s.jobPose, so);
    const auto t3 = std::chrono::steady_clock::now();
    s.anyShown = s.hang.anythingShown();
    s.st = s.hang.stats();
    s.maxPush = std::max(s.maxPush, s.st.maxPush);
    s.partnerPush = std::max(s.partnerPush, s.st.partnerPush);
    s.helmThroughMax = std::max(s.helmThroughMax, s.st.helmThrough);
    s.segMax = std::max(s.segMax, s.st.segMax);
    s.segLong = std::max(s.segLong, s.st.segLong);
    s.chainSegMax = std::max(s.chainSegMax, s.st.chainSegMax);
    s.segCut += s.st.segCut;
    s.chainCut += s.st.chainCut;
    s.msStep += std::chrono::duration<double, std::milli>(t1 - t0).count();
    s.msUv += std::chrono::duration<double, std::milli>(t2 - t1).count();
    s.msWrite += std::chrono::duration<double, std::milli>(t3 - t2).count();
    ++s.runs;
    s.resultReady = true;
}

void Run(Set& g, const hs::StrandSim& sim, const std::vector<hs::M34>& mats, float dt, const hs::Params& p, const hs::FrameInput& in,
         hs::split::SplitHair* split) {
    const auto t0 = std::chrono::steady_clock::now();
    hsp::cape::Finish(g.cape);
    bool any = false;
    for (std::size_t k = 0; k < g.parts.size(); ++k) {
        Part& s = *g.parts[k];
        any = any || (s.jobWant && s.hangOk);
        PartRun(s, sim, mats, dt, p, in, split, k);
    }
    if (g.drape) {
        if (!any || !sim.keptFollow() || sim.helmetActive()) g.drape->reset();
        else {
            g.drape->begin();
            float length = 0.0f;
            for (const auto& part : g.parts) {
                if (!part->jobWant || !part->hangOk) continue;
                const size_t k = part->hang.strands(), q = part->hang.points();
                if (!k || !q || k*q*8 > part->out.size()) continue;
                const hs::HangPose dp = part->hang.drawnPose(part->jobPose);
                g.drape->collect(dp.head, dp.shapeBone, part->out.data(), k, q);
                length = std::max(length, part->hang.lengthNow());
            }
            g.drape->solve(dt, length);
        }
    }
    if (!any) return;
    g.msWorker += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g.runs;
}

static void PartPresent(Part& s, D3D d3d, const hs::V3* centre = nullptr, hs::V3* move = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    ++s.serial;
    MirrorLook(s);
    if (s.slot >= 0 && !s.dead && d3d != D3D::kNone && !s.bufTried && s.serial >= s.bufNext) SetupBuffer(s, d3d);
    if (s.tanWriting && !Cfg().liveTangents) StopTangents(s, "off in the settings");

    if (s.uvFresh) {
        s.uvFresh = false;
        s.fullPending = true;
    }
    bool wentUp = false;
    if (s.fullPending && s.buf && UploadAll(s, d3d)) {
        s.fullPending = false;
        wentUp = true;
        if (s.uvHave && !s.uvUp) {
            s.uvUp = true;
            s.showAt = s.serial + (d3d == D3D::kQueue ? kShowAfter : 0u);
        }
    }
    if (s.resultReady) {
        s.resultReady = false;
        bool show = false;
        if (s.wantNow && s.jobWant && s.shape) {
            if (s.anyShown && s.skinBoneIdx == s.headIdx && s.skinBone && s.spine &&
                s.out.size() >= std::size_t(s.hang.vertexCount()) * 4) {
                s.hang.followTorso(s.jobPose, ToM34(s.skinBone->world * s.skinToBone), ToM34(s.spine->world), s.out.data(), centre, move);
            }
            {
                auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
                RE::BSSpinLockGuard guard(dyn.lock);
                const Set& g = *s.group;
                if (dyn.dynamicData && dyn.dataSize >= s.verts * 16u && s.out.size() == std::size_t(s.verts) * 4 && g.paced) {
                    s.track.take(s.out, g.poseTime, g.cut || !s.readyToShow, true);
                    s.track.place(static_cast<float*>(dyn.dynamicData), g.poseWant, std::size_t(s.points) * 2, g.paceParallel);
                } else if (dyn.dynamicData && dyn.dataSize >= s.verts * 16u && s.out.size() >= std::size_t(s.verts) * 4) {
                    s.track.clear();
                    std::memcpy(dyn.dynamicData, s.out.data(), std::size_t(s.verts) * 16);
                }
            }
            if (s.tanOn) {
                s.tanWriting = true;
                if (!wentUp) {
                    if (d3d == D3D::kNow) UploadDirty(s);
                    else if (d3d == D3D::kQueue) {
                        static std::vector<std::uint8_t> now;
                        hs::takeDirty(s.dirty, s.turn++, 3, now);
                        QueueDirty(s, now.data(), std::uint32_t(now.size()), s.points * 2);
                    }
                }
            }
            show = s.uvUp && s.serial >= s.showAt && s.anyShown;
        }
        s.readyToShow = show;
        ++s.presents;
    } else if (!s.wantNow || !s.jobWant || !s.shape) {
        s.readyToShow = false;
    }
    s.msMain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Pace(Set& g, bool paced, double time, double want, bool cut, bool parallel) {
    g.paced = paced;
    g.poseTime = time;
    g.poseWant = want;
    g.cut = cut;
    g.paceParallel = parallel;
}

void Place(Set& g, double want) {
    if (!g.paced) return;
    for (auto& pp : g.parts) {
        if (!pp || !pp->shape || pp->culled || pp->dead || pp->slot < 0 || pp->track.now.size() != std::size_t(pp->verts) * 4) continue;
        auto& dyn = pp->shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= pp->verts * 16u)
            pp->track.place(static_cast<float*>(dyn.dynamicData), want, std::size_t(pp->points) * 2, g.paceParallel);
    }
}

void Present(Set& g, D3D d3d, hs::split::SplitHair* split) {
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t k = 0; k < g.parts.size(); ++k)
        PartPresent(*g.parts[k], d3d, split ? split->centreOf(k) : nullptr, split ? split->moveOf(k) : nullptr);
    bool allReady = true;
    if (g.useParts > 1) {
        if (g.parts.size() < g.useParts) {
            allReady = false;
        } else {
            for (const auto& pp : g.parts) {
                if (!pp || pp->dead || pp->slot < 0 || !pp->wantNow) continue;
                if (!pp->readyToShow) { allReady = false; break; }
            }
        }
    }
    for (auto& pp : g.parts) {
        if (!pp) continue;
        const bool show = allReady && pp->readyToShow && pp->wantNow && !pp->tempCulled && !pp->dead && pp->slot >= 0;
        SetCulled(*pp, !show);
        if (pp->presents) pp->shownFrames += show ? 1u : 0u;
    }
    g.msMain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void UpdateGpu(Set& g, bool enabled, gpu::Style style, const hs::StrandSim* parent) {
    const float loose = style.flyaway;
    for (auto& pp : g.parts) {
        Part& s = *pp;
        if (!enabled || s.culled || s.dead || s.slot < 0 || !s.shape || !s.skinBone ||
            !s.uvHave || !s.uvUp || !s.buf || !s.buf->target || s.shape->GetAppCulled()) {
            s.gpuHandle.Clear();
            continue;
        }
        const auto& b = *s.buf;
        if (b.stride != 28 || b.uvOff != 0 || !b.nbtOk || b.nbtOff != 4 || !b.colOk || b.colOff != 12 ||
            b.count != s.verts || std::size_t(s.strands) * s.points * 2 != s.verts ||
            b.data.size() < std::size_t(s.verts) * b.stride) {
            s.gpuHandle.Clear();
            continue;
        }
        if (s.gpuBones.empty()) {
            s.gpuBones.push_back(s.skinBone);
            s.gpuBind.push_back(s.skinToBone);
        }
        style.page = bool(s.page);
        const bool hanging = s.hangOk && !s.fine && !style.page && !style.helmet;
        style.flyaway = hanging ? loose * s.hang.flyawayScale() : loose;
        style.lengthWaves = hanging ? s.hang.waveScale() : 1.f;
        gpu::Update(s.gpuHandle, {s.shape.get(), s.actorID, s.strands, s.points, 0, s.gpuBones, s.gpuBind,
            {}, b.data, {}, true, s.gpuDirty || !s.gpuHandle.ref, parent, s.uvSeen, s.hangOk ? &s.hang : nullptr}, style);
        s.gpuDirty = false;
    }
}

SetPtr TryAttachFine(AttachIn in, std::string& why, bool* final) {
    in.fine = true;
    in.parts = 1;
    SetPtr g(new Set());
    g->name = in.name;
    g->actorID = in.actor ? in.actor->GetFormID() : 0;
    g->player = in.player;
    auto p = AttachPart(*g, in, 0, why, final);
    if (!p) return nullptr;
    p->group = g.get();
    g->parts.push_back(std::move(p));
    return g;
}

static bool FineHidden(const Part& s, RE::Actor* actor) {
    if (!actor || !PartAlive(s) || s.dead || s.slot < 0 || !Cfg().enabled || !Cfg().liveTangents || s.layer0->GetAppCulled()) return true;
    if (s.player)
        if (auto* pc = RE::PlayerCamera::GetSingleton(); pc && pc->IsInFirstPerson()) {
            auto* ui = RE::UI::GetSingleton();
            if (!(ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME))) return true;
        }
    return hsp::helmet::HairShapeHidden(s.layer0.get(), s.player && s.parent.get() == s.layer0Parent.get());
}

bool MaintainFine(Set& g, RE::Actor* actor) {
    if (g.parts.empty() || !PartAlive(*g.parts[0])) return false;
    Part& s = *g.parts[0];
    const bool hide = FineHidden(s, actor);
    if (!s.culled && hide) SetCulled(s, true);
    else if (s.culled && !hide && s.ribs.shown()) SetCulled(s, false);
    return true;
}

bool FineSame(const Set& g, const float* dyn, const float* held, std::uint32_t points) {
    if (g.parts.empty()) return true;
    const auto& r = g.parts[0]->ribs;
    for (std::uint32_t k = 0; k < r.ribbons(); k += 4)
        if (r.drawn(k)) {
            const std::size_t v = ((std::size_t(r.strandOf(k)) + 1) * points - 1) * 8;
            if (std::memcmp(dyn + v, held + v, 32) != 0) return false;
        }
    return true;
}

std::uint32_t FineShown(const Set& g) { return g.parts.empty() || g.parts[0]->culled ? 0u : g.parts[0]->ribs.shown(); }

void PresentFine(Set& g, RE::Actor* actor, const FineFrame& f, D3D d3d) {
    if (g.parts.empty() || !g.parts[0]->fine) return;
    Part& s = *g.parts[0];
    const auto t0 = std::chrono::steady_clock::now();
    ++s.serial;
    ++s.frames;
    auto giveBack = [&](std::int32_t strand) {
        if (strand < 0 || !f.was || !f.copy || !f.sim || std::uint32_t(strand) >= f.sim->layout().strands) return;
        const std::size_t n = std::size_t(f.sim->layout().points) * 8;
        std::memcpy(f.was + std::size_t(strand) * n, f.copy + std::size_t(strand) * n, n * 4);
    };
    auto off = [&] {
        SetCulled(s, true);
        s.ribs.reset();
        s.track.clear();
        for (const std::int32_t id : s.fineId) giveBack(id);
        s.fineId.clear();
    };
    s.wetSeen = f.wet;
    if (!f.sim || !f.dyn || !f.tan || !f.tan->bytes || !f.uv || !f.mats || FineHidden(s, actor)) return off();
    MirrorLook(s);
    if (d3d != D3D::kNone && !s.bufTried && s.serial >= s.bufNext) SetupBuffer(s, d3d);
    if (!s.buf || !s.buf->nbtOk || s.buf->data.size() < std::size_t(s.verts) * s.buf->stride || d3d == D3D::kNone) return off();
    hs::FineIn in;
    in.strands = f.sim->layout().strands;
    in.points = f.sim->layout().points;
    in.dyn = f.dyn;
    in.bytes = f.tan->bytes;
    in.stride = f.tan->stride;
    in.uv = f.uv;
    in.col = f.col;
    in.skin = &f.sim->pointSkin();
    in.from = &f.sim->fineFrom();
    in.reversed = &f.sim->reversedStrands();
    in.split = f.split;
    in.centre = f.centre;
    in.mats = f.mats;
    in.bone = ToM34(s.skinBone->world * s.skinToBone);
    in.dt = f.dt;
    in.parallel = f.parallel;
    in.on = f.on;

    auto& b = *s.buf;
    auto& dirty = s.ribs.dirty();
    static std::vector<std::uint8_t> now;
    now.assign(s.strands, 0);
    const std::uint32_t per = s.points * 2;
    const auto& nbt = s.ribs.tangents();
    const auto& uv = s.ribs.uv();
    const auto& col = s.ribs.colours();
    ++s.turn;
    auto each = [&](std::uint32_t k) {
        s.ribs.collapse(k, f.dyn);
        if (f.copy) s.ribs.collapse(k, f.copy);
        if (!dirty[k] || (dirty[k] < 2 && !hs::FineRibbons::bytesNow(k, s.turn, 3))) return;
        for (std::size_t v = std::size_t(k) * per, e = v + per; v < e; ++v) {
            std::uint8_t* p = &b.data[v * b.stride];
            std::memcpy(p + b.nbtOff, &nbt[v * 8], 8);
            if (dirty[k] >= 2) {
                const std::uint16_t h[2] = {FloatToHalf(uv[v * 2]), FloatToHalf(uv[v * 2 + 1])};
                std::memcpy(p + b.uvOff, h, 4);
                if (b.colOk) std::memcpy(p + b.colOff, &col[v], 4);
            }
        }
        dirty[k] = 0;
        now[k] = 1;
    };
    in.each = [](void* u, std::uint32_t k) { (*static_cast<decltype(each)*>(u))(k); };
    in.user = &each;
    in.turn = s.turn;
    in.turns = 3;
    {
        auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        const auto& out = s.ribs.verts();
        if (!dyn.dynamicData || dyn.dataSize < s.verts * 16u || out.size() < std::size_t(s.verts) * 4) return off();
        s.ribs.update(in, f.most);
        if (g.paced && out.size() == std::size_t(s.verts) * 4) {
            static std::vector<float> copy;
            copy.assign(out.begin(), out.end());
            const bool sameTime = std::fabs(g.poseTime - s.track.tNow) < 1e-6;
            s.track.take(copy, g.poseTime, g.cut, true);
            if (!sameTime) s.fineIdWas = s.fineId;
            s.fineId.resize(s.strands, -1);
            for (std::uint32_t k = 0; k < s.strands; ++k) {
                const std::int32_t id = s.ribs.strandOf(k);
                if (id != s.fineId[k]) giveBack(s.fineId[k]);
                s.fineId[k] = id;
            }
            s.ribs.settle(s.track.now, s.track.was, s.fineId, s.fineIdWas);
            if (s.ribs.used()) s.track.place(static_cast<float*>(dyn.dynamicData), g.poseWant, std::size_t(s.points) * 2, g.paceParallel);
        } else {
            s.track.clear();
            if (s.ribs.used()) std::memcpy(dyn.dynamicData, out.data(), std::size_t(s.verts) * 16);
        }
    }
    if (!s.ribs.used()) { SetCulled(s, true); return; }
    if (d3d == D3D::kQueue) QueueDirty(s, now.data(), s.strands, per);
    else UploadNow(s, now);
    if (!s.uvUp) s.uvUp = true;
    s.uvHave = true;
    s.uvSeen = s.ribs.version();
    SetCulled(s, s.ribs.shown() == 0);
    s.msMain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto t1 = std::chrono::steady_clock::now();
    if (Cfg().logEverySeconds > 0 && t1 - s.logAt > std::chrono::seconds(Cfg().logEverySeconds)) {
        if (s.logAt.time_since_epoch().count() != 0)
            spdlog::info("'{}': {} of {} ribbons drawn, {:.3f} ms/frame, uploaded {:.0f} KB/frame", s.name, s.ribs.shown(), s.strands,
                         s.msMain / std::max<std::uint32_t>(s.frames, 1), s.upKB / std::max<std::uint32_t>(s.frames, 1));
        s.logAt = t1;
        s.msMain = s.upKB = 0;
        s.frames = 0;
    }
}

std::uint32_t Serial(const Set& g) { return g.serial; }
bool Settled(const Set& g) { return g.moreDone; }
std::vector<hs::Hang*> Hangs(Set& g) {
    std::vector<hs::Hang*> out;
    for (auto& pp : g.parts) out.push_back(&pp->hang);
    return out;
}
bool AddedShown(const Set& g, std::size_t part) { return part < g.parts.size() && PartShown(*g.parts[part]); }
hs::M34 AddedBone(const Set& g, std::size_t part) {
    if (part >= g.parts.size() || !g.parts[part]->skinBone) return hs::M34{};
    return ToM34(g.parts[part]->skinBone->world * g.parts[part]->skinToBone);
}
hs::split::SplitHair::Look2 AddedLook(const Set& g, std::size_t part) {
    if (part >= g.parts.size() || !g.parts[part]->uvHave) return {};
    return {&g.parts[part]->uvF, nullptr, &g.parts[part]->ribCol};
}
void FineWhole(const Set& g, std::vector<std::uint8_t>& whole) {
    if (g.parts.empty() || g.parts[0]->page) return;
    const auto& r = g.parts[0]->ribs;
    for (std::uint32_t k = 0; k < r.ribbons(); ++k)
        if (const std::int32_t s = r.strandOf(k); s >= 0 && std::size_t(s) < whole.size()) whole[std::size_t(s)] = 1;
    for (const std::uint32_t s : r.asks())
        if (s < whole.size()) whole[s] = 1;
}

SetPtr TryAttachStrips(AttachIn in, std::string& why, bool* final) {
    in.fine = true;
    in.parts = 1;
    SetPtr g(new Set());
    g->name = in.name;
    g->actorID = in.actor ? in.actor->GetFormID() : 0;
    g->player = in.player;
    return AddStrips(*g, std::move(in), why, final) ? std::move(g) : nullptr;
}
bool AddStrips(Set& g, AttachIn in, std::string& why, bool* final) {
    in.fine = true;
    in.parts = 1;
    if (!in.page) { why = "no page"; return false; }
    auto p = AttachPart(g, in, std::uint32_t(g.parts.size()), why, final);
    if (!p) return false;
    p->group = &g;
    g.parts.push_back(std::move(p));
    return true;
}
std::vector<std::shared_ptr<hs::split::Page>> Pages(const Set& g) {
    std::vector<std::shared_ptr<hs::split::Page>> out;
    for (auto& pp : g.parts) out.push_back(pp->page);
    return out;
}
hs::M34 StripBone(const Set& g) { return AddedBone(g, 0); }

bool PrepareStrips(Set& g, RE::Actor* actor, float wet, D3D d3d) {
    bool ok = !g.parts.empty();
    for (auto& pp : g.parts) {
        Part& s = *pp;
        ++s.serial;
        s.wetSeen = wet;
        if (FineHidden(s, actor)) { SetCulled(s, true); ok = false; continue; }
        MirrorLook(s);
        if (d3d != D3D::kNone && !s.bufTried && s.serial >= s.bufNext) SetupBuffer(s, d3d);
        if (!s.buf || !s.buf->nbtOk || s.buf->data.size() < std::size_t(s.verts) * s.buf->stride || d3d == D3D::kNone) ok = false;
    }
    return ok;
}
bool StripsDead(const Set& g) {
    for (auto& pp : g.parts) if (pp->dead) return true;
    return false;
}

void PresentStrips(Set& g, bool shown, D3D d3d) {
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& pp : g.parts) {
        Part& s = *pp;
        if (!shown || !s.page || !s.shape || !s.buf || !s.buf->nbtOk) { SetCulled(s, true); continue; }
        hs::split::Page& p = *s.page;
        const std::size_t nv = s.verts;
        if (p.verts.size() != nv * 4 || p.nbt.size() != nv * 8 || p.dirty.size() != s.strands || s.buf->data.size() < nv * s.buf->stride) {
            SetCulled(s, true);
            continue;
        }
        if (p.drawn) {
            auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if (!dyn.dynamicData || dyn.dataSize < nv * 16u) { SetCulled(s, true); s.track.clear(); continue; }
            if (g.paced) {
                s.track.take(p.verts, g.poseTime, g.cut || s.culled, false);
                if (s.track.was.size() == s.track.now.size())
                    for (std::uint32_t k = 0; k < s.strands; ++k)
                        if (p.dirty[k] & 2) std::memcpy(&s.track.was[std::size_t(k) * s.points * 8], &s.track.now[std::size_t(k) * s.points * 8], std::size_t(s.points) * 32);
                s.track.place(static_cast<float*>(dyn.dynamicData), g.poseWant, std::size_t(s.points) * 2, g.paceParallel);
            } else {
                s.track.clear();
                std::memcpy(dyn.dynamicData, p.verts.data(), nv * 16);
            }
        } else {
            s.track.clear();
        }
        auto& b = *s.buf;
        static std::vector<std::uint8_t> now;
        now.assign(s.strands, 0);
        const std::uint32_t per = s.points * 2;
        bool any = false;
        for (std::uint32_t k = 0; k < s.strands; ++k) {
            const std::uint8_t what = p.dirty[k];
            if (!what) continue;
            for (std::size_t v = std::size_t(k) * per, e = v + per; v < e; ++v) {
                std::uint8_t* to = &b.data[v * b.stride];
                std::memcpy(to + b.nbtOff, &p.nbt[v * 8], 8);
                if (what & 2) {
                    const std::uint16_t h[2] = {FloatToHalf(p.uv[v * 2]), FloatToHalf(p.uv[v * 2 + 1])};
                    std::memcpy(to + b.uvOff, h, 4);
                    if (b.colOk) std::memcpy(to + b.colOff, &p.col[v], 4);
                }
            }
            p.dirty[k] = 0;
            now[k] = 1;
            any = true;
        }
        if (any) {
            if (d3d == D3D::kQueue) QueueDirty(s, now.data(), s.strands, per);
            else UploadNow(s, now);
        }
        s.uvUp = s.uvHave = true;
        s.uvSeen = p.version;
        SetCulled(s, p.drawn == 0);
        if (!p.drawn && s.mvKey) {
            hsp::render::RemoveHairMesh(s.mvKey);
            s.mvKey = 0;
        }
    }
    ++g.frames;
    g.msMain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
void HideStrips(Set& g, RE::Actor* actor) {
    for (auto& pp : g.parts)
        if (!pp->culled && FineHidden(*pp, actor)) SetCulled(*pp, true);
}

namespace {
bool RegisterMV(Part& s) {
    const std::uint32_t nv = s.verts;
    const std::vector<float>& uv = s.page ? s.page->uv : s.fine ? s.ribs.uv() : s.uvF;
    if (!s.uvHave || uv.size() != std::size_t(nv) * 2) return false;
    hsp::render::CoatMesh m;
    m.strands = s.strands;
    m.points = s.points;
    m.uv = uv;
    const std::size_t np = std::size_t(s.strands) * s.points;
    m.boneIdx.assign(np * 4, 0u);
    m.weights.assign(np * 4, 0.0f);
    for (std::size_t i = 0; i < np; ++i) m.weights[i * 4] = 1.0f;
    auto* lm = MaterialOf(s.shape.get());
    if (lm && lm->diffuseTexture && lm->diffuseTexture->rendererTexture) m.diffuse = lm->diffuseTexture->rendererTexture->resourceView;
    if (!m.diffuse) return false;
    if (auto* ap = s.shape->GetGeometryRuntimeData().alphaProperty.get()) m.alphaRef = float(ap->alphaThreshold) / 255.0f;
    const auto key = reinterpret_cast<std::uintptr_t>(s.shape.get());
    if (!hsp::render::SetHairMesh(key, m, s.player)) return false;
    s.mvKey = key;
    s.mvUvVersion = s.mvUvPending = s.uvSeen;
    return true;
}
}

static void PartSubmitMotion(Part& s, bool workerBusy, std::uint32_t tick) {
    if (!s.shape || !s.headBone || !s.skinBone || s.slot < 0) return;
    if (s.culled || s.shape->GetAppCulled() ||
        hsp::helmet::HairShapeHidden(s.layer0.get()) ||
        hsp::helmet::HairShapeHidden(s.shape.get())) return;
    if (s.fine && s.mvKey && s.uvHave && s.mvUvVersion != s.uvSeen) {
        if (hsp::render::SetHairUV(s.mvKey, s.page ? s.page->uv : s.ribs.uv())) s.mvUvVersion = s.mvUvPending = s.uvSeen;
        else s.mvKey = 0;
    } else if (s.mvKey && !workerBusy && s.uvHave && s.mvUvVersion != s.uvSeen) {
        if (s.mvUvPending != s.uvSeen) {
            s.mvUvPending = s.uvSeen;
            s.mvUvTick = tick;
        } else if (tick - s.mvUvTick >= 20) {
            if (!RegisterMV(s)) s.mvUvTick = tick;
        }
    }
    if (!s.mvKey) {
        if (workerBusy || tick < s.mvRetry) return;
        s.mvRetry = tick + 60;
        if (!RegisterMV(s)) return;
    }
    float bones[12];
    const hs::M34 mt = ToM34(s.skinBone->world * s.skinToBone);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) bones[r * 4 + c] = mt.m[r][c];
    auto& dyn = s.shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (!dyn.dynamicData || dyn.dataSize < s.verts * 16u) return;
    if (!hsp::render::SubmitHairFrame(s.mvKey, static_cast<const float*>(dyn.dynamicData), s.verts, bones, 1)) s.mvKey = 0;
}

void SubmitMotion(Set& g, bool workerBusy) {
    static std::uint32_t tick = 0;
    ++tick;
    for (auto& pp : g.parts) PartSubmitMotion(*pp, workerBusy, tick);
}

std::uint32_t SubmitCoat(Set& g, const hs::StrandSim& sim, float wet, const float tint[3], const float hue[3], const float head[3]) {
    static std::vector<float> coat, id;
    std::uint32_t sent = 0;
    for (auto& pp : g.parts) {
        Part& s = *pp;
        const bool want = wet > 0.01f && s.mvKey && (s.hangOk || s.fine) && !s.dead && s.slot >= 0 && !s.culled &&
                          !hsp::helmet::HairShapeHidden(s.layer0.get()) && !hsp::helmet::HairShapeHidden(s.shape.get());
        if (!want) {
            if (s.coatHanded && s.mvKey) hsp::render::SubmitHairCoat(s.mvKey, nullptr, 0, nullptr, nullptr, nullptr);
            s.coatSent = s.coatHanded = false;
            continue;
        }
        coat.assign(s.strands, 0.0f);
        id.assign(s.strands, 0.0f);
        const std::uint32_t K = std::min<std::uint32_t>(s.page ? s.page->ribbons : s.fine ? s.ribs.ribbons() : s.hang.strands(), s.strands);
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::int32_t par = s.page ? s.page->strand[k] : s.fine ? s.ribs.strandOf(k) : s.hang.parentOf(k);
            if (par < 0 || !(s.page ? true : s.fine ? s.ribs.drawn(k) : s.hang.ribbonDrawn(k))) continue;
            coat[k] = wet * sim.strandPatch(std::uint32_t(par));
            id[k] = float(par);
        }
        s.coatHanded = hsp::render::SubmitHairCoat(s.mvKey, coat.data(), coat.size(), tint, hue, head, id.data());

        s.coatSent = s.coatHanded && hsp::render::HairCoatDrawn(s.mvKey);
        sent += s.coatHanded ? 1u : 0u;
    }
    return sent;
}

static void LogMarked(const Set& g, const hs::HangMarks* marks) {
    if (g.parts.empty()) return;
    {
        const hs::HangStats& s = g.parts[0]->st;
        std::uint32_t stood = 0;
        for (const auto& pp : g.parts) stood += pp->st.stoodIn;
        spdlog::info("hair length: '{}' ({:08X}): every drawn strand grows: {} carry a ribbon, {} lie under a neighbour's; kept at their "
                     "length: {} stubs (under 3 units), {} with the user's \"Nothing\" mark, {} with fewer than two drawn points; at the "
                     "face: {} joins whose added hair the face guard leads to its side, {} joins moved up their strand first, {} strands under "
                     "the nearest ribbon; {} strands the file does not draw hidden under the nearest ribbon (their layer children end there)",
                     g.name, g.actorID, s.candidates, stood, s.stubs, s.nothing, s.joinOut, s.faceLed, s.faceMoved, s.faceCovered,
                     s.hiddenCovered);
    }
    if (!marks) return;
    std::uint32_t carry = 0, covered = 0;
    for (const auto& pp : g.parts) {
        carry += pp->st.markedCarry;
        covered += pp->st.markedCovered;
    }

    const std::uint32_t n = g.parts[0]->st.marked, out = g.parts[0]->st.markedOut, face = g.parts[0]->st.markedFace;
    const std::uint32_t dropped = n > carry + covered + out ? n - carry - covered - out : 0;
    spdlog::info("hair length: '{}' ({:08X}): marked {} strands to grow, {} carry a ribbon, {} covered by a neighbour's ribbon, {} dropped; "
                 "{} of the marked have fewer than two drawn points (nothing to grow from), {} of them join at the face (led to its side)",
                 g.name, g.actorID, n, carry, covered, dropped, out, face);
}

SetPtr TryAttach(const AttachIn& in, std::string& why, bool* final) {
    PurgeWarmCache();
    SetPtr set(new Set());
    set->name = in.name;
    set->actorID = in.actor ? in.actor->GetFormID() : 0;
    set->player = in.player;
    set->asked = in.parts;
    set->lively = in.params.lively;
    WarmExt warm;
    bool warmHit = false;
    if (in.player) {
        auto& wc = WarmCache();
        if (auto it = wc.find(set->actorID); it != wc.end()) {
            if (it->second.model == in.model &&
                std::chrono::steady_clock::now() - it->second.savedAt < std::chrono::seconds(5)) {
                warm = std::move(it->second);
                warmHit = true;
            }
            wc.erase(it);
        }
    }
    auto first = AttachPart(*set, in, 0, why, final);
    if (!first) return nullptr;

    set->rigidTie = first->st.rigidTie;
    if (in.sim && !first->st.tailBundle && !first->st.tied)
        set->drape = hs::BraidDrape::bind(in.sim->keptRest(), in.sim->layout().cap, in.skinToHead);
    set->useParts = std::max<std::uint32_t>(first->st.parts, 1);
    const std::uint32_t candidates = first->st.candidates;
    set->parts.push_back(std::move(first));
    if (warmHit && warm.shellAct) set->shellAct = std::move(warm.shellAct);
    const bool attachAll = (in.attachAll || warmHit) && set->useParts > 1;
    if (attachAll) {
        for (std::uint32_t part = 1; part < set->useParts; ++part) {
            std::string w2;
            bool f2 = false;
            auto next = AttachPart(*set, in, part, w2, &f2);
            if (!next) {
                spdlog::info("hair length: '{}' ({:08X}): part {} of {} not attached immediately: {}", set->name, set->actorID, part + 1, set->useParts, w2);
                break;
            }
            set->parts.push_back(std::move(next));
        }
    }
    set->moreDone = set->parts.size() >= set->useParts;
    if (warmHit) {
        std::uint32_t restored = 0, uvHits = 0;
        for (std::size_t i = 0; i < set->parts.size(); ++i) {
            auto& pp = *set->parts[i];
            if (i < warm.parts.size() && pp.hangOk && pp.hang.restoreWarmState(warm.parts[i])) {
                pp.ran = true;
                ++restored;
                if (pp.uvUp && pp.buf && std::fabs(pp.hang.lengthNow() - pp.buf->uvLen) < 1e-4f) {
                    pp.uvSeen = pp.hang.uvVersion();
                    ++uvHits;
                } else if (pp.uvUp) {
                    pp.uvHave = pp.uvUp = pp.uvFresh = pp.fullPending = false;
                }
            } else if (pp.uvUp) {
                ++uvHits;
            }
        }
        spdlog::info("hair length: '{}' ({:08X}): warm re-attach ({}/{} parts, {} restored, body shell {}, {} GPU UV cache hits)",
                     set->name, set->actorID, set->parts.size(), set->useParts, restored,
                     set->shellAct ? "kept" : "none", uvHits);
    }
    if (!set->moreDone)
        spdlog::info("hair length: '{}' ({:08X}): {} of its strands can be made longer, {} ribbons per slot: {} slots will be used ({} allowed by "
                     "iHairLengthPlayerSlots, {} in the template); the other parts attach on the next frames",
                     set->name, set->actorID, candidates, ThePool().strands, set->useParts, in.parts, ThePool().slots.size());
    else
        LogMarked(*set, in.marks);
    return set;
}

bool PartsPending(const Set& g) { return !g.moreDone && g.tick >= g.moreTick; }

bool RigidTie(const Set& g) { return g.rigidTie; }
bool HasDrape(const Set& g) { return bool(g.drape); }
void WriteDrape(const Set& g, const hs::StrandSim& sim, float* mesh) {
    if (!g.drape || !mesh || !sim.keptFollow() || sim.helmetActive() || !sim.writesKeptCards()) return;
    g.drape->write(mesh + size_t(sim.vertexCount()) * 4, sim.layout().extra);
    if (hs::trace::File()) hs::trace::Line("drape", hs::trace::Sum(mesh + size_t(sim.vertexCount()) * 4, size_t(sim.layout().extra) * 16));
}
std::uint32_t PartsAsked(const Set& g) { return g.asked; }
bool LivelyAsked(const Set& g) { return g.lively; }

void AttachMore(Set& g, const AttachIn& in) {
    if (g.moreDone) return;
    const std::uint32_t part = std::uint32_t(g.parts.size());
    if (part >= g.useParts) { g.moreDone = true; return; }
    std::string why;
    bool final = false;
    auto next = AttachPart(g, in, part, why, &final);
    if (!next) {
        ++g.moreTries;
        if (final || g.moreTries >= 8) {
            g.moreDone = true;
            spdlog::info("hair length: '{}' ({:08X}): part {} of {} not attached: {} (not tried again; the added hair stays hidden with {} of {} parts)", g.name,
                         g.actorID, part + 1, g.useParts, why, g.parts.size(), g.useParts);
        } else {
            if (g.moreTries == 1)
                spdlog::info("hair length: '{}' ({:08X}): part {} of {} not attached: {} (next try in half a second)", g.name, g.actorID, part + 1,
                             g.useParts, why);
            g.moreTick = g.tick + 30;
        }
        return;
    }
    PartMaintain(*next, in.actor, *in.sim, in.params);
    g.parts.push_back(std::move(next));
    g.moreTries = 0;
    g.moreTick = g.tick;
    if (g.parts.size() < g.useParts) return;
    g.moreDone = true;
    std::uint32_t ribbons = 0;
    for (const auto& pp : g.parts) ribbons += pp->st.ribbons;
    const std::uint32_t candidates = g.parts[0]->st.candidates;
    spdlog::info("hair length: '{}' ({:08X}): all {} parts attached: {} ribbons for {} strands that can be made longer ({:.0f}%)", g.name, g.actorID,
                 g.parts.size(), ribbons, candidates, candidates ? 100.0 * std::min(ribbons, candidates) / candidates : 0.0);
    LogMarked(g, in.marks);
}

const hs::HangMarks* MarksFor(const std::string& name) {
    struct Entry { hs::HangMarks m; std::vector<std::uint8_t> bits; };
    static std::unordered_map<std::string, Entry> s_map;
    static bool s_loaded = false;
    if (!s_loaded) {
        s_loaded = true;
        std::ifstream f("Data/meshes/HairStrands/length_marks.bin", std::ios::binary);
        std::vector<char> d;
        if (f) d.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        std::size_t o = 8;
        std::uint32_t n = 0;
        bool ok = d.size() >= 8 && std::memcmp(d.data(), "HLM1", 4) == 0;
        if (ok) std::memcpy(&n, d.data() + 4, 4);
        for (std::uint32_t i = 0; ok && i < n; ++i) {
            if (o + 1 > d.size()) { ok = false; break; }
            const std::size_t ln = static_cast<std::uint8_t>(d[o]);
            o += 1;
            if (o + ln + 5 > d.size()) { ok = false; break; }
            std::string key(d.data() + o, ln);
            o += ln;
            Entry e;
            e.m.mode = static_cast<std::uint8_t>(d[o]);
            std::memcpy(&e.m.strands, d.data() + o + 1, 4);
            o += 5;
            if (e.m.mode == 0) {
                if (e.m.strands > 1000000u) { ok = false; break; }
                const std::size_t nb = (std::size_t(e.m.strands) + 3) / 4;
                if (o + nb > d.size()) { ok = false; break; }
                e.bits.assign(d.begin() + o, d.begin() + o + nb);
                o += nb;
            }
            s_map[key] = std::move(e);
        }
        for (auto& [k, e] : s_map) e.m.bits = e.bits.empty() ? nullptr : e.bits.data();
        if (d.empty()) spdlog::info("hair length: no length_marks.bin (the falling rule alone decides which strands grow)");
        else spdlog::info("hair length: length_marks.bin: {} hairstyles with the user's marks{}", s_map.size(), ok ? "" : " (the file ends early: the rest is ignored)");
    }
    if (s_map.empty()) return nullptr;
    std::string key = name;
    for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto it = s_map.find(key);
    return it == s_map.end() ? nullptr : &it->second.m;
}

}
