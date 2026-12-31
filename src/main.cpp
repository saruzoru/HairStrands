// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "drip_clock.h"
#include "strand_sim.h"
#include "config.h"
#include "menu.h"
#include "world.h"
#include "wisp_rig.h"
#include "render.h"
#include "gpu_game.h"
#include "helmet.h"
#include "tan_cadence.h"
#include "layers_game.h"
#include "tan_gpu.h"
#include "park.h"
#include "ext_game.h"
#include "length_ui.h"
#include "npc_hair_override.h"
#include "npc_length.h"
#include "wet_rules.h"
#include "draw_ahead.h"
#include "solver_pool.h"
#include "hair_report.h"

#include <d3d11.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace {
constexpr const char* kVersion = "0.14.11.8";

using hsp::Cfg;

bool InitLog() {
    wchar_t* docs = nullptr;
    if (::SHGetKnownFolderPath(FOLDERID_Documents, KF_FLAG_DEFAULT, nullptr, &docs) != S_OK || !docs) {
        if (docs) ::CoTaskMemFree(docs);
        return false;
    }

    const auto dir = std::filesystem::path(docs) / "My Games" / "Skyrim Special Edition" / "SKSE";
    ::CoTaskMemFree(docs);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    auto sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>((dir / "HairStrands.log").string(), true);
    auto log = std::make_shared<spdlog::logger>("HairStrands", sink);
    log->set_pattern("%H:%M:%S.%e [%l] %v");
    spdlog::set_default_logger(log);
    spdlog::set_level(spdlog::level::info);
    spdlog::flush_on(spdlog::level::info);
    return true;
}

float HalfToFloat(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            std::uint32_t m = mant, e = 113;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

hs::M34 ToM34(const RE::NiTransform& t) {
    hs::M34 m;
    const float s = std::isfinite(t.scale) ? t.scale : 1.0f;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m.m[r][c] = t.rotate.entry[r][c] * s;
    }
    m.m[0][3] = t.translate.x; m.m[1][3] = t.translate.y; m.m[2][3] = t.translate.z;
    return m;
}

struct Instance;

struct VCBuf {
    ID3D11Buffer* game = nullptr;
    bool gameRef = false;
    std::vector<RE::BSGraphics::TriShape*> owners;
    ID3D11Buffer* target = nullptr;
    ID3D11Buffer* orig = nullptr;
    bool swapped = false;
    std::vector<std::uint8_t> data;
    std::vector<std::uint16_t> map;
    std::uint32_t stride = 0, colorOff = 0, count = 0;
    std::uint32_t uvOff = 0;
    bool colourOk = false;

    std::uint32_t nbtOff = 0;
    bool nbtOk = false;
    std::vector<std::uint8_t> rest8;
    std::vector<Instance*> users;
    Instance* writer = nullptr;

    std::shared_ptr<hs::tanq::Queue> q;
    std::atomic<hs::tanq::Queue*> qp{nullptr};
    ~VCBuf() { if (q) hs::tanq::Close(*q); }
};
auto& g_partBufs = *new std::unordered_map<ID3D11Buffer*, std::weak_ptr<VCBuf>>();
void DropPartitionUser(Instance& in);

struct Instance {
    hsp::gpu::Handle gpu;
    bool gpuActive = false;
    bool gpuAdaptive = true;
    RE::NiPointer<RE::BSDynamicTriShape> shape;
    const void* root3d = nullptr;
    RE::FormID actorID = 0;
    std::vector<RE::NiPointer<RE::NiAVObject>> bones;
    std::vector<RE::NiTransform> skinToBone;
    std::vector<hs::M34> mats;
    hs::StrandSim sim;
    std::string name;
    double msSum = 0;
    std::uint32_t steps = 0;
    float peakTip = 0;

    float pushPeak[4] = {0, 0, 0, 0};
    float pushSdfPeak = 0;
    float stretchPeak = 0;
    std::uint32_t stretchOverPeak = 0;
    float stretchAbsPeak = 0;
    std::uint32_t stretchAbsOverPeak = 0;
    double panelMs = 0;
    std::uint32_t panelSteps = 0;
    float panelPeak = 0;
    std::uint32_t lastRepeated = 0;

    std::vector<std::uint8_t> heldPose;
    std::size_t heldExtraOffset = 0;
    std::vector<std::uint8_t> heldExtra;
    const void* heldFrom = nullptr;
    std::uint32_t heldSize = 0;
    std::uint32_t heldFrames = 0;
    std::uint32_t guardCalls = 0, guardRestores = 0, guardVerified = 0, guardInvalid = 0;
    std::uint32_t faceRestores = 0, renderChecks = 0, renderMatches = 0;

    std::vector<std::uint8_t> aheadPrev;
    float aheadGap = 0, aheadAge = 0;

    double poseTime = 0, poseWasTime = 0, jobTime = 0;
    bool paced = false, drawnOn = false, fineGone = false;
    std::vector<std::uint8_t> drawnPose, extraWas, extraDrawn;
    std::uint32_t aheadResets = 0, aheadRepeated = 0;
    std::uint32_t aheadArm = 0;
    std::uint32_t aheadFrames = 0;

    bool wispMode = false;
    hs::WispRig rig;
    std::vector<std::int32_t> cardSkinIdx;
    std::vector<RE::NiPointer<RE::NiAVObject>> wispNodes;
    std::vector<RE::NiTransform> wispBindLocal;
    std::vector<hs::M34> cardMats, boneWorld;

    RE::BSLightingShaderMaterialBase* mat = nullptr;
    RE::BSLightingShaderMaterialHairTint* tintMat = nullptr;
    RE::NiColor tint0{};
    float specPower0 = 0, specScale0 = 0;
    float lookApplied = -1.0f;
    bool lookDirty = false;
    RE::NiColor tintWritten{};
    float lookWet = 0.0f;
    const void* matSeen = nullptr;

    struct ShadeKeep {
        const void* prop = nullptr;
        RE::NiColor color{};
        float mult = 1.0f;
        bool own = false;
    };
    ShadeKeep shade;
    struct ExtraLook {
        ShadeKeep shade;
        float lightApplied = 0.0f;
        RE::NiPointer<RE::BSGeometry> shape;
        RE::BSLightingShaderMaterialBase* mat = nullptr;
        RE::BSLightingShaderMaterialHairTint* tintMat = nullptr;
        const void* matSeen = nullptr;
        RE::NiColor tint0{}, tintWritten{}, spec0{};
        float specPower0 = 0, specScale0 = 0;
        float lookApplied = -1.0f;
        bool lookDirty = false;
    };
    std::vector<ExtraLook> extraLooks;
    bool flagsCaptured = false;
    bool cast0 = true, recv0 = true;
    int castApplied = -1, recvApplied = -1;

    std::vector<hs::M34> jobMats;
    std::vector<hs::Capsule> jobCols;
    std::vector<hs::Plane> jobPlanes;
    hs::FrameInput jobIn;
    hs::Params jobP;
    float jobDt = 0;
    bool jobQueued = false, resultReady = false;
    double workerMs = 0, workerMsSum = 0;

    RE::NiColor spec0{};
    bool vcTried = false, vcOk = false;
    std::vector<std::shared_ptr<VCBuf>> vcBufs;
    float vcApplied = -1.0f;
    hs::DripClock drip;
    std::chrono::steady_clock::time_point lastDrop{};
    float shortestGap = 0.0f, longestGap = 0.0f;
    bool coatMeshSet = false;
    int coatTries = 0;
    std::uint32_t coatTryFrame = 0;
    bool npcCoatSent = false;
    std::uint64_t dripSeed = 1;

    bool dripSeeded = false;
    bool dripUnder = false;
    float dripBurst = 0;
    float dripRateNow = 0;
    RE::NiPoint3 dripPos{};
    bool dripPosSet = false;
    std::uint32_t dripN = 0, dripExt = 0, dripMain = 0, dripLeft = 0, dripRight = 0, dripNoTip = 0, dripCapped = 0;
    float dripBelowSum = 0;
    std::chrono::steady_clock::time_point dripLogAt{};

    std::uintptr_t mvKey = 0;
    std::uint32_t mvRetry = 0;
    bool mvSrcLogged = false;

    std::vector<float> tanRestW;
    std::vector<std::uint8_t> tanDirty;
    std::vector<std::uint8_t> tanNow;
    std::uint32_t tanTurn = 0;
    hs::TangentCadence tanCadence;

    std::atomic<bool> partSetupPending{false};
    bool tanReady = false;
    bool tanWriting = false;
    bool tanSharedLogged = false;
    double tanKB = 0;
    std::uint32_t tanUploads = 0, tanBoxes = 0;

    std::vector<std::pair<ID3D11Buffer*, std::shared_ptr<hs::tanq::Readback>>> rbReqs;
    bool partOffLogged = false, tanQueued = false;
    std::uint32_t tanMerged = 0;
    hsp::helmet::HeadSdfState sdf;

    std::unique_ptr<hsp::layers::Set> layers;
    std::string model, layoutTag;
    std::int16_t alpha0 = -1;

    bool rigid = false;
    std::vector<RE::NiPointer<RE::NiAVObject>> fsmpBones;
    std::vector<RE::NiPointer<RE::NiNode>> rigidBones;
    int layersState = 0;
    std::uint32_t layersNextTry = 0;
    std::uint32_t earLogged = 0;
    std::uint32_t earWaitFrom = 0;

    hsp::ext::SetPtr fine;
    bool fineOff = false;
    std::uint32_t fineNextTry = 0;

    std::unique_ptr<hs::split::SplitHair> split;
    hsp::ext::SetPtr splitShapes;
    bool splitOff = false;
    bool splitFull = false;
    std::uint32_t splitNextTry = 0;
    std::chrono::steady_clock::time_point splitAt{};
    double splitMs = 0;
    std::uint32_t splitFrames = 0;
    hsp::ext::SetPtr ext;
    bool npcLength = false;
    std::uint8_t npcWarm = 0;
    std::uint32_t extTrimSig = 0;
    std::shared_ptr<const std::vector<std::uint8_t>> layerTrim;
    std::shared_ptr<const std::vector<std::uint8_t>> extTrim;
    std::int8_t extSupported = -1;
    std::uint32_t extNextTry = 0;
    std::uint32_t extUvWait = 0;
    std::uint32_t extTries = 0;
    std::vector<std::uint32_t> extCol;
    std::vector<float> extUv;
    bool warmSeed = false;

    ~Instance() { DropPartitionUser(*this); }
};

auto& g_instances = *new std::vector<std::unique_ptr<Instance>>();
std::vector<float> g_renderMob;
std::vector<Instance*> g_jobList;
std::vector<float> g_renderCoat;
std::vector<float> g_coatVerts;
void PushCoatSettings() {
    hsp::render::CoatSettings c;
    c.on = Cfg().coatPass;
    c.intensity = Cfg().coatIntensity;
    c.gloss = Cfg().coatGloss;
    c.sky = Cfg().coatSky;
    c.darkenVanilla = Cfg().wetDarkenVanilla;
    c.extraAmbient = Cfg().shadeLight;
    hsp::render::SetCoat(c);
    hsp::render::SetNpcCoat(Cfg().coatPass && Cfg().npcWetLook);
}
bool EndsWith(const char* s, const std::string& tail);
std::string OwnMaterial(RE::BSGeometry* shape, RE::BSGeometry* card);
void CaptureLook(Instance& in);
void CaptureExtraLooks(Instance& in, RE::Actor* actor);

void ApplyMobility(Instance& in) {
    const std::size_t nb = in.bones.size();
    std::vector<float> mob(nb, -1.0f), bend(nb, -1.0f);
    const bool sweptKnot = std::any_of(in.bones.begin(), in.bones.end(), [](const auto& bone) {
        const char* name = bone ? bone->name.c_str() : nullptr;
        return name && (EndsWith(name, "JG Orc07 Tail1") || EndsWith(name, "JG Orc02 Bun"));
    });
    for (std::size_t b = 0; b < nb; ++b) {
        const char* nm = in.bones[b] ? in.bones[b]->name.c_str() : nullptr;
        if (!nm) continue;
        if (sweptKnot && EndsWith(nm, "NPC Spine2 [Spn2]")) mob[b] = 0.0f;
        if (EndsWith(nm, "JG Orc07 Tail1") || EndsWith(nm, "JG Orc07 Tail2") ||
            EndsWith(nm, "JG Orc14 Tail1") || EndsWith(nm, "JG Orc14 Tail2") ||
            EndsWith(nm, "JG Orc02 Bun") || EndsWith(nm, "JG Orc08 Bun")) mob[b] = 0.0f;
        for (const auto& [k, v] : Cfg().boneMobility) if (EndsWith(nm, k)) mob[b] = v;
        for (const auto& [k, v] : Cfg().boneBend) if (EndsWith(nm, k)) bend[b] = v;
    }
    in.sim.setBoneMobility(mob, bend);
}

std::string LoadCards(Instance& in, const std::string& model) {
    std::filesystem::path p = std::filesystem::path("Data") / "Meshes" / model;
    p.replace_extension(".hsc");
    std::ifstream f(p, std::ios::binary);
    if (!f) return "no card sidecar (" + p.filename().string() + "): no guides";
    char magic[4]{};
    std::uint32_t hdr[2]{};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 8);
    if (!f || std::memcmp(magic, "HSC1", 4) != 0 || hdr[0] > 200000) return "card sidecar unreadable: no guides";
    std::vector<std::uint16_t> ids(hdr[0]);
    f.read(reinterpret_cast<char*>(ids.data()), std::streamsize(ids.size() * 2));
    if (!f) return "card sidecar short: no guides";
    std::string err;
    if (!in.sim.setCards(ids, hdr[1], err)) return "card sidecar rejected (" + err + "): no guides";
    return std::to_string(in.sim.guideCount()) + " guides from " + p.filename().string();
}
std::vector<float> g_renderPts;

hs::SolverPool* g_pool = nullptr;
std::vector<Instance*> g_poolList;
std::vector<double> g_batchMs;
std::uint32_t g_lateSinceLog = 0;
hs::PoseClock g_poseClock;
float g_pendingDt = 0;

float g_frameDt = 0;
std::uint32_t g_lateFrames = 0, g_onTimeFrames = 0, g_quietFrames = 0, g_cutLogs = 0;
int g_npcFullCut = 0;
constexpr std::uint32_t kAheadArm = 120;

void LayerTails(Instance& in) {
    if (in.layers->jobWant && in.ext && in.layers->lengthOn && (in.rigid || in.npcLength)) hsp::ext::Tails(*in.ext, in.sim.layout().strands, in.layers->tails);
    else in.layers->tails.clear();
}
void RunJob(Instance* in) {
    const auto c0 = std::chrono::steady_clock::now();
    in->jobIn.colliders = &in->jobCols;
    in->jobIn.planes = &in->jobPlanes;
    if (in->split) in->split->stepMain(in->sim, in->jobMats, in->jobDt, in->jobP, in->jobIn);
    else in->sim.step(in->jobMats, in->jobDt, in->jobP, in->jobIn);
    in->jobIn.tiePose = nullptr;
    in->workerMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

    if (in->ext) hsp::ext::Run(*in->ext, in->sim, in->jobMats, in->jobDt, in->jobP, in->jobIn, in->split.get());
    if (in->split) in->split->finish(in->sim, in->jobDt);

    if (in->layers) {
        LayerTails(*in);
        hsp::layers::Run(*in->layers, in->sim, in->jobMats, in->jobP);
    }
    in->resultReady = true;
    in->jobQueued = false;
}

void Dispatch(std::vector<Instance*>&& list) {
    if (list.empty()) return;
    if (!g_pool) {
        g_pool = new hs::SolverPool(hs::SolverPoolThreads(0));
        spdlog::info("solver pool started: {} thread(s) ({} hardware threads); each hair's step on the shared thread pool",
                     g_pool->threads(), std::thread::hardware_concurrency());
    } else if (g_pool->busy()) {
        static bool logged = false;
        if (!logged) { logged = true; spdlog::error("solver pool: a batch was due while the last one ran; this frame's steps dropped"); }
        for (Instance* in : list) in->jobQueued = false;
        return;
    } else if (!g_poolList.empty() && g_batchMs.size() < 4096) {
        g_batchMs.push_back(g_pool->lastBatchMs());
    }

    std::stable_sort(list.begin(), list.end(), [](const Instance* a, const Instance* b) { return a->workerMs > b->workerMs; });
    g_poolList = std::move(list);
    g_pool->start(g_poolList.size(), [](std::size_t i) { RunJob(g_poolList[i]); });
}

bool WorkerBusy() { return g_pool && g_pool->busy(); }

void WaitWorkerIdle() {
    if (g_pool) g_pool->waitIdleFor(std::chrono::seconds(2));
}

bool WaitWorkerIdleFor(int ms) {
    return !g_pool || g_pool->waitIdleFor(std::chrono::milliseconds(ms));
}
std::uint32_t g_frame = 0;
std::chrono::steady_clock::time_point g_lastStats{};
bool g_loggedNone = false;

struct RestCache {
    std::uint32_t verts = 0;
    float weight = -1.0f;
    std::vector<hs::V3> rest;
    std::uint32_t lastUse = 0;
    std::vector<float> w;
    std::vector<hs::V3> kept;
};

std::atomic<DWORD> g_renderTid{0};
std::uint32_t g_tidWaitFrames = 0;

std::atomic<DWORD> g_updateTid{0};
std::atomic<bool> g_hookSeen{false};

std::atomic<DWORD> g_hookAltTid{0};
std::atomic<std::uint32_t> g_updNoHook{0};
bool RenderHookHere() {
    g_hookSeen.store(true, std::memory_order_relaxed);
    const DWORD tid = ::GetCurrentThreadId(), up = g_updateTid.load(std::memory_order_relaxed);
    static std::atomic<DWORD> otherTid{0};
    static std::atomic<std::uint32_t> otherRun{0}, otherAt{0};
    if (up != 0 && tid == up) {
        g_updNoHook.store(0, std::memory_order_relaxed);
        otherRun.store(0, std::memory_order_relaxed);
        return true;
    }
    if (tid == g_hookAltTid.load(std::memory_order_relaxed)) return true;
    if (up != 0) {
        const std::uint32_t upd = g_updNoHook.load(std::memory_order_relaxed);
        if (otherTid.exchange(tid) != tid || upd == 0) otherRun.store(0, std::memory_order_relaxed);
        if (upd != 0 && otherAt.exchange(upd) != upd && otherRun.fetch_add(1) + 1 >= 600) {
            g_hookAltTid.store(tid, std::memory_order_relaxed);
            spdlog::warn("threads: the world is drawn on thread {} while the player updates on thread {} (600 frames in a row). "
                         "The hair's render work runs on thread {} from now on; reading meshes back from the GPU is off", tid, up, tid);
            return true;
        }
    }
    static std::atomic<std::uint32_t> skipped{0};
    const std::uint32_t n = skipped.fetch_add(1) + 1;
    if (n == 1 || n % 4000 == 0)
        spdlog::info("threads: world render hook call on thread {} ignored ({} so far): the hair updates on thread {} (0 = not yet). "
                     "Expected during loading screens only", tid, n, up);
    return false;
}

bool NoRenderHook() { return !g_hookSeen.load(std::memory_order_relaxed) && g_tidWaitFrames >= 300; }
bool D3DThreadHere() { return NoRenderHook(); }
std::unordered_map<std::string, RestCache> g_restCache;

std::unordered_map<const void*, std::chrono::steady_clock::time_point> g_detachedShapes;
struct LastDetach {
    std::string model;
    std::chrono::steady_clock::time_point at{};
};
std::unordered_map<RE::FormID, LastDetach> g_lastDetach;
struct ExtUvCache {
    std::string model;
    std::uint32_t nv = 0;
    std::vector<float> uv;
    std::vector<std::uint32_t> col;
};
std::unordered_map<RE::FormID, ExtUvCache> g_extUvCache;
bool g_fallbackActive = false;

bool g_frozen = false;
bool TimeFrozen() {
    auto* m = RE::Main::GetSingleton();
    return m && m->GetRuntimeData().freezeTime;
}

float FrozenDt(const hs::StrandSim& sim) { return sim.needsStart() ? 1.0f / 60.0f : 0.0f; }
bool g_fallbackRaceMenu = false;
std::chrono::steady_clock::time_point g_fallbackSince{};

std::recursive_mutex g_hairLock;
std::atomic<std::uint64_t> g_lengthShapes{ 0 };
void DropNpcs(bool restore);

void CollectShapes(RE::NiAVObject* obj, int depth, std::unordered_set<RE::NiAVObject*>& seen,
                   std::vector<RE::BSDynamicTriShape*>& out) {
    if (!obj || depth > 16 || !seen.insert(obj).second) return;
    if (auto* dyn = obj->AsDynamicTriShape()) {
        out.push_back(dyn);
        return;
    }
    if (auto* node = obj->AsNode()) {
        for (auto& child : node->GetChildren()) CollectShapes(child.get(), depth + 1, seen, out);
    }
}

std::unique_ptr<Instance> TryAttachWisp(RE::Actor* actor, RE::BSDynamicTriShape* shape, const hs::Layout& layout,
                                        const std::string& model, std::string& why);
void EnsurePartitionSetup(Instance& in);
bool InTree(RE::NiAVObject* o, const void* root);

std::unique_ptr<Instance> TryAttach(RE::Actor* actor, RE::BSDynamicTriShape* shape, const std::string& layoutTag,
                                    const std::string& model, bool cacheRest, std::string& why) {
    hs::Layout layout;
    if (!hs::parseLayout(layoutTag, layout, why)) return nullptr;
    if (layoutTag.find(";bones=") != std::string::npos) return TryAttachWisp(actor, shape, layout, model, why);

    auto& geom = shape->GetGeometryRuntimeData();
    auto* skinInst = geom.skinInstance.get();
    if (!skinInst || !skinInst->skinData || !skinInst->bones) { why = "not skinned"; return nullptr; }
    auto* skinData = skinInst->skinData.get();
    const std::uint32_t nb = skinData->GetBoneCount();
    if (nb == 0 || nb > 512) { why = "bad bone count"; return nullptr; }
    if (!skinData->GetBoneDataAddress(0)) { why = "missing bone transforms"; return nullptr; }

    auto inst = std::make_unique<Instance>();
    inst->shape = RE::NiPointer<RE::BSDynamicTriShape>(shape);
    inst->root3d = actor->Get3D(false);
    inst->actorID = actor->GetFormID();
    inst->name = shape->name.c_str() ? shape->name.c_str() : "";
    inst->model = model;
    inst->layoutTag = layoutTag;
    inst->bones.resize(nb);
    inst->skinToBone.resize(nb);
    inst->mats.resize(nb);
    std::int32_t head = -1;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* node = skinInst->bones[b];
        if (!node) { why = "null bone " + std::to_string(b); return nullptr; }
        inst->bones[b] = RE::NiPointer<RE::NiAVObject>(node);
        inst->skinToBone[b] = skinData->GetBoneDataSkinToBone(b);
        if (node->name == "NPC Head [Head]") head = std::int32_t(b);
    }
    if (head < 0) { why = "no NPC Head [Head] bone"; return nullptr; }

    if (inst->actorID == 0x14 && (!inst->root3d || !InTree(shape, inst->root3d) ||
        !InTree(inst->bones[std::size_t(head)].get(), inst->root3d))) {
        why = "waiting for the hair and head bone on the current skeleton";
        return nullptr;
    }

    const std::uint32_t nv = layout.strands * layout.points * 2;
    const std::uint32_t shapeVerts = shape->GetTrishapeRuntimeData().vertexCount;
    if (shapeVerts != nv + layout.extra) { why = "shape has " + std::to_string(shapeVerts) + " vertices, tag says " + std::to_string(nv + layout.extra); return nullptr; }

    std::vector<hs::V3> rest(nv);
    std::vector<float> restW(nv);
    std::vector<hs::V3> keptRest;
    {
        auto& dyn = shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (!dyn.dynamicData || dyn.dataSize < nv * 16u) { why = "dynamic data missing"; return nullptr; }
        const float* src = static_cast<const float*>(dyn.dynamicData);
        for (std::uint32_t v = 0; v < nv; ++v) { rest[v] = {src[v * 4], src[v * 4 + 1], src[v * 4 + 2]}; restW[v] = src[v * 4 + 3]; }
        if (layout.extra && dyn.dataSize >= (nv + layout.extra) * 16u) {
            keptRest.resize(layout.extra);
            for (std::uint32_t k = 0; k < layout.extra; ++k)
                keptRest[k] = {src[(nv + k) * 4], src[(nv + k) * 4 + 1], src[(nv + k) * 4 + 2]};
        }
    }

    std::string restNote = "rest pose from the vertex buffer";
    if (cacheRest) {
        const std::string key = std::format("{:08X}|{}", actor->GetFormID(), model);
        auto* npcBase = actor->GetActorBase();
        const float weight = npcBase ? npcBase->weight : -1.0f;
        auto it = g_restCache.find(key);
        if (it != g_restCache.end() && it->second.verts == nv && it->second.weight == weight && it->second.rest.size() == nv) {
            float dev = 0.0f;
            for (std::uint32_t v = 0; v < nv; ++v) dev = std::max(dev, hs::len(rest[v] - it->second.rest[v]));
            rest = it->second.rest;
            if (it->second.w.size() == nv) restW = it->second.w;
            if (it->second.kept.size() == keptRest.size()) keptRest = it->second.kept;
            it->second.lastUse = g_frame;
            restNote = std::format("rest pose from the cached original (the live buffer differs by up to {:.2f} units)", dev);
        } else {
            if (g_restCache.size() >= 6) {
                auto old = std::min_element(g_restCache.begin(), g_restCache.end(),
                                            [](const auto& a, const auto& b) { return a.second.lastUse < b.second.lastUse; });
                g_restCache.erase(old);
            }
            g_restCache[key] = RestCache{nv, weight, rest, g_frame, restW};
            g_restCache[key].kept = keptRest;
            restNote = "rest pose from the vertex buffer (first attach: cached)";
        }
    }
    if (actor->GetFormID() == 0x14) {
        if (auto dit = g_detachedShapes.find(shape); dit != g_detachedShapes.end()) {
            const double ago = std::chrono::duration<double>(std::chrono::steady_clock::now() - dit->second).count();
            restNote += std::format("; same shape address as the one detached {:.1f} s ago", ago);
        } else if (!g_detachedShapes.empty()) {
            restNote += "; a new shape object (not one we detached)";
        }
    }

    std::vector<hs::PointSkin> skin(nv / 2);
    std::vector<std::uint8_t> used(nv / 2, 0);

    std::vector<hs::PointSkin> keptSkin(keptRest.size());
    std::vector<std::uint8_t> keptUsed(keptRest.size(), 0);
    bool any = false;
    for (std::uint32_t b = 0; b < nb; ++b) {
        const auto* bvd = skinData->GetBoneDataBoneVertData(b);
        const std::uint16_t cnt = skinData->GetBoneDataVerts(b);
        if (!bvd) continue;
        for (std::uint16_t k = 0; k < cnt; ++k) {
            const std::uint32_t v = bvd[k].vert;
            if (v >= nv && v - nv < keptSkin.size() && bvd[k].weight > 0) {
                auto& ks = keptSkin[v - nv];
                auto& ku = keptUsed[v - nv];
                if (ku < 4) { ks.bone[ku] = std::uint16_t(b); ks.w[ku] = bvd[k].weight; ++ku; }
                continue;
            }
            if (v >= nv || (v & 1u) || !(bvd[k].weight > 0)) continue;
            auto& ps = skin[v / 2];
            auto& u = used[v / 2];
            if (u < 4) { ps.bone[u] = std::uint16_t(b); ps.w[u] = bvd[k].weight; ++u; any = true; }
        }
    }
    const char* source = "NiSkinData";
    if (!any && skinInst->skinPartition) {
        source = "NiSkinPartition";
        auto* sp = skinInst->skinPartition.get();
        for (std::uint32_t p = 0; p < sp->numPartitions; ++p) {
            const auto& part = sp->partitions[p];
            if (!part.buffData || !part.buffData->rawVertexData || !part.triList || !part.bones) continue;
            auto vd = part.vertexDesc;
            const std::uint32_t vsize = vd.GetSize();
            const std::uint32_t off = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
            if (!(vd.GetFlags() & RE::BSGraphics::Vertex::VF_SKINNED) || vsize < off + 12) continue;
            for (std::uint32_t t = 0; t < std::uint32_t(part.triangles) * 3u; ++t) {
                const std::uint32_t v = part.triList[t];
                if (v >= nv && v - nv < keptSkin.size() && !keptUsed[v - nv]) {
                    const std::uint8_t* e = part.buffData->rawVertexData + std::size_t(v) * vsize + off;
                    const auto* hw = reinterpret_cast<const std::uint16_t*>(e);
                    auto& ks = keptSkin[v - nv];
                    for (int k = 0; k < 4; ++k) {
                        const std::uint8_t local = e[8 + k];
                        const float w = HalfToFloat(hw[k]);
                        if (local < part.numBones && w > 0) { ks.bone[k] = part.bones[local]; ks.w[k] = w; }
                    }
                    keptUsed[v - nv] = 4;
                    continue;
                }
                if (v >= nv || (v & 1u) || used[v / 2]) continue;
                const std::uint8_t* e = part.buffData->rawVertexData + std::size_t(v) * vsize + off;
                const auto* hw = reinterpret_cast<const std::uint16_t*>(e);
                auto& ps = skin[v / 2];
                for (int k = 0; k < 4; ++k) {
                    const std::uint8_t local = e[8 + k];
                    const float w = HalfToFloat(hw[k]);
                    if (local < part.numBones && w > 0) { ps.bone[k] = part.bones[local]; ps.w[k] = w; any = true; }
                }
                used[v / 2] = 4;
            }
        }
    }
    if (!any) { why = "no skin weights found"; return nullptr; }
    for (auto& ps : skin) {
        float s = ps.w[0] + ps.w[1] + ps.w[2] + ps.w[3];
        if (s > 1e-5f) for (float& w : ps.w) w /= s;
    }
    for (auto& ks : keptSkin) {
        float s = ks.w[0] + ks.w[1] + ks.w[2] + ks.w[3];
        if (s > 1e-5f) for (float& w : ks.w) w /= s;
    }
    if (!inst->sim.init(layout, rest, skin, std::uint32_t(head), why)) return nullptr;
    if (!keptRest.empty()) {
        inst->sim.setKeptCards(keptRest, keptSkin);
        inst->sim.setKeptFollow(actor->GetFormID() != 0x14);
    }
    const std::string cards = LoadCards(*inst, model);
    ApplyMobility(*inst);
    CaptureLook(*inst);
    CaptureExtraLooks(*inst, actor);
    spdlog::info("attached to '{}' on {:08X}: {} strands x {} points ({} card), {} verts, {} bones, weights from {}; {} wisps in {} locks; {}; {} strands pinned (head-only weights or mobility 0); {}",
                 inst->name, actor->GetFormID(), layout.strands, layout.points, layout.cardStrands, nv, nb, source,
                 inst->sim.stats().wisps, inst->sim.stats().locks, cards, inst->sim.stats().pinned, restNote);
    if (!keptRest.empty())
        spdlog::info("kept cards on '{}' ({:08X}): {} vertices, {} bound to strands, {} rigid with the head (head-only weights), "
                     "follow {}", inst->name, actor->GetFormID(), keptRest.size(), inst->sim.keptBound(),
                     inst->sim.keptRigid(), actor->GetFormID() != 0x14 ? "on" : "off for now (FSMP moves them; on in rigid mode)");

    inst->tanRestW = std::move(restW);
    if (actor->GetFormID() == 0x14) {
        if (auto dit = g_lastDetach.find(actor->GetFormID());
            dit != g_lastDetach.end() && dit->second.model == model &&
            std::chrono::steady_clock::now() - dit->second.at < std::chrono::seconds(5)) {
            inst->warmSeed = true;
        }
    }
    inst->partSetupPending = true;
    EnsurePartitionSetup(*inst);
    return inst;
}

void RestoreWisp(Instance& in);

RE::BSShaderProperty* ShaderProp(Instance& in) {
    return in.shape ? in.shape->GetGeometryRuntimeData().shaderProperty.get() : nullptr;
}

void CaptureLook(Instance& in) {
    auto* prop = ShaderProp(in);
    if (!prop) return;
    if (!in.flagsCaptured) {
        in.flagsCaptured = true;
        in.cast0 = prop->flags.all(RE::BSShaderProperty::EShaderPropertyFlag::kCastShadows);
        in.recv0 = prop->flags.all(RE::BSShaderProperty::EShaderPropertyFlag::kReceiveShadows);
    }
    auto* m = static_cast<RE::BSShaderMaterial*>(prop->material);
    in.matSeen = m;
    in.mat = nullptr;
    in.tintMat = nullptr;
    in.lookApplied = -1.0f;
    auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(prop);
    if (!m || !lp) return;
    in.mat = static_cast<RE::BSLightingShaderMaterialBase*>(m);
    in.specPower0 = in.mat->specularPower;
    in.specScale0 = in.mat->specularColorScale;
    in.spec0 = in.mat->specularColor;
    if (m->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
        in.tintMat = static_cast<RE::BSLightingShaderMaterialHairTint*>(m);
        in.tint0 = in.tintMat->tintColor;
    }
    spdlog::info("hair material: {}, glossiness {:.1f}, highlight strength {:.2f}{}; shadows: cast {}, receive {}",
                 in.tintMat ? "hair tint" : "other", in.specPower0, in.specScale0,
                 in.tintMat ? std::format(", tint {:.2f} {:.2f} {:.2f}", in.tint0.red, in.tint0.green, in.tint0.blue) : std::string(),
                 in.cast0, in.recv0);
}

const void* CurrentMaterial(Instance& in) {
    auto* prop = ShaderProp(in);
    return prop ? static_cast<const void*>(prop->material) : nullptr;
}

bool MatLive(Instance& in) {
    if (!in.mat || CurrentMaterial(in) != in.matSeen) return false;
    return !in.tintMat || in.mat->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint;
}

void CaptureExtraLookFromMat(Instance::ExtraLook& el, RE::BSShaderMaterial* m) {
    el.matSeen = m;
    el.mat = nullptr;
    el.tintMat = nullptr;
    el.lookApplied = -1.0f;
    if (!m) return;
    el.mat = static_cast<RE::BSLightingShaderMaterialBase*>(m);
    el.specPower0 = el.mat->specularPower;
    el.specScale0 = el.mat->specularColorScale;
    el.spec0 = el.mat->specularColor;
    if (m->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
        el.tintMat = static_cast<RE::BSLightingShaderMaterialHairTint*>(m);
        el.tint0 = el.tintMat->tintColor;
    }
}

void CollectExtraGeoms(Instance& in, RE::NiAVObject* obj, int depth, std::size_t& added, std::string& firstName) {
    if (!obj || depth > 8) return;
    if (auto* g = obj->AsGeometry()) {
        if (g == in.shape.get()) return;
        for (const auto& existing : in.extraLooks)
            if (existing.shape.get() == g) return;
        if (in.actorID != 0x14) (void)OwnMaterial(g, nullptr);
        auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().shaderProperty.get());
        auto* m = lp ? static_cast<RE::BSShaderMaterial*>(lp->material) : nullptr;
        if (!m) return;
        Instance::ExtraLook el;
        el.shape.reset(g);
        CaptureExtraLookFromMat(el, m);
        if (firstName.empty() && g->name.c_str() && *g->name.c_str()) firstName = g->name.c_str();
        in.extraLooks.push_back(std::move(el));
        ++added;
        return;
    }
    if (auto* node = obj->AsNode())
        for (auto& ch : node->GetChildren()) CollectExtraGeoms(in, ch.get(), depth + 1, added, firstName);
}

void WalkExtraParts(Instance& in, RE::NiAVObject* face, RE::NiAVObject* root, RE::BGSHeadPart* hp, int depth,
                    std::size_t& added, std::string& firstName) {
    if (!hp || depth > 2) return;
    for (auto* x : hp->extraParts) {
        if (!x) continue;
        const char* edid = x->formEditorID.c_str();
        if (edid && *edid) {
            RE::NiAVObject* obj = face ? face->GetObjectByName(x->formEditorID) : nullptr;
            if (!obj && root) obj = root->GetObjectByName(x->formEditorID);
            if (obj) CollectExtraGeoms(in, obj, 0, added, firstName);
        }
        WalkExtraParts(in, face, root, x, depth + 1, added, firstName);
    }
}

struct AppliedNpc {
    hsp::length::NpcStyle style;
    RE::BGSHeadPart* hair = nullptr;
};
std::unordered_map<RE::FormID, AppliedNpc> g_npcEdits;
hsp::length::style_io::Settings g_npcSettings;
bool g_npcFollowersOnly = false;
std::uint32_t g_npcEditsEpoch = UINT32_MAX;

RE::TESNPC* SavedNpcBase(RE::TESNPC* npc) {
    for (unsigned i=0; npc && npc->IsDynamicForm() && i<6; ++i) {
        auto* from = npc->baseTemplateForm ? npc->baseTemplateForm->As<RE::TESNPC>() : nullptr;
        npc = from && from != npc ? from : npc->faceNPC;
    }
    return npc && !npc->IsDynamicForm() && !npc->IsDeleted() && npc->GetFormID() != 7 ? npc : nullptr;
}
bool NpcPermitted(RE::Actor* actor) {
    if (!actor) return false;
    if (!g_npcFollowersOnly && g_npcSettings.bases.empty() && g_npcSettings.offActors.empty()) return true;
    const bool needBase = !g_npcSettings.bases.empty() || g_npcSettings.offActors.contains(actor->GetFormID());
    auto* base = needBase ? SavedNpcBase(actor->GetActorBase()) : nullptr;
    return g_npcSettings.allows(actor->GetFormID(), base ? base->GetFormID() : 0u, g_npcFollowersOnly,
                                g_npcFollowersOnly && actor->IsPlayerTeammate());
}
RE::BGSHeadPart* EditorHair(RE::FormID actor) {
    auto it = g_npcEdits.find(actor);
    return it == g_npcEdits.end() ? nullptr : it->second.hair;
}
hsp::npchair::Choice NpcHairChoice(RE::Actor* actor, RE::TESNPC* npc) {
    if (actor) if (auto* hp = EditorHair(actor->GetFormID())) return {hp};
    return hsp::npchair::For(npc, Cfg().seranaHair);
}

void CaptureExtraLooks(Instance& in, RE::Actor* actor) {
    auto* npc = actor ? actor->GetActorBase() : nullptr;
    if (!npc) return;
    auto* hp = npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair);
    if (actor->GetFormID() != 0x14) {
        if (auto* ovr = NpcHairChoice(actor, npc).part) hp = ovr;
    }
    if (!hp) return;
    auto* face = actor->GetFaceNodeSkinned();
    auto* root = actor->Get3D(false);
    std::size_t added = 0;
    std::string firstName;
    WalkExtraParts(in, face, root, hp, 0, added, firstName);
    if (added)
        spdlog::info("'{}': tracking {} hair extra part(s) for wet look (e.g. '{}')", in.name, added,
                     firstName.empty() ? "?" : firstName);
}

void ApplyExtraLooks(Instance& in, float w) {
    const float vanillaGloss = hsp::render::CommunityShadersLoaded() ? 0.0f : 3.0f;
    const bool coatDark = Cfg().coatPass && (in.actorID == 0x14 || Cfg().npcWetLook) && w > 0.01f;
    const bool cs = hsp::render::CommunityShadersLoaded();
    const float light = coatDark && !cs ? hsp::render::SceneLight(Cfg().shadeLight) : 0.0f;
    for (auto& el : in.extraLooks) {
        if (!el.shape) continue;
        auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(el.shape->GetGeometryRuntimeData().shaderProperty.get());
        auto* m = lp ? static_cast<RE::BSShaderMaterial*>(lp->material) : nullptr;
        if (!lp || !m) continue;
        if (m != el.matSeen || (el.tintMat && m->GetFeature() != RE::BSShaderMaterial::Feature::kHairTint))
            CaptureExtraLookFromMat(el, m);
        if (!el.mat) continue;
        if (w <= 0.0f) {
            if (el.lookApplied > 0.0f) {
                el.mat->specularPower = el.specPower0;
                el.mat->specularColorScale = el.specScale0;
                el.mat->specularColor = el.spec0;
                if (el.tintMat) el.tintMat->tintColor = el.tint0;
            } else {
                el.specPower0 = el.mat->specularPower;
                el.specScale0 = el.mat->specularColorScale;
                el.spec0 = el.mat->specularColor;
                if (el.tintMat) el.tint0 = el.tintMat->tintColor;
            }
            el.lookApplied = 0.0f;
            continue;
        }
        if (el.tintMat && el.lookApplied > 0.0f) {
            const auto& t = el.tintMat->tintColor;
            if (t.red != el.tintWritten.red || t.green != el.tintWritten.green || t.blue != el.tintWritten.blue) {
                el.tint0 = t;
                el.lookApplied = -1.0f;
            }
        }
        if (!std::exchange(el.lookDirty, false) && std::fabs(w - el.lookApplied) < 0.005f &&
            std::fabs(light - el.lightApplied) < 0.03f) continue;
        el.lookApplied = w;
        el.lightApplied = light;
        el.mat->specularPower = el.specPower0 * (1.0f + (Cfg().wetGloss + vanillaGloss) * w);
        el.mat->specularColorScale = el.specScale0 * (1.0f + Cfg().wetShine * w);
        {
            const float k = std::clamp(Cfg().wetCoat, 0.0f, 1.0f) * w;
            el.mat->specularColor = {el.spec0.red + (1.0f - el.spec0.red) * k,
                                     el.spec0.green + (1.0f - el.spec0.green) * k,
                                     el.spec0.blue + (1.0f - el.spec0.blue) * k};
        }
        if (el.tintMat) {
            if (hsp::render::CommunityShadersLoaded()) {
                auto f = [&](float c) { return hs::wet::TintPower(c, w, Cfg().wetDeepen, Cfg().wetDarken); };
                el.tintMat->tintColor = {f(el.tint0.red), f(el.tint0.green), f(el.tint0.blue)};
            } else {
                const float k = hs::wet::TintScaleVanilla(w, Cfg().wetDarkenVanilla);
                el.tintMat->tintColor = {std::max(el.tint0.red, 0.0f) * k,
                                         std::max(el.tint0.green, 0.0f) * k,
                                         std::max(el.tint0.blue, 0.0f) * k};
            }
            if (coatDark) {
                const float ck = 1.0f - std::clamp(Cfg().coatSky, 0.0f, 0.9f) * w;
                auto& tc = el.tintMat->tintColor;
                const float mx = std::max({tc.red, tc.green, tc.blue, 1e-3f});
                const float k = cs ? 1.0f : hs::wet::TintScaleVanilla(w, Cfg().wetDarkenVanilla);
                const float dry = hs::wet::PartLight(tc.red / k, tc.green / k, tc.blue / k, light);
                auto cf = [&](float c) {
                    const float pass = ck * std::pow(std::max(c / mx, 0.05f), 0.6f * w);
                    return c * (cs ? pass : hs::wet::WetFade(k, pass, dry, Cfg().shadeLight));
                };
                tc = {cf(tc.red), cf(tc.green), cf(tc.blue)};
            }
            el.tintWritten = el.tintMat->tintColor;
        }
    }
}

void RestoreExtraLooks(Instance& in) {
    for (auto& el : in.extraLooks) {
        if (!el.shape || !el.mat) continue;
        auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(el.shape->GetGeometryRuntimeData().shaderProperty.get());
        auto* m = lp ? static_cast<RE::BSShaderMaterial*>(lp->material) : nullptr;
        if (!lp || m != el.matSeen) continue;
        el.mat->specularPower = el.specPower0;
        el.mat->specularColorScale = el.specScale0;
        el.mat->specularColor = el.spec0;
        if (el.tintMat && m->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint)
            el.tintMat->tintColor = el.tint0;
    }
    in.extraLooks.clear();
}

constexpr float kShadeMult = 0.9990234375f;
void ApplyShade(RE::BSGeometry* shape, Instance::ShadeKeep& k, float amount) {
    auto* lp = shape ? netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get()) : nullptr;
    using F = RE::BSShaderProperty::EShaderPropertyFlag;
    using F8 = RE::BSShaderProperty::EShaderPropertyFlag8;
    if (!lp || !lp->emissiveColor || lp->flags.all(F::kExternalEmittance)) { k.prop = nullptr; return; }
    if (!(amount > 0.0f)) {
        if (k.prop == lp) {
            *lp->emissiveColor = k.color;
            lp->emissiveMult = k.mult;
            if (!k.own) lp->SetFlags(F8::kOwnEmit, false);
        }
        k.prop = nullptr;
        return;
    }
    if (k.prop != lp) {
        const bool copy = lp->emissiveMult == kShadeMult;
        k.prop = lp;
        k.own = !copy && lp->flags.all(F::kOwnEmit);
        k.color = copy ? RE::NiColor{0.0f, 0.0f, 0.0f} : *lp->emissiveColor;
        k.mult = copy ? 1.0f : lp->emissiveMult;
        static bool logged = false;
        if (!std::exchange(logged, true)) {
            const auto a = hsp::render::ShadeAmbient();
            spdlog::info("hair shade: {:.0f}% of the ambient light ({:.3f} {:.3f} {:.3f}) added to the hair's (own emissive {}, {:.2f} {:.2f} {:.2f} x {:.2f})",
                         amount * 100.0f, a.red, a.green, a.blue, k.own, k.color.red, k.color.green, k.color.blue, k.mult);
        }
    }
    const auto a = hsp::render::ShadeAmbient();
    const float m = k.own ? k.mult : 0.0f;
    *lp->emissiveColor = {(k.color.red * m + a.red * amount) / kShadeMult, (k.color.green * m + a.green * amount) / kShadeMult,
                          (k.color.blue * m + a.blue * amount) / kShadeMult};
    lp->emissiveMult = kShadeMult;
    if (!lp->flags.all(F::kOwnEmit)) lp->SetFlags(F8::kOwnEmit, true);
}
void ApplyShade(Instance& in, float amount) {
    if (amount <= 0.0f && !in.shade.prop) return;
    ApplyShade(in.shape.get(), in.shade, amount);
    for (auto& el : in.extraLooks) ApplyShade(el.shape.get(), el.shade, amount);
}

void ApplyLook(Instance& in, float wet) {
    ApplyShade(in, hsp::render::CommunityShadersLoaded() ? 0.0f : Cfg().shadeLight);

    if (CurrentMaterial(in) != in.matSeen || (in.mat && !MatLive(in))) {
        CaptureLook(in);
        spdlog::info("'{}': the hair got a new material; wet look follows it", in.name);
    }
    const float w = Cfg().wetLook ? std::clamp(wet, 0.0f, 1.0f) : 0.0f;
    if (!in.mat) { ApplyExtraLooks(in, w); return; }
    if (w <= 0.0f) {
        if (in.lookApplied > 0.0f) {
            in.mat->specularPower = in.specPower0;
            in.mat->specularColorScale = in.specScale0;
            in.mat->specularColor = in.spec0;
            if (in.tintMat) in.tintMat->tintColor = in.tint0;
        } else {
            in.specPower0 = in.mat->specularPower;
            in.specScale0 = in.mat->specularColorScale;
            in.spec0 = in.mat->specularColor;
            if (in.tintMat) in.tint0 = in.tintMat->tintColor;
        }
        in.lookApplied = 0.0f;
        ApplyExtraLooks(in, w);
        return;
    }

    if (in.tintMat && in.lookApplied > 0.0f) {
        const auto& t = in.tintMat->tintColor;
        if (t.red != in.tintWritten.red || t.green != in.tintWritten.green || t.blue != in.tintWritten.blue) {
            in.tint0 = t;
            in.lookApplied = -1.0f;
        }
    }
    if (!std::exchange(in.lookDirty, false) && std::fabs(w - in.lookApplied) < 0.005f) { ApplyExtraLooks(in, w); return; }
    in.lookApplied = w;

    const float vanillaGloss = hsp::render::CommunityShadersLoaded() ? 0.0f : 3.0f;
    in.mat->specularPower = in.specPower0 * (1.0f + (Cfg().wetGloss + vanillaGloss) * w);
    in.mat->specularColorScale = in.specScale0 * (1.0f + Cfg().wetShine * w);
    {
        const float k = std::clamp(Cfg().wetCoat, 0.0f, 1.0f) * w;
        in.mat->specularColor = {in.spec0.red + (1.0f - in.spec0.red) * k, in.spec0.green + (1.0f - in.spec0.green) * k,
                                 in.spec0.blue + (1.0f - in.spec0.blue) * k};
    }
    if (in.tintMat) {
        if (hsp::render::CommunityShadersLoaded()) {
            auto f = [&](float c) { return hs::wet::TintPower(c, w, Cfg().wetDeepen, Cfg().wetDarken); };
            in.tintMat->tintColor = {f(in.tint0.red), f(in.tint0.green), f(in.tint0.blue)};
        } else {
            const float k = hs::wet::TintScaleVanilla(w, Cfg().wetDarkenVanilla);
            in.tintMat->tintColor = {std::max(in.tint0.red, 0.0f) * k, std::max(in.tint0.green, 0.0f) * k, std::max(in.tint0.blue, 0.0f) * k};
        }
        in.tintWritten = in.tintMat->tintColor;
    }
    ApplyExtraLooks(in, w);
}

float CharStyle(RE::FormID actor, hsp::length::Kind k) {
    if (actor == 0x14) return hsp::length::For(actor, k);
    const auto edit = g_npcEdits.find(actor);
    if (edit != g_npcEdits.end()) return edit->second.style.values[static_cast<std::size_t>(k)];
    return hsp::length::OwnOr(actor, k, 0.0f);
}

void ApplyShadows(Instance& in) {
    auto* prop = ShaderProp(in);
    if (!prop) return;
    const int c = Cfg().castShadows ? 1 : 0, r = Cfg().receiveShadows ? 1 : 0;
    if (c != in.castApplied) { prop->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kCastShadows, in.cast0 && c); in.castApplied = c; }
    if (r != in.recvApplied) { prop->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kReceiveShadows, in.recv0 && r); in.recvApplied = r; }
}

void RestoreLook(Instance& in) {
    ApplyShade(in, 0.0f);
    if (MatLive(in)) {
        in.mat->specularPower = in.specPower0;
        in.mat->specularColorScale = in.specScale0;
        in.mat->specularColor = in.spec0;
        if (in.tintMat) in.tintMat->tintColor = in.tint0;
    }
    if (auto* prop = ShaderProp(in); prop && (in.castApplied >= 0 || in.recvApplied >= 0)) {
        prop->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kCastShadows, in.cast0);
        prop->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kReceiveShadows, in.recv0);
    }
    RestoreExtraLooks(in);
}

ID3D11DeviceContext* D3DContext(ID3D11Device** dev = nullptr) {
    auto* r = RE::BSGraphics::Renderer::GetSingleton();
    if (!r) return nullptr;
    if (dev) *dev = reinterpret_cast<ID3D11Device*>(r->GetRuntimeData().forwarder);
    return reinterpret_cast<ID3D11DeviceContext*>(r->GetRuntimeData().context);
}

void BuildCoatMesh(Instance& in);
void ForgetPartitionBuffers(Instance& in);

bool ReadbackBack(Instance& in, ID3D11Buffer* vb) {
    if (D3DThreadHere()) return true;
    for (const auto& [b, r] : in.rbReqs)
        if (b == vb) return r->state.load(std::memory_order_acquire) != 0;
    in.rbReqs.emplace_back(vb, hsp::tangpu::RequestReadback(vb));
    return false;
}

bool TakeReadback(Instance& in, ID3D11Buffer* vb, std::vector<std::uint8_t>& out, std::string& why) {
    for (auto it = in.rbReqs.begin(); it != in.rbReqs.end(); ++it) {
        if (it->first != vb) continue;
        const auto r = std::move(it->second);
        in.rbReqs.erase(it);
        const int st = r->state.load(std::memory_order_acquire);
        if (st == 1) { out = std::move(r->bytes); return true; }
        why = st == 2 ? r->why : std::string("not read yet");
        return false;
    }
    why = "never asked for";
    return false;
}

bool SetupPartitionBuffers(Instance& in) {
    ForgetPartitionBuffers(in);
    in.vcTried = true;
    in.vcBufs.clear();
    std::vector<std::shared_ptr<VCBuf>> fresh;
    bool waiting = false;
    auto fail = [&](const std::string& why) {
        spdlog::info("vertex buffer copy off for '{}' (no clearcoat mesh, no live tangents): {}", in.name, why);
        for (auto& f : fresh)
            if (f->swapped && f->target) { f->target->Release(); f->target = nullptr; }
        in.vcBufs.clear();
        in.rbReqs.clear();
        return true;
    };
    if (!in.shape) return fail("no shape");
    auto& geom = in.shape->GetGeometryRuntimeData();

    auto* skin = geom.skinInstance.get();
    auto* part = skin ? skin->skinPartition.get() : nullptr;
    if (!part || part->numPartitions == 0) return fail("no skin partition");
    ID3D11Device* dev = nullptr;
    auto* ctx = D3DContext(&dev);
    if (!ctx || !dev) return fail("no D3D11 device");
    const std::uint32_t nv = in.sim.vertexCount();
    const std::uint32_t shapeVerts = in.shape->GetTrishapeRuntimeData().vertexCount;
    auto addOwner = [](VCBuf& b, RE::BSGraphics::TriShape* rd) {
        if (std::find(b.owners.begin(), b.owners.end(), rd) == b.owners.end()) b.owners.push_back(rd);
    };
    for (std::uint32_t pi = 0; pi < part->numPartitions; ++pi) {
        auto& pt = part->partitions[pi];
        auto* rd = pt.buffData;
        if (!rd || !rd->vertexBuffer) return fail(std::format("partition {} has no vertex buffer", pi));
        auto* vb = reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer);
        bool known = false;
        for (auto& sp : in.vcBufs)
            if (sp->orig == vb || sp->target == vb) { addOwner(*sp, rd); known = true; break; }
        if (known) continue;

        vb->AddRef();
        const ULONG d3dRefs = vb->Release();
        const std::uint32_t triRefs = rd->refCount, partRefs = part->GetRefCount();
        std::shared_ptr<VCBuf> shared;
        for (auto& [key, wp] : g_partBufs) {
            auto sp = wp.lock();
            if (sp && (key == vb || sp->target == vb)) { shared = std::move(sp); break; }
        }

        if (!shared && !ReadbackBack(in, vb)) { waiting = true; continue; }
        spdlog::info("'{}' ({:08X}): partition {} vertex buffer {} (D3D refs {}, TriShape refs {}, NiSkinPartition {} refs {}){}",
                     in.name, in.actorID, pi, static_cast<const void*>(shared ? shared->game : vb), d3dRefs, triRefs,
                     static_cast<const void*>(part), partRefs,
                     shared ? std::format(", already used by {} live hair(s) of ours: shared copy", shared->users.size()) : std::string());
        if (shared) {
            addOwner(*shared, rd);
            in.vcBufs.push_back(std::move(shared));
            continue;
        }
        RE::BSGraphics::VertexDesc vd = rd->vertexDesc;
        if (!vd.HasFlag(RE::BSGraphics::Vertex::VF_COLORS) && !vd.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT))
            return fail("the mesh has neither vertex colours nor tangents");
        D3D11_BUFFER_DESC bd{};
        vb->GetDesc(&bd);

        auto sptr = std::make_shared<VCBuf>();
        VCBuf& vbuf = *sptr;
        vbuf.game = vb;
        std::uint32_t count = 0;
        if (shapeVerts && bd.ByteWidth % shapeVerts == 0 && bd.ByteWidth / shapeVerts >= 8) count = shapeVerts;
        else if (bd.ByteWidth % nv == 0 && bd.ByteWidth / nv >= 8) count = nv;
        else if (pt.vertices && bd.ByteWidth % pt.vertices == 0 && pt.vertexMap) {
            count = pt.vertices;
            vbuf.map.assign(pt.vertexMap, pt.vertexMap + pt.vertices);
        } else return fail(std::format("partition {} buffer of {} bytes fits neither {} nor {} vertices", pi, bd.ByteWidth, nv, pt.vertices));
        const std::uint32_t stride = bd.ByteWidth / count, full = vd.GetSize(), off = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_COLOR);
        std::uint32_t colorOff = off;
        const std::uint32_t uvOffRaw = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
        std::uint32_t uvOff = uvOffRaw;

        const std::uint32_t nOffRaw = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_NORMAL);
        const std::uint32_t tOffRaw = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_BINORMAL);
        std::uint32_t nOff = nOffRaw, tOff = tOffRaw;
        if (stride != full) {
            const std::uint32_t pos = full > stride ? full - stride : 0;
            if (stride > full || off < pos) return fail(std::format("vertex size {} vs format {} (colour at {})", stride, full, off));
            colorOff = off - pos;
            uvOff = uvOffRaw >= pos ? uvOffRaw - pos : 0;
            nOff = nOffRaw >= pos ? nOffRaw - pos : 0;
            tOff = tOffRaw >= pos ? tOffRaw - pos : 0;
        }
        vbuf.uvOff = uvOff;
        const bool hasColour = vd.HasFlag(RE::BSGraphics::Vertex::VF_COLORS) && colorOff + 4 <= stride;
        const bool hasNbt = vd.HasFlag(RE::BSGraphics::Vertex::VF_NORMAL) && vd.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT) &&
                            tOff == nOff + 4 && nOff + 8 <= stride;
        if (D3DThreadHere()) {
            D3D11_BUFFER_DESC sd = bd;
            sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0;
            ID3D11Buffer* staging = nullptr;
            if (FAILED(dev->CreateBuffer(&sd, nullptr, &staging)) || !staging) return fail("could not create a staging buffer");
            ctx->CopyResource(staging, vb);
            D3D11_MAPPED_SUBRESOURCE ms{};
            if (FAILED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &ms))) { staging->Release(); return fail("could not read the vertex buffer"); }
            vbuf.data.assign(static_cast<const std::uint8_t*>(ms.pData), static_cast<const std::uint8_t*>(ms.pData) + bd.ByteWidth);
            ctx->Unmap(staging, 0);
            staging->Release();
        } else {
            std::string why;
            if (!TakeReadback(in, vb, vbuf.data, why)) return fail("render hook readback: " + why);
            if (vbuf.data.size() != bd.ByteWidth) return fail(std::format("render hook readback: {} bytes, the buffer has {}", vbuf.data.size(), bd.ByteWidth));
        }

        std::uint32_t white = 0;
        if (hasColour)
            for (std::uint32_t v = 0; v < count; ++v) {
                const std::uint8_t* c = &vbuf.data[std::size_t(v) * stride + colorOff];
                if (c[0] == 255 && c[1] == 255 && c[2] == 255) ++white;
            }
        vbuf.colourOk = hasColour && white >= count - count / 100;
        std::uint32_t unitN = 0, checked = 0;
        if (hasNbt)
            for (std::uint32_t v = 0; v < count; ++v) {
                if ((vbuf.map.empty() ? v : vbuf.map[v]) >= nv) continue;
                const std::uint8_t* q = &vbuf.data[std::size_t(v) * stride + nOff];
                auto d = [](std::uint8_t b) { return float(b) / 127.5f - 1.0f; };
                const hs::V3 n{d(q[0]), d(q[1]), d(q[2])}, t{d(q[4]), d(q[5]), d(q[6])};
                ++checked;
                if (std::fabs(hs::len(n) - 1.0f) < 0.05f && std::fabs(hs::len(t) - 1.0f) < 0.05f && std::fabs(hs::dot(n, t)) < 0.2f) ++unitN;
            }
        vbuf.nbtOk = hasNbt && checked > 0 && unitN >= checked - checked / 100;
        if (!vbuf.colourOk && !vbuf.nbtOk)
            return fail(std::format("neither the colour bytes ({} of {} white at {} of {}) nor the normals ({} of {} unit at {}) are where the "
                                    "vertex format says", white, count, colorOff, stride, unitN, checked, nOff));
        if (vbuf.nbtOk) {
            vbuf.nbtOff = nOff;
            vbuf.rest8.resize(std::size_t(count) * 8);
            for (std::uint32_t v = 0; v < count; ++v) std::memcpy(&vbuf.rest8[std::size_t(v) * 8], &vbuf.data[std::size_t(v) * stride + nOff], 8);
        }
        vbuf.stride = stride;
        vbuf.colorOff = colorOff;
        vbuf.count = count;
        vbuf.owners.push_back(rd);
        if (bd.Usage == D3D11_USAGE_DEFAULT) {
            vbuf.target = vb;
        } else {
            D3D11_BUFFER_DESC od = bd;
            od.Usage = D3D11_USAGE_DEFAULT; od.CPUAccessFlags = 0;
            D3D11_SUBRESOURCE_DATA init{vbuf.data.data(), 0, 0};
            if (FAILED(dev->CreateBuffer(&od, &init, &vbuf.target)) || !vbuf.target) return fail("could not create an updatable copy");
            vbuf.orig = vb;
            vbuf.swapped = true;
        }
        spdlog::info("  buffer: {} vertices{}, {} bytes each, colour at {}{}, normal/tangent at {}{}, usage {}{}", count,
                     vbuf.map.empty() ? " (whole shape)" : " (partition)", stride, colorOff, vbuf.colourOk ? "" : " (not white)",
                     nOff, vbuf.nbtOk ? "" : std::format(" (not unit: {} of {})", unitN, checked), int(bd.Usage),
                     vbuf.swapped ? ", updatable copy" : "");
        fresh.push_back(sptr);
        in.vcBufs.push_back(std::move(sptr));
    }
    if (waiting) {
        for (auto& f : fresh)
            if (f->swapped && f->target) { f->target->Release(); f->target = nullptr; }
        in.vcBufs.clear();
        in.vcTried = false;
        return false;
    }
    in.rbReqs.clear();

    for (auto& f : fresh) {
        if (f->swapped)
            for (auto* rd : f->owners) rd->vertexBuffer = reinterpret_cast<REX::W32::ID3D11Buffer*>(f->target);

        if (f->game) { f->game->AddRef(); f->gameRef = true; }
        g_partBufs[f->game] = f;
    }
    for (auto& sp : in.vcBufs) sp->users.push_back(&in);
    in.vcOk = !in.vcBufs.empty();
    if (in.vcOk) spdlog::info("vertex buffer copy on for '{}': {} buffer(s), {} shared with another hair of ours", in.name,
                              in.vcBufs.size(), in.vcBufs.size() - fresh.size());
    if (in.vcOk && in.actorID == 0x14) BuildCoatMesh(in);
    return true;
}

void BuildCoatMesh(Instance& in) {
    if (in.vcBufs.empty() || !in.vcBufs[0]->map.empty()) { spdlog::info("clearcoat off: the hair's vertices are split over partition buffers"); return; }
    const auto& vb = *in.vcBufs[0];
    const auto& L = in.sim.layout();
    hsp::render::CoatMesh m;
    m.strands = L.strands;
    m.points = L.points;
    const std::uint32_t nv = L.strands * L.points * 2;
    if (vb.count < nv || vb.uvOff + 4 > vb.stride) { spdlog::info("clearcoat off: vertex layout does not match ({} vs {})", vb.count, nv); return; }
    m.uv.resize(std::size_t(nv) * 2);
    for (std::uint32_t v = 0; v < nv; ++v) {
        std::uint16_t h[2];
        std::memcpy(h, &vb.data[std::size_t(v) * vb.stride + vb.uvOff], 4);
        m.uv[v * 2] = HalfToFloat(h[0]);
        m.uv[v * 2 + 1] = HalfToFloat(h[1]);
    }
    const auto& sk = in.sim.pointSkin();
    m.boneIdx.resize(sk.size() * 4);
    m.weights.resize(sk.size() * 4);
    for (std::size_t i = 0; i < sk.size(); ++i)
        for (int k = 0; k < 4; ++k) { m.boneIdx[i * 4 + k] = sk[i].bone[k]; m.weights[i * 4 + k] = sk[i].w[k]; }
    if (MatLive(in) && in.mat->diffuseTexture && in.mat->diffuseTexture->rendererTexture)
        m.diffuse = in.mat->diffuseTexture->rendererTexture->resourceView;
    if (auto* ap = in.shape->GetGeometryRuntimeData().alphaProperty.get()) m.alphaRef = float(ap->alphaThreshold) / 255.0f;
    if (in.tintMat && (in.tint0.red + in.tint0.green + in.tint0.blue) > 0.01f) { m.hue[0] = in.tint0.red; m.hue[1] = in.tint0.green; m.hue[2] = in.tint0.blue; }
    if (!m.diffuse) { spdlog::info("clearcoat off: the hair's texture is not loaded"); return; }
    hsp::render::SetCoatMesh(m, reinterpret_cast<std::uintptr_t>(in.shape.get()));
    in.coatMeshSet = true;
}

void WriteWetColours(Instance& in, float w) {
    auto* ctx = D3DContext();
    if (!ctx || !D3DThreadHere()) return;
    const auto& L = in.sim.layout();
    const std::uint32_t per = L.points * 2;
    const float dark = 0.35f * std::clamp(w, 0.0f, 1.0f);
    for (auto& sp : in.vcBufs) {
        auto& vbuf = *sp;
        if (!vbuf.colourOk) continue;
        for (std::uint32_t v = 0; v < vbuf.count; ++v) {
            const std::uint32_t shapeV = vbuf.map.empty() ? v : vbuf.map[v];
            const std::uint32_t s = shapeV / per;
            const float patch = s < L.strands ? in.sim.strandPatch(s) : 0.7f;
            const std::uint8_t c = std::uint8_t(std::lround(255.0f * (1.0f - dark * patch)));
            std::uint8_t* p = &vbuf.data[std::size_t(v) * vbuf.stride + vbuf.colorOff];
            p[0] = p[1] = p[2] = c;
        }
        ctx->UpdateSubresource(vbuf.target, 0, nullptr, vbuf.data.data(), 0, 0);
    }
}

void TickWetColours(Instance& in, float wet) {
    if (in.wispMode || !in.shape) return;
    if (in.vcOk && in.vcApplied > 0) { WriteWetColours(in, 0.0f); in.vcApplied = 0; }

    if (!in.vcTried && !in.partSetupPending && Cfg().coatPass && wet > 0.01f) SetupPartitionBuffers(in);

    if (in.vcOk && !in.partSetupPending && !in.coatMeshSet && in.actorID == 0x14 && Cfg().coatPass && wet > 0.01f && in.coatTries < 12 &&
        g_frame - in.coatTryFrame >= 15) {
        in.coatTryFrame = g_frame;
        ++in.coatTries;
        BuildCoatMesh(in);
    }
}

const hs::ViewInput* ViewFor(Instance& in);
void QueueTangents(Instance& in) {
    auto& vb = *in.vcBufs[0];
    if (!vb.target) return;
    if (!vb.q) {
        vb.q = hsp::tangpu::Open(vb.target);
        vb.qp.store(vb.q.get(), std::memory_order_release);
    }
    hs::takeDirty(in.tanDirty, in.tanTurn++, in.tanCadence.bands(), in.tanNow);
    const auto st = vb.q->publish(vb.data.data(), vb.stride, vb.count, in.sim.layout().points * 2, in.tanNow.data(),
                                  std::uint32_t(in.tanNow.size()), 16);
    if (!st.runs) return;
    hsp::tangpu::NotePath(true, ::GetCurrentThreadId(), g_renderTid.load());
    in.tanQueued = true;
    in.tanKB += double(st.bytes) / 1024.0;
    ++in.tanUploads;
    in.tanBoxes += st.runs;
    in.tanMerged += st.merged ? 1u : 0u;
}

void LogQueuedTangents(const Instance& in, const std::string& who) {
    spdlog::info("{}: live tangents: {:.0f} KB queued per frame for the render hook in {:.1f} boxes ({} frames queued since the last line, "
                 "{} of them merged into the next one: the hook had not taken them yet)",
                 who, in.tanKB / in.tanUploads, double(in.tanBoxes) / in.tanUploads, in.tanUploads, in.tanMerged);
}

void UploadTangents(Instance& in) {
    if (in.tanDirty.empty() || in.vcBufs.size() != 1) return;
    if (in.tanWriting) in.tanCadence.submitted();
    if (!D3DThreadHere()) { QueueTangents(in); return; }
    auto* ctx = D3DContext();
    if (!ctx) return;
    auto& vb = *in.vcBufs[0];
    if (auto* q = vb.qp.load(std::memory_order_acquire)) hsp::tangpu::Drain(*q);
    static std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
    hs::takeDirty(in.tanDirty, in.tanTurn++, in.tanCadence.bands(), in.tanNow);
    hs::dirtyRuns(in.tanNow.data(), std::uint32_t(in.tanNow.size()), 16, runs);
    if (runs.empty() || !vb.target) return;
    hsp::tangpu::NotePath(false, ::GetCurrentThreadId(), g_renderTid.load());
    const std::uint32_t per = in.sim.layout().points * 2;
    for (const auto& [a, b] : runs) {
        const std::uint32_t v0 = a * per, v1 = std::min(b * per, vb.count);
        if (v1 <= v0) continue;
        const D3D11_BOX box{v0 * vb.stride, 0, 0, v1 * vb.stride, 1, 1};
        ctx->UpdateSubresource(vb.target, 0, &box, vb.data.data() + std::size_t(v0) * vb.stride, 0, 0);
        in.tanKB += double(v1 - v0) * vb.stride / 1024.0;
    }
    ++in.tanUploads;
    in.tanBoxes += std::uint32_t(runs.size());
}

bool TangentTarget(Instance& in, hs::TangentOut& to) {
    if (!Cfg().liveTangents || !in.tanReady || in.vcBufs.size() != 1) return false;
    auto& vb = *in.vcBufs[0];
    if (vb.writer != &in || vb.data.size() < std::size_t(in.sim.vertexCount()) * vb.stride) return false;
    to = {vb.data.data() + vb.nbtOff, vb.stride, in.tanDirty.data()};

    to.ownSide = hsp::render::OwnSideNormals(Cfg().shadingNormals);
    static std::atomic<int> logged{-1};
    if (logged.exchange(to.ownSide ? 1 : 0) != (to.ownSide ? 1 : 0))
        spdlog::info("live tangents: normals {} (iShadingNormals {}, Community Shaders {})",
                     to.ownSide ? "from each strand's own side (lit like the cards and the hairline next to it)"
                                : "turned to the camera with the strand (Community Shaders' hair shading)",
                     Cfg().shadingNormals, hsp::render::CommunityShadersLoaded() ? "loaded" : "not loaded");
    auto& rot = in.tanCadence;
    const int freq = in.actorID != 0x14 || in.split || in.sim.hasHelmetFit() || in.sim.hasHelmetShell() || g_fallbackRaceMenu
        ? 1 : Cfg().tangentInterval;
    const auto* view = freq > 1 ? ViewFor(in) : nullptr;
    const auto head = in.sim.headBone();
    rot.prepare(freq, in.sim.layout().strands, in.sim.layout().points, head < in.mats.size() ? &in.mats[head] : nullptr,
                view ? &view->cam : nullptr, !in.tanWriting, to.ownSide);
    rot.checkReset(in.sim.stats().resets);
    to.cadence = rot.interval > 1 ? &rot : nullptr;
    in.tanWriting = true;
    return true;
}

const hs::ViewInput* ViewFor(Instance& in) {
    const auto& c = Cfg();
    if (!(c.faceCamera > 0.0f) && !(c.minPixelWidth > 0.0f)) return nullptr;
    if (in.mats.empty()) return nullptr;
    static std::uint32_t frame = ~0u;
    static hs::ViewInput base;
    static bool ok = false;
    if (frame != g_frame) {
        frame = g_frame;
        ok = false;
        if (auto* cam = RE::Main::WorldRootCamera()) {
            const auto& t = cam->world.translate;
            float f = hsp::render::RenderFocalPx();
            if (!(f > 0.0f)) {
                const float top = cam->GetRuntimeData2().viewFrustum.fTop;
                f = (top > 0.05f && top < 5.0f) ? 540.0f / top : 1048.0f;
            }
            base.cam = {t.x, t.y, t.z};
            base.focalPx = f;
            ok = hs::finite(base.cam) && f > 1.0f;
        }
    }
    if (!ok) return nullptr;
    static hs::ViewInput v;
    v = base;
    v.mats = &in.mats;
    v.faceCamera = c.faceCamera;
    v.minPixelWidth = c.minPixelWidth;
    return &v;
}

void StopTangents(Instance& in) {
    if (!in.tanWriting) return;
    in.tanWriting = false;
    in.heldPose.clear();
    in.heldExtra.clear();
    in.aheadPrev.clear();
    if (in.vcBufs.size() != 1 || in.tanDirty.empty()) return;
    auto& vb = *in.vcBufs[0];
    hs::TangentOut to{vb.data.data() + vb.nbtOff, vb.stride, in.tanDirty.data()};
    float* dynp = nullptr;
    if (in.shape) {
        auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= in.sim.vertexCount() * 16u) dynp = static_cast<float*>(dyn.dynamicData);
        in.sim.writeTangentRest(dynp, &to);
    } else {
        in.sim.writeTangentRest(nullptr, &to);
    }
    UploadTangents(in);
    spdlog::info("'{}': live tangents stopped: the original tangent bytes{} are back{}", in.name, dynp ? " and w" : "",
                 D3DThreadHere() ? "" : " (the bytes go up at the next render hook)");
}

void PickWriter(VCBuf& b) {
    Instance* best = nullptr;
    for (auto* u : b.users)
        if (u->tanReady && (!best || (u->actorID == 0x14 && best->actorID != 0x14))) best = u;

    if (b.users.size() > 1) best = nullptr;
    Instance* old = b.writer;
    b.writer = best;
    if (old && old != best) StopTangents(*old);
    for (auto* u : b.users)
        if (u != best && u->tanReady && !u->tanSharedLogged) {
            u->tanSharedLogged = true;
            spdlog::info("'{}' ({:08X}): shared buffer: tangents off ({} writes the live tangents of buffer {})", u->name, u->actorID,
                         best ? std::format("'{}' ({:08X})", best->name, best->actorID) : std::string("nobody"), static_cast<const void*>(b.game));
        }
}

void DropPartitionUser(Instance& in) {
    for (auto& sp : in.vcBufs) {
        if (!sp) continue;
        sp->users.erase(std::remove(sp->users.begin(), sp->users.end(), &in), sp->users.end());
        if (sp->writer == &in) sp->writer = nullptr;
    }
}

void ForgetPartitionBuffers(Instance& in) {
    for (auto& sp : in.vcBufs) {
        if (!sp) continue;
        auto& u = sp->users;
        u.erase(std::remove(u.begin(), u.end(), &in), u.end());
        if (sp->writer == &in) {
            sp->writer = nullptr;
            PickWriter(*sp);
        }
        if (u.empty()) {
            if (sp->q) hs::tanq::Close(*sp->q);
            if (sp->swapped && sp->target) {
                for (auto* rd : sp->owners)
                    if (rd && rd->vertexBuffer == reinterpret_cast<REX::W32::ID3D11Buffer*>(sp->target))
                        rd->vertexBuffer = reinterpret_cast<REX::W32::ID3D11Buffer*>(sp->orig);
                sp->target->Release();
                sp->target = nullptr;
            }
            if (auto it = g_partBufs.find(sp->game); it != g_partBufs.end() && it->second.lock() == sp) g_partBufs.erase(it);
            if (sp->gameRef && sp->game) {
                sp->game->Release();
                sp->gameRef = false;
            }
        }
    }
    in.vcBufs.clear();
    in.vcOk = false;
    in.tanReady = false;
}

void SetupTangents(Instance& in) {
    in.tanReady = false;
    if (in.wispMode || !in.vcOk) return;
    const std::uint32_t nv = in.sim.vertexCount();
    std::string why;
    if (in.vcBufs.size() != 1 || !in.vcBufs[0]->map.empty()) why = "the hair's vertices are split over partition buffers";
    else if (!in.vcBufs[0]->nbtOk) why = "the normal/tangent bytes are not where the vertex format says";
    else if (in.vcBufs[0]->count < nv || in.vcBufs[0]->rest8.size() < std::size_t(nv) * 8) why = "the buffer has fewer vertices than the strands";
    else if (in.tanRestW.size() != nv) why = "no original w";
    else if (!in.sim.setTangentRest(in.vcBufs[0]->rest8.data(), in.tanRestW.data(), nv, why)) {}
    if (!why.empty()) { spdlog::info("'{}': live tangents off: {}", in.name, why); return; }
    in.tanDirty.assign(in.sim.layout().strands, 0);
    in.tanReady = true;
    in.tanSharedLogged = false;
    auto& vb = *in.vcBufs[0];
    PickWriter(vb);
    spdlog::info("'{}': live tangents ready: {} strand vertices, handedness +1 on {}, {} degenerate rest points; {} ({})", in.name, nv,
                 in.sim.tangentPositiveHanded(), in.sim.tangentRestDegenerate(),
                 vb.writer == &in ? "this hair writes them" : "another hair writes this buffer", Cfg().liveTangents ? "on" : "off in the settings");
}

void EnsurePartitionSetup(Instance& in) {
    if (!in.partSetupPending) return;
    if (in.wispMode || !in.shape) { in.partSetupPending = false; return; }
    const DWORD r = g_renderTid.load();
    if (r == 0 && !NoRenderHook()) return;
    if (r != 0) {
        if (!in.partOffLogged) {
            in.partOffLogged = true;
            spdlog::info("'{}': the world renders on thread {}, the hair updates on {}: the vertex buffer is read back at the render hook, "
                         "live tangents upload from there", in.name, r, ::GetCurrentThreadId());
        }
        if (!SetupPartitionBuffers(in)) return;
        SetupTangents(in);
        in.partSetupPending = false;
        return;
    }
    in.partSetupPending = false;
    SetupPartitionBuffers(in);
    SetupTangents(in);
}

void ReleasePartitionBuffers(Instance& in) {
    StopTangents(in);
    if (in.vcOk && in.vcApplied > 0) WriteWetColours(in, 0.0f);
    ForgetPartitionBuffers(in);
    in.rbReqs.clear();
}

RE::NiPoint3 HeadPoint(RE::Actor* a, RE::NiAVObject* head);

constexpr float kDripLife = 1.45f;
constexpr std::size_t kDripMaxLive = 48;
constexpr float kDripBurst = 1.5f;
std::vector<hs::DripRelease> g_dripLive;

float DripGap(const hs::Capsule& c, const hs::V3& p) {
    const hs::V3 ab = c.b - c.a;
    const float l2 = hs::dot(ab, ab);
    const float t = l2 > 1e-8f ? std::clamp(hs::dot(p - c.a, ab) / l2, 0.0f, 1.0f) : 0.0f;
    return hs::len(p - (c.a + ab * t)) - c.r;
}

void TickDrips(Instance& in, RE::Actor* actor, float dt, float wet, bool player, const std::vector<hs::Capsule>* cols, float waterZ) {
    const auto now = std::chrono::steady_clock::now();

    if (Cfg().logEverySeconds > 0 && now - in.dripLogAt > std::chrono::seconds(Cfg().logEverySeconds)) {
        if (in.dripLogAt.time_since_epoch().count() != 0 && (in.dripN || in.dripNoTip || in.dripCapped))
            spdlog::info("'{}' ({:08X}): drips, last {:.0f} s: {} spawned, {} from added-length tips, {} from main strand "
                         "tips; {} left, {} right, {} centre; mean {:.1f} units below the head bone; not spawned: {} no "
                         "hanging tip found, {} at the cap of {} live drops; wet {:.0f}%, {:.1f} drops/s now, burst {:.1f} s left, gaps {:.1f} to {:.1f} ms",
                         in.name, in.actorID, std::chrono::duration<double>(now - in.dripLogAt).count(), in.dripN, in.dripExt, in.dripMain,
                         in.dripLeft, in.dripRight, in.dripN - in.dripLeft - in.dripRight,
                         in.dripN ? in.dripBelowSum / float(in.dripN) : 0.0f, in.dripNoTip, in.dripCapped, kDripMaxLive,
                         wet * 100.0f, in.dripRateNow, in.dripBurst, in.shortestGap, in.longestGap);
        in.shortestGap = in.longestGap = 0.0f;
        in.dripN = in.dripExt = in.dripMain = in.dripLeft = in.dripRight = in.dripNoTip = in.dripCapped = 0;
        in.dripBelowSum = 0;
        in.dripLogAt = now;
    }
    const bool under = in.sim.stats().underwater > 0.02f;
    bool off = !Cfg().drips || Cfg().dripRate <= 0 || wet <= 0.12f || under || in.wispMode || !actor || !in.shape ||
               in.shape->GetAppCulled() || in.shape->GetFlags().any(RE::NiAVObject::Flag::kHidden) ||
               hsp::helmet::HairShapeHidden(in.shape.get());
    if (!off && player)
        if (auto* pc = RE::PlayerCamera::GetSingleton(); pc && pc->IsInFirstPerson()) off = true;
    auto* cell = off ? nullptr : actor->GetParentCell();
    if (off || !cell) {
        in.dripUnder = under;
        in.dripBurst = 0.0f;
        in.drip.reset();
        in.lastDrop = {};
        in.dripRateNow = 0;
        in.dripPosSet = false;
        return;
    }
    const float d = std::clamp(std::isfinite(dt) ? dt : 0.0f, 0.0f, 0.1f);
    const float w = std::clamp((wet - 0.12f) / 0.88f, 0.0f, 1.0f);
    if (in.dripUnder) {
        in.dripUnder = false;
        in.dripBurst = kDripBurst * w;
    }
    float rate = Cfg().dripRate * std::pow(w, 1.8f);
    if (in.dripBurst > 0.0f) {
        rate *= 1.0f + 0.40f * (in.dripBurst / kDripBurst);
        in.dripBurst = std::max(0.0f, in.dripBurst - d);
    }
    in.dripRateNow = rate;

    const RE::NiPoint3 ap = actor->GetPosition();
    hs::V3 move{};
    if (in.dripPosSet) move = hs::V3{ap.x - in.dripPos.x, ap.y - in.dripPos.y, ap.z - in.dripPos.z};
    if (!(hs::len(move) < 40.0f)) move = hs::V3{};
    in.dripPos = ap;
    in.dripPosSet = true;
    if (!(d > 0.0f && rate > 0.0f)) return;

    if (!in.dripSeeded) {
        in.dripSeeded = true;
        in.dripSeed = (std::uint64_t(actor->GetFormID()) << 32) ^ std::uint64_t(now.time_since_epoch().count()) ^ 0x9E3779B97F4A7C15ull;
    }
    auto rnd = [&]() -> std::uint32_t {
        in.dripSeed = in.dripSeed * 6364136223846793005ull + 1442695040888963407ull;
        return std::uint32_t(in.dripSeed >> 33);
    };
    auto rnd01 = [&]() { return float(rnd() & 0xFFFFFFu) / float(0x1000000); };
    const float setting = Cfg().dripRate;
    const auto allowed = [&](int side) {
        for (auto it = g_dripLive.rbegin(); it != g_dripLive.rend(); ++it) {
            if (now - it->when >= std::chrono::milliseconds(160)) break;
            if (!it->allows(now, g_frame, in.actorID, setting, side)) return false;
        }
        return true;
    };
    if (!in.drip.tick(d, rate, g_frame, now, rnd01, allowed(0))) return;
    std::erase_if(g_dripLive, [&](const auto& drop) {
        return std::chrono::duration<float>(now - drop.when).count() >= kDripLife;
    });
    if (g_dripLive.size() >= kDripMaxLive) { ++in.dripCapped; return; }
    const auto& L = in.sim.layout();
    const std::uint32_t S = L.strands, P = L.points;
    if (S == 0 || P < 3) return;
    const std::uint32_t nExt = in.ext ? hsp::ext::TipCount(*in.ext) : 0;
    const auto head = in.sim.headBone();
    if (head >= in.bones.size() || !in.bones[head] || head >= in.skinToBone.size()) return;
    const RE::NiPoint3 hp = HeadPoint(actor, in.bones[head].get());
    const auto& rot = in.bones[head]->world.rotate;
    const hs::V3 right{rot.entry[0][0], rot.entry[1][0], rot.entry[2][0]};
    const hs::V3 skull{hp.x, hp.y, hp.z + 5.0f};
    const auto& skin = in.sim.pointSkin();
    auto worldPoint = [&](std::size_t row, hs::V3& c) {
        hs::M34 m = hs::M34::zero();
        float total = 0.0f;
        if (row < skin.size()) {
            const auto& sk = skin[row];
            for (int k = 0; k < 4; ++k) {
                if (!(sk.w[k] > 0.0f)) continue;
                const auto b = sk.bone[k];
                if (b >= in.bones.size() || !in.bones[b] || b >= in.skinToBone.size()) return false;
                m.addScaled(ToM34(in.bones[b]->world * in.skinToBone[b]), sk.w[k]);
                total += sk.w[k];
            }
        }
        if (total < 1e-4f) m = ToM34(in.bones[head]->world * in.skinToBone[head]);
        c = m.point(c);
        return hs::finite(c);
    };
    auto mainTip = [&](std::uint32_t s, hs::V3& tip, hs::V3& above) {
        if (in.sim.strandMobility(s) <= 0.0f || (in.split && in.split->isSplit(s))) return false;
        if (in.extTrim && s < in.extTrim->size() && (*in.extTrim)[s] != 255) return false;
        std::size_t end, prior;
        {
            auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if (!hs::readDripTip(dyn.dynamicData, dyn.dataSize, s, P, in.sim.strandReversed(s), tip, above, end, prior)) return false;
        }
        return worldPoint(end, tip) && worldPoint(prior, above);
    };

    hs::V3 lead = d > 1e-4f ? move * (0.025f / d) : hs::V3{};
    if (const float ll = hs::len(lead); ll > 0.8f) lead *= 0.8f / ll;
    lead.z -= 0.06f;
    const float dropScale = Cfg().dripScale * (0.80f + 0.20f * w) * (0.77f + 0.40f * rnd01());
    hs::V3 at{};
    bool fromExt = false, found = false;
    int side = 0;
    for (int tries = 0; tries < 24; ++tries) {
        hs::V3 tip, above;
        const bool ext = nExt != 0 && (rnd() % 5u) != 0u;
        if (ext ? !hsp::ext::TipOf(*in.ext, rnd() % nExt, tip, above) : !mainTip(rnd() % S, tip, above)) continue;
        const hs::V3 dv = tip - above;
        const float dl = hs::len(dv);
        if (!(dl > 0.01f && -dv.z > dl * 0.50f)) continue;
        if (tip.z > hp.z - 4.0f && hs::len(tip - skull) < 10.5f) continue;
        const float x = hs::dot(tip - hs::V3{hp.x, hp.y, hp.z}, right);
        const int candidate = x > 0.65f ? 1 : x < -0.65f ? -1 : 0;
        if (!allowed(candidate)) continue;
        const hs::V3 start = tip + lead;
        if (std::min(tip.z, start.z) < waterZ + 1.5f) continue;
        if (cols && std::any_of(cols->begin(), cols->end(), [&](const hs::Capsule& c) {
                return DripGap(c, tip) < 0.10f || DripGap(c, start) < 0.10f ||
                       DripGap(c, hs::V3{start.x, start.y, start.z - 2.0f}) < 0.0f;
            })) continue;
        at = start;
        fromExt = ext;
        side = candidate;
        found = true;
        break;
    }
    if (!found) { ++in.dripNoTip; return; }
    if (!RE::BSTempEffectParticle::Spawn(cell, kDripLife, "HairStrands\\hairdrip.nif", RE::NiPoint3{0.0f, 0.0f, 1.0f},
                                         RE::NiPoint3{at.x, at.y, at.z}, dropScale, 7, nullptr)) return;
    g_dripLive.push_back({now, in.actorID, g_frame, side, rnd01() < 0.25f});
    if (in.lastDrop != std::chrono::steady_clock::time_point{}) {
        const float gap = std::chrono::duration<float, std::milli>(now - in.lastDrop).count();
        if (!in.shortestGap || gap < in.shortestGap) in.shortestGap = gap;
        in.longestGap = std::max(gap, in.longestGap);
    }
    in.lastDrop = now;
    ++in.dripN;
    ++(fromExt ? in.dripExt : in.dripMain);
    if (side < 0) ++in.dripLeft;
    if (side > 0) ++in.dripRight;
    in.dripBelowSum += hp.z - at.z;
}

bool WriteRestPose(Instance& in) {
    if (in.wispMode || !in.shape) return false;
    auto* s = in.shape.get();
    const std::uint32_t nv = in.sim.vertexCount();
    if (nv == 0 || s->GetTrishapeRuntimeData().vertexCount < nv) return false;
    auto& dyn = s->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (!dyn.dynamicData || dyn.dataSize < nv * 16u) return false;
    const bool withExtra = in.sim.layout().extra > 0 && dyn.dataSize >= (nv + in.sim.layout().extra) * 16u;
    in.sim.writeRest(static_cast<float*>(dyn.dynamicData), withExtra);
    return true;
}

struct RigidGrave { std::uint32_t frame; RE::NiPointer<RE::NiNode> node; };
auto& g_rigidGrave = *new std::vector<RigidGrave>();
void SetRigidBones(Instance& in, bool on) {
    if (in.wispMode || !in.shape || in.rigid == on) return;
    auto* skin = in.shape->GetGeometryRuntimeData().skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms) return;
    const std::uint32_t nb = skin->skinData->GetBoneCount();
    if (nb != in.bones.size()) return;
    if (!on) {
        if (in.fsmpBones.size() == nb)
            for (std::uint32_t b = 0; b < nb; ++b) {
                auto* o = in.fsmpBones[b].get();
                if (!o) continue;
                skin->bones[b] = o;
                skin->boneWorldTransforms[b] = &o->world;
                in.bones[b] = in.fsmpBones[b];
            }
        for (auto& n : in.rigidBones) {
            if (n && n->parent) n->parent->DetachChild(n.get());
            g_rigidGrave.push_back({g_frame, n});
        }
        in.rigidBones.clear();
        in.fsmpBones.clear();
        in.rigid = false;
        in.sim.setKeptFollow(false);
        spdlog::info("'{}': FSMP's hair bones in use again", in.name);
        return;
    }
    std::int32_t head = -1;
    for (std::uint32_t b = 0; b < nb; ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") head = std::int32_t(b);
    auto* headNode = head >= 0 ? in.bones[std::size_t(head)]->AsNode() : nullptr;
    if (!headNode) return;
    const RE::NiTransform headS2B = skin->skinData->GetBoneDataSkinToBone(std::uint32_t(head));
    in.fsmpBones = in.bones;
    RE::NiUpdateData ud{};
    std::string names;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* bn = in.bones[b].get();
        const char* nm = bn ? bn->name.c_str() : nullptr;
        if (!bn || std::int32_t(b) == head || (nm && std::strncmp(nm, "NPC ", 4) == 0)) continue;
        auto* n = RE::NiNode::Create(0);
        if (!n) continue;
        n->name = RE::BSFixedString((std::string("HS rigid ") + (nm ? nm : "")).c_str());
        n->local = headS2B * skin->skinData->GetBoneDataSkinToBone(b).Invert();
        headNode->AttachChild(n, true);
        n->Update(ud);
        in.rigidBones.emplace_back(n);
        skin->bones[b] = n;
        skin->boneWorldTransforms[b] = &n->world;
        in.bones[b] = RE::NiPointer<RE::NiAVObject>(n);
        if (names.size() < 120) names += std::string(names.empty() ? "" : ", ") + (nm ? nm : "?");
    }
    in.rigid = true;
    in.sim.setKeptFollow(true);
    spdlog::info("'{}': {} of {} hair bones rigid with the head (FSMP's not used: {})", in.name, in.rigidBones.size(), nb,
                 names.empty() ? "none" : names);
}

bool InOStimScene(RE::Actor* a);
bool WantPlayerRigid(const Instance& in, RE::PlayerCharacter* player, const char*& why) {
    why = nullptr;
    if (!Cfg().enabled) return false;
    const auto now = std::chrono::steady_clock::now();

    static std::chrono::steady_clock::time_point lastScene{};
    static std::chrono::steady_clock::time_point lastExtRigid{};
    bool sceneHold = false;
    if (Cfg().sceneIgnoreFsmp && player) {
        bool scene = InOStimScene(player);

        if (!scene && g_fallbackActive && now - g_fallbackSince > std::chrono::seconds(1)) {
            auto* ui = RE::UI::GetSingleton();
            scene = !(ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME));
        }
        if (scene) lastScene = now;
        sceneHold = lastScene.time_since_epoch().count() != 0 && now - lastScene < std::chrono::seconds(2);
    }
    if (Cfg().playerRigidBones) { why = "set in the panel"; return true; }

    if (in.ext && (hsp::ext::RigidTie(*in.ext) || hsp::ext::HasDrape(*in.ext))) { lastExtRigid = now; why = "length on a braid or ponytail"; return true; }

    if (in.ext && hsp::ext::LengthNow(*in.ext) > 0.02f) { lastExtRigid = now; why = "added length"; return true; }
    if (Cfg().hairLength && player && hsp::length::For(in.actorID) > 0.02f &&
        lastExtRigid.time_since_epoch().count() != 0 && now - lastExtRigid < std::chrono::seconds(2)) {
        why = "added length (rebuild hold)";
        return true;
    }
    if (Cfg().helmetIgnoreFsmp && in.sim.hasHelmetFit()) { why = "helmet fitted"; return true; }

    if (Cfg().sceneIgnoreFsmp) {
        constexpr std::uint32_t kFsmpStretchSegs = 1500;
        constexpr int kFsmpStretchSteps = 5;
        static int over = 0;
        static float hold = 5.0f;
        static std::chrono::steady_clock::time_point until{}, released{};
        if (until.time_since_epoch().count() != 0) {
            if (now < until) { why = "FSMP's bones stretched the hair"; return true; }
            released = until;
            until = {};
            over = 0;
        }
        if (!in.rigid) {
            const std::uint32_t n = in.sim.stats().targetClamped;
            over = n > kFsmpStretchSegs ? over + 1 : 0;
            if (over >= kFsmpStretchSteps) {
                const bool again = released.time_since_epoch().count() != 0 && now - released < std::chrono::seconds(2);
                hold = again ? std::min(hold * 2.0f, 40.0f) : 5.0f;
                until = now + std::chrono::milliseconds(int(hold * 1000.0f));
                over = 0;
                spdlog::info("'{}': FSMP's hair bones stretch the hair ({} segments over 1.15x rest for {} updates): set aside for {:.0f} s",
                             in.name, n, kFsmpStretchSteps, hold);
                why = "FSMP's bones stretched the hair";
                return true;
            }
        }
    }
    if (sceneHold) { why = "scene"; return true; }
    return false;
}
void SwitchPlayerRigid(Instance& in, bool want, const char* why) {
    const bool wasRigid = in.rigid;
    SetRigidBones(in, want);
    if (in.rigid != wasRigid) {
        in.resultReady = false;
        in.heldPose.clear();
        in.heldExtra.clear();
        in.aheadPrev.clear();
        in.sim.reset();
        if (in.layers) in.layers->resultReady = false;
        if (in.ext) hsp::ext::ResetSim(*in.ext);

        if (!in.rigid && in.sim.pendingKept() && !in.sim.helmetActive()) {
            auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            const auto& rest = in.sim.keptRest();
            const std::size_t base = in.sim.vertexCount();
            if (dyn.dynamicData && dyn.dataSize >= (base + rest.size()) * 16u) {
                auto* dst = static_cast<float*>(dyn.dynamicData) + base * 4;
                for (const auto& v : rest) {
                    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
                    dst += 4;
                }
                in.sim.committedKept();
            }
        }
    }
    if (in.rigid != want || Cfg().playerRigidBones) return;
    if (want) spdlog::info("'{}': {}: FSMP's hair bones set aside meanwhile", in.name, why ? why : "?");
    else spdlog::info("'{}': rigid mode ended: FSMP's hair bones back", in.name);
}
std::atomic<bool> g_rigidTaskQueued{false};
void QueuePlayerRigid();

void CheckSkinBones(Instance& in) {
    if (in.wispMode || !in.shape) return;
    auto* skin = in.shape->GetGeometryRuntimeData().skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms) return;
    const std::uint32_t nb = skin->skinData->GetBoneCount();
    if (nb != in.bones.size()) return;
    std::uint32_t diff = 0;
    std::string first;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* ours = in.bones[b].get();
        if (!ours) continue;
        if (skin->bones[b] != ours || skin->boneWorldTransforms[b] != &ours->world) {
            ++diff;
            if (first.empty()) first = skin->bones[b] && skin->bones[b]->name.c_str() ? skin->bones[b]->name.c_str() : "(none)";
        }
    }
    if (!diff) return;
    static std::uint32_t logged = 0;
    if (logged++ < 30)
        spdlog::warn("'{}': {} of {} skin bones were re-pointed by something else (first now '{}'); {}", in.name, diff, nb, first,
                     in.rigid ? "our rigid bones put back" : "following them");
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* ours = in.bones[b].get();
        if (!ours || (skin->bones[b] == ours && skin->boneWorldTransforms[b] == &ours->world)) continue;
        if (in.rigid) {
            if (skin->bones[b] && in.fsmpBones.size() == nb && skin->bones[b] != ours) in.fsmpBones[b] = RE::NiPointer<RE::NiAVObject>(skin->bones[b]);
            skin->bones[b] = ours;
            skin->boneWorldTransforms[b] = &ours->world;
        } else if (skin->bones[b]) {
            in.bones[b] = RE::NiPointer<RE::NiAVObject>(skin->bones[b]);
            skin->boneWorldTransforms[b] = &skin->bones[b]->world;
        }
    }
}

void ApplyAlphaCutoff(Instance& in) {
    if (in.wispMode || !in.shape) return;
    auto set = [&](RE::BSGeometry* g, std::int16_t& orig) {
        auto* ap = g ? g->GetGeometryRuntimeData().alphaProperty.get() : nullptr;
        if (!ap) return;
        if (orig < 0) orig = ap->alphaThreshold;
        const float c = Cfg().strandAlphaCutoff;
        const std::uint8_t want = c > 0.0f ? std::uint8_t(std::clamp<long>(std::lround(c * 255.0f), 1, 254)) : std::uint8_t(orig);
        if (ap->alphaThreshold != want) ap->alphaThreshold = want;
    };
    set(in.shape.get(), in.alpha0);
    if (in.layers)
        for (auto& sl : in.layers->shapes)
            if (sl && sl->shape) {
                std::int16_t o = -1;
                set(sl->shape.get(), o);
            }
}

void ReleaseRigidGrave() {
    std::erase_if(g_rigidGrave, [](const RigidGrave& r) { return g_frame - r.frame > 300; });
}

std::unordered_map<RE::FormID, std::chrono::steady_clock::time_point> g_layersLastShown;

void DropSplit(Instance& in, const char* why) {
    if (in.split) in.split->leave(in.sim);
    if (in.splitShapes) hsp::ext::Detach(std::move(in.splitShapes), why, !g_fallbackActive);
    if (in.split) spdlog::info("'{}': split ends off ({})", in.name, why);
    in.split.reset();
    in.splitFull = false;
}
bool SplitOpen(const Instance& in) { return in.split && in.split->strips() > 0; }

void Detach(Instance& inst, bool restore, RE::Actor* actor = nullptr, bool mayRehide = false) {
    inst.gpu.Clear();
    SetRigidBones(inst, false);

    if (inst.layers) {
        if (inst.layers->wantNow && inst.layers->showRamp > 0.5f) g_layersLastShown[inst.actorID] = std::chrono::steady_clock::now();
        hsp::layers::Detach(std::move(inst.layers), "the hair was detached", !g_fallbackActive);
    }
    inst.layersState = 0;
    const bool preserveWarm = !restore && inst.actorID == 0x14 && !inst.wispMode && !inst.model.empty();
    if (preserveWarm) g_lastDetach[inst.actorID] = {inst.model, std::chrono::steady_clock::now()};
    DropSplit(inst, "the hair was detached");
    if (inst.fine) hsp::ext::Detach(std::move(inst.fine), "the hair was detached", !g_fallbackActive);
    if (inst.ext) hsp::ext::Detach(std::move(inst.ext), "the hair was detached", !g_fallbackActive, preserveWarm);
    if (!inst.wispMode && inst.shape)
        hsp::helmet::RestoreActor(inst.actorID, actor, inst.shape.get(), &inst.sim, mayRehide);
    if (!inst.wispMode && inst.shape) RestoreLook(inst);

    if (!inst.wispMode && inst.shape) ReleasePartitionBuffers(inst);
    if (inst.mvKey) { hsp::render::RemoveHairMesh(inst.mvKey); inst.mvKey = 0; }
    bool restWritten = false;
    if (inst.wispMode) {
        if (restore) RestoreWisp(inst);
    } else {
        restWritten = WriteRestPose(inst);
    }
    if (!inst.wispMode && inst.shape && inst.actorID == 0x14) {
        if (g_detachedShapes.size() >= 16) g_detachedShapes.clear();
        g_detachedShapes[inst.shape.get()] = std::chrono::steady_clock::now();
    }
    g_loggedNone = false;
    spdlog::info("detached from '{}'{}", inst.name,
                 inst.wispMode ? "" : (restWritten ? " (rest pose written back)" : " (rest pose NOT written back: no vertex data)"));
}

void DetachAll(bool restore) {
    std::lock_guard lk(g_hairLock);
    g_lengthShapes.store(0, std::memory_order_relaxed);
    WaitWorkerIdle();
    auto* player = RE::PlayerCharacter::GetSingleton();
    for (auto& i : g_instances) Detach(*i, restore, player, restore);
    g_instances.clear();
    g_lastDetach.clear();
    hsp::ext::ClearWarmCache();
}

hsp::layers::D3D LayersD3D() {
    if (NoRenderHook()) return hsp::layers::D3D::kNow;
    return g_renderTid.load() != 0 ? hsp::layers::D3D::kQueue : hsp::layers::D3D::kNone;
}

void QueueLayersAttach(bool attach = true);
hsp::gpu::Style HairGpuStyle(const Instance& in, bool fine = false) {
    const auto& c = Cfg();
    const bool wet = c.wetLook && (in.actorID == 0x14 || c.npcWetLook);
    hsp::gpu::Style style{unsigned(c.gpuFollowers), c.gpuSmooth, c.gpuTaper, c.gpuDensity,
            in.gpuAdaptive, wet ? std::clamp(in.lookWet, 0.f, 1.f) : 0.f,
            in.sim.hasHelmetFit(), in.extTrim || (in.ext && hsp::ext::LengthNow(*in.ext) > .02f), fine, false, c.gpuStrandMaterial,
            c.p.flyaway, c.p.messiness, c.gpuCoarseness, c.gpuGrain};
    style.sheen = c.gpuReflections ? c.gpuSheen : 0.f;
    style.highlight = c.gpuReflections ? c.gpuHighlight : 0.f;
    style.luster = c.gpuReflections ? c.gpuLuster : 0.f;
    style.rimLight = c.gpuReflections ? c.gpuRimLight : 0.f;
    return style;
}
void ClearGpuHair(Instance& in) {
    in.gpu.Clear();
    if (in.ext) hsp::ext::UpdateGpu(*in.ext, false, {});
    if (in.fine) hsp::ext::UpdateGpu(*in.fine, false, {});
    if (in.splitShapes) hsp::ext::UpdateGpu(*in.splitShapes, false, {});
}
bool UseGpuHair(Instance& in, bool player) {
    const auto& c = Cfg();
    auto classic = [&]() { if (in.gpu.ref || in.gpu.blocked || in.gpuActive) ClearGpuHair(in); return false; };
    if (!c.enabled || !c.gpuHair || (!player && !c.gpuNpcs) || REL::Module::IsVR() ||
        in.partSetupPending || !in.vcOk || in.vcBufs.size() != 1 || !in.vcBufs.front() ||
        hsp::helmet::HairShapeHidden(in.shape.get())) return classic();
    const auto& vb = *in.vcBufs.front();
    const auto& l = in.sim.layout();
    const auto head = in.sim.headBoneIndex();
    if (!vb.map.empty() || vb.stride != 28 || vb.uvOff != 0 || vb.nbtOff != 4 || vb.colorOff != 12 ||
        head >= in.bones.size() || !in.bones[head]) return classic();
    auto* cam = RE::Main::WorldRootCamera();
    if (!cam) return classic();
    const float dist = cam->world.translate.GetDistance(in.bones[head]->world.translate);
    if (!player && !(dist < (in.gpuActive ? 285.f : 245.f))) return classic();

    in.gpuAdaptive = c.gpuAdaptive && !(player && g_fallbackRaceMenu);
    if (player && in.gpuAdaptive && !(dist < (in.gpuActive ? 540.f : 490.f))) return classic();
    return hsp::gpu::Update(in.gpu, {in.shape.get(), in.actorID, l.strands, l.points, head, in.bones, in.skinToBone,
        in.sim.pointSkin(), vb.data, vb.rest8, false, false, &in.sim}, HairGpuStyle(in));
}

void LayersMaintain(Instance& in, RE::Actor* actor, bool player, bool inTask = false) {
    if (in.wispMode || !in.shape) return;
    const auto& c = Cfg();

    const bool gpu = inTask ? in.gpuActive : UseGpuHair(in, player);
    if (in.gpuActive && !gpu) {
        if (in.ext) hsp::ext::UpdateGpu(*in.ext, false, {});
        if (in.fine) hsp::ext::UpdateGpu(*in.fine, false, {});
        if (in.splitShapes) hsp::ext::UpdateGpu(*in.splitShapes, false, {});
        in.layersNextTry = 0; in.layersState = 0;
    }
    in.gpuActive = gpu;
    const bool allowed = !gpu && c.enabled && c.hairLayers && (player || c.hairLayersNPCs);
    const bool safe = inTask || !g_fallbackActive;
    if (in.layers) {
        const char* why = !allowed ? "switched off" : (!hsp::layers::Alive(*in.layers) ? "the hair or its face node was rebuilt" : nullptr);
        if (why) {
            if (in.layers->wantNow && in.layers->showRamp > 0.5f) g_layersLastShown[in.actorID] = std::chrono::steady_clock::now();
            hsp::layers::Detach(std::move(in.layers), why, safe);
            in.layersState = 0;
            in.layersNextTry = g_frame + 30;
            return;
        }
        hsp::layers::Maintain(*in.layers, actor, in.sim);
        if (in.layers->wantNow && in.layers->showRamp > 0.5f) g_layersLastShown[in.actorID] = std::chrono::steady_clock::now();
        return;
    }
    if (!allowed || !actor || in.layersState == 2 || g_frame < in.layersNextTry || in.model.empty()) return;

    if (!safe) { QueueLayersAttach(); return; }
    std::uint32_t head = 0;
    RE::NiAVObject* headNode = nullptr;
    for (std::size_t b = 0; b < in.bones.size(); ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") { head = std::uint32_t(b); headNode = in.bones[b].get(); break; }
    hsp::layers::AttachIn ai;
    ai.actor = actor;
    ai.layer0 = in.shape.get();
    ai.model = in.model;
    ai.tag = in.layoutTag;
    ai.name = in.name;
    ai.layout = in.sim.layout();
    ai.headNode = headNode;
    ai.headIdx = head;
    ai.pointSkin = &in.sim.pointSkin();
    ai.player = player;
    hsp::layers::AttachResult res{};
    std::string why;
    in.layers = hsp::layers::TryAttach(ai, res, why);
    if (in.layers) {
        in.layersState = 1;
        if (auto it = g_layersLastShown.find(in.actorID);
            it != g_layersLastShown.end() && std::chrono::steady_clock::now() - it->second < std::chrono::seconds(5))
            in.layers->showRamp = 1.0f;
        in.layers->wetSeen = in.lookWet;
        hsp::layers::Maintain(*in.layers, actor, in.sim);
        return;
    }
    static std::unordered_set<std::string> logged;
    if (logged.size() > 64) logged.clear();
    if (res == hsp::layers::AttachResult::kNoFiles) {
        if (logged.insert("n|" + in.model).second) spdlog::info("layers: none for '{}' ({})", in.model, why);
    } else if (res == hsp::layers::AttachResult::kRefused) {
        if (logged.insert("r|" + in.model + why).second) spdlog::info("layers: REFUSED for '{}' ({:08X}, '{}'): {}", in.name, in.actorID, in.model, why);
    } else {
        spdlog::info("layers: not attached to '{}' ({:08X}): {} (next try in ~10 s)", in.name, in.actorID, why);
    }
    in.layersState = (res == hsp::layers::AttachResult::kFailed) ? 3 : 2;
    in.layersNextTry = g_frame + 600;
}

hs::HangParams HangParamsFor(float len, RE::FormID actor) {
    hs::HangParams hp = Cfg().hang;
    hp.length = len;
    hp.variation = CharStyle(actor, hsp::length::Kind::kVariation);
    hp.taper = CharStyle(actor, hsp::length::Kind::kTaper);
    hp.colliderMargin = Cfg().p.colliderMargin;
    hp.parallel = Cfg().p.parallel;

    hp.shell = Cfg().collisionsOn && Cfg().bodyShell && (actor == 0x14 || Cfg().npcCollisions);
    hp.shellMargin = Cfg().bodyShellMargin;
    if (Cfg().hairLengthLively) hs::makeLively(hp);
    return hp;
}

void ExtShellMaintain(Instance& in, RE::Actor* actor, bool safe) {
    if (!in.ext || !actor) return;
    if (hsp::ext::MaintainShell(*in.ext, actor, safe) && !safe) QueueLayersAttach(true);
}

hsp::ext::AttachIn ExtAttachInFor(Instance& in, RE::Actor* actor, bool player, RE::NiAVObject* headNode, std::uint32_t head, float len) {
    hsp::ext::AttachIn ai;
    ai.actor = actor;
    ai.layer0 = in.shape.get();
    ai.model = in.model;
    ai.name = in.name;
    ai.headNode = headNode;
    ai.headIdx = head;
    ai.player = player;
    ai.sim = &in.sim;
    if (headNode && head < in.skinToBone.size()) ai.skinToHead = ToM34(in.skinToBone[head]);
    ai.uv = in.extUv.data();
    ai.col = in.extCol.size() == std::size_t(in.sim.vertexCount()) ? in.extCol.data() : nullptr;
    ai.params = HangParamsFor(len, in.actorID);
    ai.marks = hsp::ext::MarksFor(in.name);
    ai.parts = player ? std::uint32_t(std::clamp(Cfg().hairLengthSlots, 1, 4)) : 1u;
    return ai;
}

void ExtAttachMore(Instance& in, RE::Actor* actor, bool player) {
    if (!in.ext || !actor || !in.shape || !hsp::ext::PartsPending(*in.ext)) return;
    std::uint32_t head = 0;
    RE::NiAVObject* headNode = nullptr;
    for (std::size_t b = 0; b < in.bones.size(); ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") { head = std::uint32_t(b); headNode = in.bones[b].get(); break; }

    if (in.extUv.size() != std::size_t(in.sim.vertexCount()) * 2) headNode = nullptr;
    hsp::ext::AttachMore(*in.ext, ExtAttachInFor(in, actor, player, headNode, head, CharStyle(in.actorID, hsp::length::Kind::kLength)));
}

void ExtMaintainBody(Instance& in, RE::Actor* actor, bool player, bool inTask);

void SyncExtTrim(Instance& in) {
    std::uint32_t n = 0;
    static std::vector<std::uint8_t> now;
    if (in.ext) n = hsp::ext::ParentCuts(*in.ext, in.sim.layout().strands, now);
    const bool same = n ? (in.extTrim && *in.extTrim == now) : !in.extTrim;
    if (!same) {
        if ((n == 0) != (in.extTrimSig == 0) || n > in.extTrimSig + 300 || n + 300 < in.extTrimSig) {
            spdlog::info("hair length: '{}': {} of {} main strands end where their added strand starts", in.name, n, in.sim.layout().strands);
            in.extTrimSig = n;
        }
        in.extTrim = n ? std::make_shared<const std::vector<std::uint8_t>>(now) : nullptr;
        in.sim.setTailTrim(in.extTrim);
        in.layerTrim = in.extTrim;

        if (n) {
            bool reversed = false;
            for (std::size_t s = 0; s < now.size(); ++s)
                if (now[s] != 255 && in.sim.strandReversed(std::uint32_t(s))) {
                    now[s] |= 0x80;
                    reversed = true;
                }
            if (reversed) in.layerTrim = std::make_shared<const std::vector<std::uint8_t>>(now);
        }
    }
    if (in.layers) {
        in.layers->ev.setTailTrim(in.layerTrim);
        in.layers->lengthOn = in.ext && hsp::ext::LengthNow(*in.ext) > 0.02f;
    }
}

int ReadHairUv(Instance& in) {
    const std::uint32_t nv = in.sim.vertexCount();
    if (in.extUv.size() != std::size_t(nv) * 2) {
        if (auto cit = g_extUvCache.find(in.actorID);
            cit != g_extUvCache.end() && cit->second.model == in.model && cit->second.nv == nv &&
            cit->second.uv.size() == std::size_t(nv) * 2) {
            in.extUv = cit->second.uv;
            in.extCol = cit->second.col;
        }
    }
    if (in.extUv.size() != std::size_t(nv) * 2) {
        const std::uint8_t* src = nullptr;
        std::uint32_t stride = 0, uvOff = 0;
        if (in.partSetupPending.load()) {
            if (++in.extUvWait < 120) return 1;
        } else if (!in.vcBufs.empty() && in.vcBufs[0] && in.vcBufs[0]->map.empty() && in.vcBufs[0]->count >= nv &&
                   in.vcBufs[0]->uvOff + 4 <= in.vcBufs[0]->stride && in.vcBufs[0]->data.size() >= std::size_t(nv) * in.vcBufs[0]->stride) {
            src = in.vcBufs[0]->data.data();
            stride = in.vcBufs[0]->stride;
            uvOff = in.vcBufs[0]->uvOff;
        }

        if (!src) if (auto* skin = in.shape->GetGeometryRuntimeData().skinInstance.get(); skin && skin->skinPartition) {
            auto* part = skin->skinPartition.get();
            auto* bd = part->numPartitions ? part->partitions[0].buffData : nullptr;
            if (bd && bd->rawVertexData && part->vertexCount >= nv) {
                auto vd = bd->vertexDesc;
                if (vd.HasFlag(RE::BSGraphics::Vertex::VF_UV) && vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0) + 4 <= vd.GetSize()) {
                    src = bd->rawVertexData;
                    stride = vd.GetSize();
                    uvOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
                }
            }
        }
        if (!src) return -1;

        in.extCol.clear();
        {
            auto vd = in.shape->GetGeometryRuntimeData().vertexDesc;
            const std::uint32_t cOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_COLOR);
            if (vd.HasFlag(RE::BSGraphics::Vertex::VF_COLORS) && vd.GetSize() == stride && cOff + 4 <= stride) {
                in.extCol.resize(nv);
                for (std::uint32_t v = 0; v < nv; ++v) std::memcpy(&in.extCol[v], src + std::size_t(v) * stride + cOff, 4);
            }
        }
        spdlog::info("hair length: '{}': vertex colours of the hair {}", in.name, in.extCol.empty() ? "not readable: the added hair is white-coloured" : "read: the added hair takes its strand's");
        in.extUv.resize(std::size_t(nv) * 2);
        for (std::uint32_t v = 0; v < nv; ++v) {
            std::uint16_t h[2];
            std::memcpy(h, src + std::size_t(v) * stride + uvOff, 4);
            in.extUv[std::size_t(v) * 2] = HalfToFloat(h[0]);
            in.extUv[std::size_t(v) * 2 + 1] = HalfToFloat(h[1]);
        }
        if (g_extUvCache.size() >= 8) g_extUvCache.clear();
        g_extUvCache[in.actorID] = {in.model, nv, in.extUv, in.extCol};
    }
    return 0;
}

void FineMaintain(Instance& in, RE::Actor* actor, bool player, bool inTask) {
    if (in.wispMode || !in.shape) return;
    const auto& c = Cfg();
    const bool wanted = player && c.enabled && c.liveTangents && c.p.helmetSmooth >= 2 && c.fineStrands > 0;
    const bool safe = inTask || !g_fallbackActive;
    if (in.fine) {
        const char* why = !wanted ? "switched off" : (!hsp::ext::MaintainFine(*in.fine, actor) ? "the hair or its face node was rebuilt" : nullptr);

        if (why && !wanted && c.enabled && c.async && !in.resultReady && hsp::ext::MaintainFine(*in.fine, actor)) return;
        if (why) {
            hsp::ext::Detach(std::move(in.fine), why, safe);
            in.fineGone = true;
            in.fineNextTry = g_frame + 1;
        }
        return;
    }
    if (!wanted || !actor || in.fineOff || g_frame < in.fineNextTry || in.sim.fineFrom().empty()) return;
    if (!safe) { QueueLayersAttach(); return; }
    std::uint32_t head = 0;
    RE::NiAVObject* headNode = nullptr;
    for (std::size_t b = 0; b < in.bones.size(); ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") { head = std::uint32_t(b); headNode = in.bones[b].get(); break; }
    const int uv = headNode ? ReadHairUv(in) : -1;
    if (uv > 0) { in.fineNextTry = g_frame + 1; return; }
    auto* root = actor->Get3D(false);
    if (uv < 0 || !root || root != in.root3d || !InTree(in.shape.get(), root) || !InTree(headNode, root)) { in.fineNextTry = g_frame + 60; return; }
    std::string why;
    bool final = false;
    in.fine = hsp::ext::TryAttachFine(ExtAttachInFor(in, actor, player, headNode, head, 0.0f), why, &final);
    if (in.fine) return;
    in.fineOff = final;
    in.fineNextTry = g_frame + 600;
    spdlog::info("bent strands: no extra shape for '{}' ({:08X}): {}: drawn with their own points", in.name, in.actorID, why);
}

void FineAfterWrite(Instance& in, void* dyn, float* copy, const hs::TangentOut* tan, float dt) {
    if (!in.fine) return;
    const auto& c = Cfg();
    hsp::ext::FineFrame f;
    f.sim = &in.sim;
    f.dyn = static_cast<float*>(dyn);
    f.copy = copy;
    f.was = copy && in.paced && in.aheadPrev.size() == in.heldPose.size() ? reinterpret_cast<float*>(in.aheadPrev.data()) : nullptr;
    f.tan = tan;
    f.uv = in.extUv.size() == std::size_t(in.sim.vertexCount()) * 2 ? in.extUv.data() : nullptr;
    f.col = in.extCol.size() == std::size_t(in.sim.vertexCount()) ? in.extCol.data() : nullptr;
    f.mats = &in.mats;
    f.dt = dt;
    f.wet = in.jobIn.wetness;
    f.most = std::uint32_t(std::max(c.fineStrands, 0));
    f.parallel = c.p.parallel;
    f.on = !in.sim.fineFrom().empty();
    if (in.split && in.split->centres()) {
        f.split = &in.split->split();
        f.centre = in.split->centres();
    }
    hsp::ext::SetSafePoint(!g_fallbackActive);
    hsp::ext::PresentFine(*in.fine, RE::PlayerCharacter::GetSingleton(), f, LayersD3D());
    if (in.gpuActive) hsp::ext::UpdateGpu(*in.fine, true, HairGpuStyle(in, true));
}

float g_splitShare = 1.0f;
std::uint32_t g_splitQuiet = 0;
std::uint32_t g_splitWaits = 1200;

void SplitSync(Instance& in) {
    if (!in.split) return;
    if (in.ext) in.split->added(hsp::ext::Serial(*in.ext), hsp::ext::Settled(*in.ext), hsp::ext::Hangs(*in.ext));
    else in.split->added(0, true, {});
}
void SplitMaintain(Instance& in, RE::Actor* actor, bool player, bool inTask) {
    const auto& c = Cfg();
    const bool wanted = player && !in.wispMode && in.shape && c.enabled && c.liveTangents && c.splitEnds && !in.splitOff;
    if (!wanted && !in.split) return;
    SplitSync(in);
    const bool safe = inTask || !g_fallbackActive;
    if (in.split && !wanted && (!c.liveTangents || in.split->done())) { DropSplit(in, "switched off"); return; }
    if (in.splitShapes && !hsp::ext::Alive(*in.splitShapes)) {
        in.split->setPages({});
        hsp::ext::Detach(std::move(in.splitShapes), "the hair or its face node was rebuilt", safe);
        in.splitNextTry = g_frame + 1;
        in.splitFull = false;
    }
    if (in.splitShapes) {
        hsp::ext::HideStrips(*in.splitShapes, actor);
        if (hsp::ext::StripsDead(*in.splitShapes)) {
            spdlog::info("split ends: '{}': a shape has no usable vertex buffer: the hair stays whole", in.name);
            in.splitOff = true;
            DropSplit(in, "no vertex buffer");
            return;
        }
    }
    if (!wanted || !actor || g_frame < in.splitNextTry) return;
    if (in.split && in.splitShapes && (in.splitFull || in.split->pages() >= in.split->pagesWanted())) return;
    if (!safe) { QueueLayersAttach(); return; }
    std::uint32_t head = 0;
    RE::NiAVObject* headNode = nullptr;
    for (std::size_t b = 0; b < in.bones.size(); ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") { head = std::uint32_t(b); headNode = in.bones[b].get(); break; }
    const int uv = headNode ? ReadHairUv(in) : -1;
    if (uv > 0) { in.splitNextTry = g_frame + 1; return; }
    auto* root = actor->Get3D(false);
    if (uv < 0 || !root || root != in.root3d || !InTree(in.shape.get(), root) || !InTree(headNode, root)) { in.splitNextTry = g_frame + 60; return; }
    auto ai = ExtAttachInFor(in, actor, player, headNode, head, 0.0f);
    ai.page = std::make_shared<hs::split::Page>();
    std::string why;
    bool final = false, ok = false;
    if (in.splitShapes) ok = hsp::ext::AddStrips(*in.splitShapes, ai, why, &final);
    else {
        in.splitShapes = hsp::ext::TryAttachStrips(ai, why, &final);
        ok = bool(in.splitShapes);
    }
    if (!ok) {
        if (in.splitShapes) {
            in.splitFull = true;
            spdlog::info("split ends: '{}': {} shape(s), no further one ({})", in.name, in.split->pages(), why);
            return;
        }
        spdlog::info("split ends: no extra shape for '{}' ({:08X}): {}: the hair stays whole", in.name, in.actorID, why);
        in.splitOff = final;
        in.splitNextTry = g_frame + 600;
        if (final && in.split) DropSplit(in, "no extra shape");
        return;
    }
    if (!in.split) {
        in.split = std::make_unique<hs::split::SplitHair>();
        in.split->init(in.sim, ai.skinToHead, ai.marks, false);
        in.splitAt = {};
        SplitSync(in);
    }
    in.split->setPages(hsp::ext::Pages(*in.splitShapes));
    in.splitNextTry = g_frame + 2;
}
hs::V3* LayersCentres(Instance& in);

void WriteStrands(Instance& in, float* dyn, const hs::WriteGuard* guard, const hs::TangentOut* tan, float* copy = nullptr) {
    if (in.gpu.ref && in.actorID == 0x14) {
        const auto& cfg = Cfg();
        const bool limit = cfg.p.motionPreview && !in.rigid && !in.split && !in.sim.hasHelmetFit() && !g_fallbackRaceMenu;
        hsp::gpu::SavePose(in.gpu, in.sim.solvedMatrices(), limit ? in.sim.stats().keepSolvedPose : 0.f);
    }
    if (!in.split) {
        in.sim.write(dyn, guard, tan, ViewFor(in), LayersCentres(in), copy);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = Cfg();
    SplitSync(in);
    auto* player = RE::PlayerCharacter::GetSingleton();
    const hs::ViewInput* view = ViewFor(in);
    hs::split::SplitHair::See see;
    see.parts = c.splitEnds ? std::clamp(c.splitParts, 2, int(hs::split::kMaxParts)) : 1;
    const hs::HangParams hp = HangParamsFor(0.0f, in.actorID);
    see.sliders = {hp.variation, hp.taper};
    see.sight.limit = c.splitDistance;
    see.sight.time = std::clamp(c.splitShare, 0.0f, 1.0f) * (c.splitAuto ? g_splitShare : 1.0f);
    see.sight.distance = 1e9f;
    if (view && in.splitShapes) {
        const hs::M34 at = hsp::ext::StripBone(*in.splitShapes);
        see.sight.distance = hs::len(view->cam - hs::V3{at.m[0][3], at.m[1][3], at.m[2][3]});
        see.sight.focal = view->focalPx;
        if (auto* cam = RE::Main::WorldRootCamera())
            if (const float top = cam->GetRuntimeData2().viewFrustum.fTop; top > 0.02f && top < 2.0f) see.sight.zoom = std::clamp(0.44f / top, 1.0f, 6.0f);
    }
    if (auto* ui = RE::UI::GetSingleton()) see.sight.raceMenu = ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    see.shown = in.splitShapes && hsp::ext::PrepareStrips(*in.splitShapes, player, in.jobIn.wetness, LayersD3D()) && tan && view;
    see.cuts = in.extTrim.get();
    static std::vector<std::uint8_t> whole;
    whole.assign(in.sim.layout().strands, 0);
    if (in.fine) hsp::ext::FineWhole(*in.fine, whole);
    see.whole = &whole;
    const float passed = in.splitAt.time_since_epoch().count() ? std::chrono::duration<float>(t0 - in.splitAt).count() : 0.0f;
    in.splitAt = t0;
    in.split->frame(in.sim, see, passed);
    in.splitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    in.split->write(in.sim, in.mats, dyn, guard, tan, view, LayersCentres(in), copy);
}

void SplitShow(Instance& in) {
    if (!in.split || !in.splitShapes) return;
    const auto t0 = std::chrono::steady_clock::now();
    static std::vector<hs::M34> bones;
    static std::vector<hs::split::SplitHair::Look2> looks;
    bones.clear();
    looks.clear();
    if (in.ext) {
        const std::size_t n = hsp::ext::Hangs(*in.ext).size();
        for (std::size_t p = 0; p < n; ++p) {
            in.split->showAdded(p, hsp::ext::AddedShown(*in.ext, p));
            bones.push_back(hsp::ext::AddedBone(*in.ext, p));
            looks.push_back(hsp::ext::AddedLook(*in.ext, p));
        }
    }
    in.split->fill(in.sim, in.mats, hsp::ext::StripBone(*in.splitShapes), bones, {&in.extUv, &in.extCol, nullptr}, looks, Cfg().p.parallel);
    hsp::ext::PresentStrips(*in.splitShapes, in.split->pages() > 0, LayersD3D());
    if (in.gpuActive) hsp::ext::UpdateGpu(*in.splitShapes, true, HairGpuStyle(in, true));
    in.splitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++in.splitFrames;
}
void ExtMaintain(Instance& in, RE::Actor* actor, bool player, bool inTask = false) {
    ExtMaintainBody(in, actor, player, inTask);
    SyncExtTrim(in);
    FineMaintain(in, actor, player, inTask);
    SplitMaintain(in, actor, player, inTask);
}
void ExtMaintainBody(Instance& in, RE::Actor* actor, bool player, bool inTask) {
    if (in.wispMode || !in.shape) return;
    const auto& c = Cfg();
    if (player) hsp::length::NoteHair(in.name);
    const bool allowed = c.enabled && c.hairLength && (player || in.npcLength) && !hsp::HairLengthOffHas(c.hairLengthOff, in.name);
    const float len = allowed ? CharStyle(in.actorID, hsp::length::Kind::kLength) : 0.0f;
    const bool safe = inTask || !g_fallbackActive;
    if (in.ext) {
        const char* why = !allowed ? "switched off" : (!hsp::ext::Alive(*in.ext) ? "the hair or its face node was rebuilt" : nullptr);

        if (!why && player && hsp::ext::PartsAsked(*in.ext) != std::uint32_t(std::clamp(c.hairLengthSlots, 1, 4)))
            why = "the number of strands made longer was changed";
        if (!why && hsp::ext::LivelyAsked(*in.ext) != c.hairLengthLively) why = "livelier movement was switched";
        if (!why) {
            hsp::ext::Maintain(*in.ext, actor, in.sim, HangParamsFor(len, in.actorID));
            if (len <= 0.0f && hsp::ext::LengthNow(*in.ext) <= 1e-3f) why = "the length is 0";
        }
        if (why) {
            hsp::ext::Detach(std::move(in.ext), why, safe);
            in.extNextTry = g_frame + ((len > 0.0f && allowed) ? 1u : 30u);
        } else {
            ExtShellMaintain(in, actor, safe);
            if (hsp::ext::PartsPending(*in.ext)) {
                if (safe) {
                    for (int k = 0; k < 2 && hsp::ext::PartsPending(*in.ext); ++k)
                        ExtAttachMore(in, actor, player);
                } else {
                    QueueLayersAttach();
                }
            }
        }
        return;
    }
    if (len <= 0.0f || !actor || g_frame < in.extNextTry || in.extSupported == 0) return;

    if (!safe) { QueueLayersAttach(); return; }
    std::uint32_t head = 0;
    RE::NiAVObject* headNode = nullptr;
    for (std::size_t b = 0; b < in.bones.size(); ++b)
        if (in.bones[b] && in.bones[b]->name == "NPC Head [Head]") { head = std::uint32_t(b); headNode = in.bones[b].get(); break; }
    if (!headNode) { in.extNextTry = g_frame + 600; return; }
    const hs::M34 skinToHead = ToM34(in.skinToBone[head]);
    if (in.extSupported < 0) {
        float share = 0.0f;
        const hs::HangMarks* marks = hsp::ext::MarksFor(in.name);
        in.extSupported = hs::Hang::hairSupported(in.sim, skinToHead, &share, marks) ? 1 : 0;
        spdlog::info("hair length: '{}' ({:08X}) {} ({:.0f}% of its strands grow{})", in.name, in.actorID,
                     in.extSupported ? "can be made longer" : "has nothing that grows: the length is ignored", share * 100.0f,
                     marks ? (marks->mode == 1 ? "; marked: all" : marks->mode == 2 ? "; marked: none" :
                              marks->strands == in.sim.layout().strands ? "; with the user's marks" :
                              "; THE USER'S MARKS ARE FOR ANOTHER STRAND COUNT AND ARE IGNORED: run apply_marks.py again") : "");
        if (!in.extSupported) return;
    }
    if (const int uv = ReadHairUv(in); uv != 0) {
        if (uv > 0) { in.extNextTry = g_frame + 1; return; }
        spdlog::info("hair length: '{}' ({:08X}): the hair's texture coordinates cannot be read: no added length for this hair", in.name, in.actorID);
        in.extSupported = 0;
        return;
    }
    hsp::ext::AttachIn ai = ExtAttachInFor(in, actor, player, headNode, head, len);

    auto* root = actor->Get3D(false);
    if (!root || root != in.root3d || !InTree(in.shape.get(), root) || !InTree(headNode, root)) return;
    ai.attachAll = player;
    std::string why;
    bool final = false;
    in.ext = hsp::ext::TryAttach(ai, why, &final);
    if (in.ext) {
        if (!player) in.npcWarm = 12;
        hsp::ext::Maintain(*in.ext, actor, in.sim, ai.params);
        ExtShellMaintain(in, actor, safe);
        return;
    }
    if (final) {
        spdlog::info("hair length: not attached to '{}' ({:08X}): {} (not tried again for this hair)", in.name, in.actorID, why);
        in.extSupported = 0;
        return;
    }

    const bool soon = ++in.extTries <= 8;
    if (!soon || in.extTries == 1)
        spdlog::info("hair length: not attached to '{}' ({:08X}): {} (next try in {})", in.name, in.actorID, why, soon ? "half a second" : "~10 s");
    in.extNextTry = g_frame + (soon ? 30 : 600);
}
void PresentExtensions(Instance& in) {
    if (!in.ext) return;
    hsp::ext::SetSafePoint(!g_fallbackActive);
    SplitSync(in);
    hsp::ext::Present(*in.ext, LayersD3D(), in.split.get());
    SyncExtTrim(in);
    if (in.gpuActive) hsp::ext::UpdateGpu(*in.ext, true, HairGpuStyle(in), &in.sim);
}
void ExtQueue(Instance& in) {
    if (in.ext) hsp::ext::Prepare(*in.ext, LayersD3D());
}
void ExtSync(Instance& in, float dt, const hs::Params& p, const hs::FrameInput& fi) {
    if (!in.ext) return;
    hsp::ext::SetSafePoint(!g_fallbackActive);
    if (!fi.tailBundle) hsp::ext::Prepare(*in.ext, LayersD3D());
    hsp::ext::Run(*in.ext, in.sim, in.mats, dt, p, fi, in.split.get());
    hsp::ext::Present(*in.ext, LayersD3D(), in.split.get());
    SyncExtTrim(in);
    if (in.gpuActive) hsp::ext::UpdateGpu(*in.ext, true, HairGpuStyle(in), &in.sim);
}

void EarSyncAndLog(Instance& in, RE::Actor* actor) {
    if (in.wispMode || !in.shape) return;
    const std::uint32_t v = in.sim.headFixVersion();
    if (v == in.earLogged) { in.earWaitFrom = 0; return; }
    const bool childrenReady = in.layers && in.layers->earVersion == v;
    if (in.layers && !childrenReady) {
        if (!in.earWaitFrom) in.earWaitFrom = g_frame ? g_frame : 1;
        if (g_frame - in.earWaitFrom < 600) return;
    }
    in.earLogged = v;
    in.earWaitFrom = 0;
    const auto& es = in.sim.earStats();
    if (!es.on) return;
    const hs::StrandSim::EarStats ch = childrenReady ? in.layers->earStats : hs::StrandSim::EarStats{};
    if (!es.points && !ch.points) return;
    const char* who = actor ? actor->GetName() : nullptr;
    spdlog::info("ear rule for '{}' ('{}'): {} strands touch the ear ({} kept from the lift); hidden: {} main points on {} strands ({} whole), "
                 "{}; {:.1f} ms",
                 who ? who : "", in.name, es.gated, es.held, es.points, es.strands, es.whole,
                 childrenReady ? std::format("{} child points on {} children ({} whole)", ch.points, ch.strands, ch.whole)
                               : std::string(in.layers ? "extra layers not evaluated yet" : "no extra layers"),
                 es.ms + ch.ms);
}

hs::V3* LayersCentres(Instance& in) { return in.layers ? hsp::layers::DrawnCentres(*in.layers, in.sim.layout()) : nullptr; }
void LayersAfterWrite(Instance& in) {
    if (!in.layers) return;
    hsp::layers::SetSafePoint(!g_fallbackActive);

    hsp::layers::Present(*in.layers, LayersD3D(), &in.mats, &in.sim);
}
void LayersQueue(Instance& in) {
    if (in.layers) hsp::layers::Prepare(*in.layers, LayersD3D());
}
void LayersSync(Instance& in, const hs::Params& p) {
    if (!in.layers) return;
    hsp::layers::Prepare(*in.layers, LayersD3D());
    LayerTails(in);
    hsp::layers::Run(*in.layers, in.sim, in.mats, p, true);
    hsp::layers::Present(*in.layers, LayersD3D());
}

std::unordered_map<std::string, std::string> g_layoutCache;

std::string LayoutFromNif(const std::string& model) {
    if (auto it = g_layoutCache.find(model); it != g_layoutCache.end()) return it->second;
    std::string tag;
    std::filesystem::path p = std::filesystem::path("Data") / "Meshes" / model;
    std::ifstream f(p, std::ios::binary);
    if (f) {
        std::string data(std::size_t(1) << 20, ' ');
        f.read(data.data(), std::streamsize(data.size()));
        data.resize(std::size_t(f.gcount()));
        const auto pos = data.find("v1;points=");
        if (pos != std::string::npos) {
            std::uint32_t len = 0;
            if (pos >= 4) std::memcpy(&len, data.data() + pos - 4, 4);
            if (len >= 10 && len <= 200 && pos + len <= data.size()) {
                tag = data.substr(pos, len);
            } else {
                size_t e = pos;
                while (e < data.size() && e - pos < 200 && data[e] >= 0x20 && data[e] < 0x7F) ++e;
                tag = data.substr(pos, e - pos);
            }
        }
    }
    spdlog::info("hair mesh '{}': {}", model, f ? (tag.empty() ? std::string("no strand layout tag") : "layout '" + tag + "'") : std::string("not found as a loose file"));
    g_layoutCache[model] = tag;
    return tag;
}

std::string g_discoverSig;
std::chrono::steady_clock::time_point g_discoverLogAt{};

std::string NodeName(const RE::NiAVObject* o) {
    const char* n = o ? o->name.c_str() : nullptr;
    return (n && *n) ? std::string(n) : std::string("(unnamed)");
}

std::string ParentChain(RE::NiAVObject* o, const void* root) {
    std::string s;
    for (int d = 0; o && d < 10; ++d, o = o->parent) {
        if (!s.empty()) s += " < ";
        s += std::format("'{}'{}", NodeName(o), o->GetAppCulled() ? " (culled)" : "");
        if (o == root) return s + " = 3D root";
    }
    return s + (o ? " < ..." : " (not under the 3D root)");
}

void ListGeometry(RE::NiAVObject* obj, int depth, std::unordered_set<RE::NiAVObject*>& seen, std::string& out, int& n) {
    if (!obj || depth > 16 || n >= 24 || !seen.insert(obj).second) return;
    if (auto* g = obj->AsGeometry()) {
        auto* tri = g->AsTriShape();
        out += std::format("{}'{}' {} {} v{}", n ? ", " : "", NodeName(g), g->AsDynamicTriShape() ? "dynamic" : "static",
                           tri ? tri->GetTrishapeRuntimeData().vertexCount : 0u, g->GetAppCulled() ? " culled" : "");
        ++n;
        return;
    }
    if (auto* node = obj->AsNode())
        for (auto& c : node->GetChildren()) ListGeometry(c.get(), depth + 1, seen, out, n);
}

auto& g_nativeLockHides = *new std::vector<RE::NiPointer<RE::BSDynamicTriShape>>();

void SyncNativeLocks(RE::PlayerCharacter* player) {
    auto* npc = player && Cfg().helmetHair && g_instances.empty() ? player->GetActorBase() : nullptr;
    auto* hair = npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair) : nullptr;
    const char* path = hair ? hair->GetModel() : nullptr;
    const char* line = nullptr;
    if (path && !_stricmp(path, R"(Actors\Character\Character Assets\Hair\MaleRedGuardHair05.nif)"))
        line = R"(Actors\Character\Character Assets\Hair\MaleRedGuardHair05_hairline.nif)";
    else if (path && !_stricmp(path, R"(Actors\Character\Character Assets\Hair\MaleRedGuardHair08.nif)"))
        line = R"(Actors\Character\Character Assets\Hair\MaleRedGuardHair08_hairline.nif)";

    std::vector<RE::BSDynamicTriShape*> wanted;
    if (line && LayoutFromNif(path).empty() && hsp::helmet::VisibleHairHelmet(player, Cfg())) {
        auto* root = player->Get3D(false);
        auto add = [&](RE::BGSHeadPart* part) {
            if (!root || !part->formEditorID.c_str() || !*part->formEditorID.c_str()) return;
            auto* obj = root->GetObjectByName(part->formEditorID);
            if (auto* shape = obj ? obj->AsDynamicTriShape() : nullptr) wanted.push_back(shape);
        };
        add(hair);
        for (auto* extra : hair->extraParts) {
            const char* model = extra ? extra->GetModel() : nullptr;
            if (model && !_stricmp(model, line) && LayoutFromNif(model).empty()) add(extra);
        }
    }
    auto& hidden = g_nativeLockHides;
    for (auto it = hidden.begin(); it != hidden.end();) {
        auto* shape = it->get();
        if (std::find(wanted.begin(), wanted.end(), shape) == wanted.end()) {
            if (shape->GetAppCulled()) shape->SetAppCulled(false);
            spdlog::info("helmet: released native hair '{}'", NodeName(shape));
            it = hidden.erase(it);
        } else {
            if (!shape->GetAppCulled()) shape->SetAppCulled(true);
            ++it;
        }
    }
    for (auto* shape : wanted) {
        if (shape->GetAppCulled()) continue;
        hidden.emplace_back(shape);
        shape->SetAppCulled(true);
        spdlog::info("helmet: hid native hair '{}' under visible helmet", NodeName(shape));
    }
}

void Discover(RE::PlayerCharacter* player) {
    auto* root = player->Get3D(false);
    auto* face = player->GetFaceNodeSkinned();
    auto* hairObj = player->GetHeadPartObject(RE::BGSHeadPart::HeadPartType::kHair);
    std::vector<RE::BSDynamicTriShape*> shapes;
    std::unordered_set<RE::NiAVObject*> seen;
    if (hairObj) CollectShapes(hairObj, 0, seen, shapes);
    if (face) CollectShapes(face, 0, seen, shapes);

    std::vector<RE::BGSHeadPart*> parts;
    auto* npc = player->GetActorBase();
    if (auto* hp = npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair) : nullptr) {
        parts.push_back(hp);
        for (auto* x : hp->extraParts) if (x) parts.push_back(x);
    }

    std::vector<std::pair<std::string, RE::NiAVObject*>> byName;
    std::vector<std::pair<std::string, std::string>> tags;
    for (auto* part : parts) {
        const char* edid = part->formEditorID.c_str();
        if (root && edid && *edid) {
            if (auto* o = root->GetObjectByName(part->formEditorID)) {
                byName.emplace_back(edid, o);
                CollectShapes(o, 0, seen, shapes);
            }
        }
        const char* model = part->GetModel();
        if (!model || !*model) continue;
        std::string t = LayoutFromNif(model);
        if (!t.empty()) tags.emplace_back(model, std::move(t));
    }

    std::string result;
    if (parts.empty()) result = "the player has no hair head part";
    else if (tags.empty()) result = "the hair head part has no strand layout (not converted)";
    for (const auto& [model, tag] : tags) {
        hs::Layout L;
        std::string why;
        if (!hs::parseLayout(tag, L, why)) { result = "bad layout tag: " + why; continue; }
        const std::uint32_t want = L.strands * L.points * 2 + L.extra;
        bool matched = false;
        for (auto* s : shapes) {
            if (s->GetTrishapeRuntimeData().vertexCount != want) continue;
            matched = true;
            bool have = false;
            for (auto& i : g_instances) have |= i->shape.get() == s;
            if (have) { result = "attached"; break; }
            if (auto inst = TryAttach(player, s, tag, model, true, why)) {
                result = "attached";
                g_instances.push_back(std::move(inst));
                break;
            }
            result = std::format("not attaching to '{}': {}", NodeName(s), why);
        }
        if (!matched && result.empty()) result = std::format("no dynamic shape with {} vertices for '{}'", want, model);
    }

    auto* cam = RE::PlayerCamera::GetSingleton();
    const bool firstPerson = cam && cam->IsInFirstPerson();
    std::string sig = std::format("{}|{}|{}|{}|{}|", static_cast<const void*>(root), static_cast<const void*>(face),
                                  static_cast<const void*>(hairObj), g_instances.size(), result);
    for (auto* s : shapes) sig += std::format("{}:{};", static_cast<const void*>(s), s->GetTrishapeRuntimeData().vertexCount);
    if (g_instances.empty()) sig += firstPerson ? "1p" : "3p";
    const auto now = std::chrono::steady_clock::now();
    if (g_loggedNone && (sig == g_discoverSig || now - g_discoverLogAt < std::chrono::seconds(1))) return;
    g_loggedNone = true;
    g_discoverSig = std::move(sig);
    g_discoverLogAt = now;
    spdlog::info("discover: {}; {} strand hair(s) attached, {} person, 3D root {}, face node {}{}, hair object {}, "
                 "{} strand layout(s), {} dynamic shape(s) found",
                 result.empty() ? std::string("no result") : result, g_instances.size(), firstPerson ? "first" : "third",
                 static_cast<const void*>(root), static_cast<const void*>(face),
                 face && face->GetAppCulled() ? " (culled)" : "", static_cast<const void*>(hairObj), tags.size(), shapes.size());
    if (hairObj) spdlog::info("  hair object chain: {}", ParentChain(hairObj, root));
    for (const auto& [edid, o] : byName)
        if (o != hairObj) spdlog::info("  '{}' by EditorID under the 3D root: {}", edid, ParentChain(o, root));
    std::unordered_set<RE::NiAVObject*> listed;
    std::string geo;
    int n = 0;
    if (face) ListGeometry(face, 0, listed, geo, n);
    if (hairObj) ListGeometry(hairObj, 0, listed, geo, n);
    for (const auto& [edid, o] : byName) ListGeometry(o, 0, listed, geo, n);
    spdlog::info("  geometry on the head: {}", n ? geo : std::string("none"));
}

std::chrono::steady_clock::time_point g_pollUntil{}, g_pollStart{}, g_lastPoll{};
std::string g_pollWhy;
bool g_pollSawNone = false;
std::uint32_t g_headSerialSeen = 0;

void StartReattachPoll(const std::string& why) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= g_pollUntil) {
        g_pollStart = now;
        g_pollSawNone = false;
    }
    g_pollUntil = now + std::chrono::seconds(10);
    g_pollWhy = why;
    g_loggedNone = false;
    spdlog::info("re-attach: looking for the hair every 200 ms for 10 s ({})", why);
}

enum class PlayerHairStart { pending, loading, normal };
std::atomic<PlayerHairStart> g_playerHairStart{PlayerHairStart::pending};

void PollDiscover(RE::PlayerCharacter* player) {
    auto phase = g_playerHairStart.load();
    if (phase == PlayerHairStart::loading) return;
    if (phase == PlayerHairStart::pending) {
        auto* root = player ? player->Get3D(false) : nullptr;
        if (!root) return;
        auto* face = player->GetFaceNodeSkinned();
        if (!g_instances.empty() || (face && InTree(face, root))) {
            if (!g_playerHairStart.compare_exchange_strong(phase, PlayerHairStart::normal)) return;
            if (g_instances.empty()) {
                if (std::chrono::steady_clock::now() >= g_pollUntil)
                    StartReattachPoll("initial player face");
                g_lastPoll = {};
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const bool window = now < g_pollUntil;
    if (window && g_instances.empty()) g_pollSawNone = true;
    const bool due = (window && g_instances.empty())
        ? (g_fallbackRaceMenu || now - g_lastPoll >= std::chrono::milliseconds(200))
        : (g_frame % 30 == 0);
    if (due) {
        g_lastPoll = now;
        Discover(player);
    }
    if (g_pollUntil.time_since_epoch().count() == 0) return;
    const double ms = std::chrono::duration<double, std::milli>(now - g_pollStart).count();
    if (g_pollSawNone && !g_instances.empty()) {
        spdlog::info("re-attach: hair attached {:.0f} ms after the start of the wait ({})", ms, g_pollWhy);
        g_pollUntil = {};
    } else if (!window) {
        if (g_instances.empty())
            spdlog::info("re-attach: no strand hair {:.0f} ms after {} (see the discover lines); looking every 30 frames again", ms, g_pollWhy);
        g_pollUntil = {};
    }
}

void ApplyPanelChanges() {
    hsp::menu::Pending pend;
    if (!hsp::menu::Consume(pend)) return;
    auto& cfg = Cfg();
    const bool prevHelmetHair = cfg.helmetHair;
    const bool prevHelmetNPCs = cfg.helmetHairNPCs;
    if (cfg.seranaHair != pend.cfg.seranaHair)
        spdlog::info("Serana hair: braids {}", pend.cfg.seranaHair ? "on" : "off");
    const int prevHoodMode = cfg.helmetHoodMode;
    const float prevMargin = cfg.helmetMargin;
    const float prevFeather = cfg.helmetRimFeather;
    const float prevSlope = cfg.helmetRimSlope;
    cfg = std::move(pend.cfg);
    hsp::gpu::Options(cfg.enabled && cfg.gpuHair, cfg.gpuNpcs);
    if (!cfg.enabled && !g_instances.empty()) DetachAll(true);
    const bool helmetChanged = prevHelmetHair != cfg.helmetHair || prevHelmetNPCs != cfg.helmetHairNPCs ||
                               prevHoodMode != cfg.helmetHoodMode || prevMargin != cfg.helmetMargin ||
                               prevFeather != cfg.helmetRimFeather || prevSlope != cfg.helmetRimSlope;
    if (!cfg.enabled || !cfg.helmetHair) {
        for (auto& i : g_instances) if (!i->wispMode && i->sim.hasHelmetFit()) i->sim.clearHelmetFit();
        hsp::helmet::ResetAll(true);
    } else if (helmetChanged) {
        hsp::helmet::MarkAllDirty();
    }
    hsp::render::SetTestLines(cfg.testLines);
    hsp::render::SetMotionVectors({cfg.hairMotionVectors, cfg.hairMVDebug});
    PushCoatSettings();
    hsp::length::SetDefault(cfg.hairLengthDefault);
    hsp::length::SetDefault(hsp::length::Kind::kVariation, cfg.hairLengthVariationDefault);
    hsp::length::SetDefault(hsp::length::Kind::kTaper, cfg.hairLengthTaperDefault);
    hsp::length::SetDefault(hsp::length::Kind::kCurl, cfg.hairCurlDefault);
    hsp::length::SetDefault(hsp::length::Kind::kGrease, cfg.hairGreaseDefault);
    for (auto& i : g_instances) if (!i->wispMode) ApplyMobility(*i);

    for (auto& i : g_instances) {
        i->peakTip = 0;
        i->lookDirty = true;
        for (auto& part : i->extraLooks) part.lookDirty = true;
    }
}

bool EndsWith(const char* s, const std::string& tail) {
    if (!s) return false;
    const std::size_t n = std::strlen(s);
    return n >= tail.size() && std::memcmp(s + n - tail.size(), tail.data(), tail.size()) == 0;
}

RE::NiTransform ToNi(const hs::M34& m) {
    RE::NiTransform t;
    const float det = m.m[0][0] * (m.m[1][1] * m.m[2][2] - m.m[1][2] * m.m[2][1]) - m.m[0][1] * (m.m[1][0] * m.m[2][2] - m.m[1][2] * m.m[2][0]) +
                      m.m[0][2] * (m.m[1][0] * m.m[2][1] - m.m[1][1] * m.m[2][0]);
    const float s = (std::isfinite(det) && det > 1e-9f) ? std::cbrt(det) : 1.0f;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) t.rotate.entry[i][j] = m.m[i][j] / s;
    t.translate = {m.m[0][3], m.m[1][3], m.m[2][3]};
    t.scale = s;
    return t;
}

std::unique_ptr<Instance> TryAttachWisp(RE::Actor* actor, RE::BSDynamicTriShape* shape, const hs::Layout& layout,
                                        const std::string& model, std::string& why) {
    auto& geom = shape->GetGeometryRuntimeData();
    auto* skinInst = geom.skinInstance.get();
    if (!skinInst || !skinInst->skinData || !skinInst->bones) { why = "not skinned"; return nullptr; }
    auto* skinData = skinInst->skinData.get();
    const std::uint32_t nb = skinData->GetBoneCount();
    if (nb == 0 || nb > 512) { why = "bad bone count"; return nullptr; }
    if (!skinData->GetBoneDataAddress(0)) { why = "missing bone transforms"; return nullptr; }
    const std::uint32_t nv = layout.strands * layout.points * 2;
    if (shape->GetTrishapeRuntimeData().vertexCount != nv) { why = "vertex count does not match the tag"; return nullptr; }

    auto inst = std::make_unique<Instance>();
    inst->wispMode = true;
    inst->shape = RE::NiPointer<RE::BSDynamicTriShape>(shape);
    inst->root3d = actor->Get3D(false);
    inst->actorID = actor->GetFormID();
    inst->name = shape->name.c_str() ? shape->name.c_str() : "";
    inst->bones.resize(nb);
    inst->skinToBone.resize(nb);
    inst->mats.resize(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* node = skinInst->bones[b];
        if (!node) { why = "null bone " + std::to_string(b); return nullptr; }
        inst->bones[b] = RE::NiPointer<RE::NiAVObject>(node);
        inst->skinToBone[b] = skinData->GetBoneDataSkinToBone(b);
    }

    std::filesystem::path side = std::filesystem::path("Data") / "Meshes" / model;
    side.replace_extension(".hsw");
    if (!hs::loadWispRig(side.string(), inst->rig, why)) return nullptr;
    auto& rig = inst->rig;

    auto find = [&](const std::string& tail) -> std::int32_t {
        for (std::uint32_t b = 0; b < nb; ++b) if (EndsWith(inst->bones[b]->name.c_str(), tail)) return std::int32_t(b);
        return -1;
    };
    inst->cardSkinIdx.resize(rig.cardBones.size());
    for (std::size_t k = 0; k < rig.cardBones.size(); ++k) {
        inst->cardSkinIdx[k] = find(rig.cardBones[k]);
        if (inst->cardSkinIdx[k] < 0) { why = "card bone '" + rig.cardBones[k] + "' not in the skin"; return nullptr; }
    }
    const std::size_t NB = std::size_t(rig.wisps) * rig.bones;
    inst->wispNodes.resize(NB);
    inst->wispBindLocal.resize(NB);
    std::size_t missing = 0;
    for (std::uint32_t w = 0; w < rig.wisps; ++w)
        for (std::uint32_t b = 0; b < rig.bones; ++b) {
            const std::int32_t i = find(hs::wispBoneName(w, b));
            const std::size_t k = std::size_t(w) * rig.bones + b;
            if (i < 0) { ++missing; continue; }
            inst->wispNodes[k] = inst->bones[i];
            inst->wispBindLocal[k] = inst->bones[i]->local;
        }
    if (missing) { why = std::to_string(missing) + " of " + std::to_string(NB) + " wisp bones are not in the skin"; return nullptr; }

    inst->cardMats.resize(rig.cardBones.size());
    for (std::size_t k = 0; k < rig.cardBones.size(); ++k) {
        const auto b = std::size_t(inst->cardSkinIdx[k]);
        inst->cardMats[k] = ToM34(inst->bones[b]->world * inst->skinToBone[b]);
    }
    if (!hs::initWispSim(rig, inst->sim, why)) return nullptr;

    float worst = 0;
    for (std::uint32_t w = 0; w < rig.wisps; ++w)
        for (std::uint32_t b = 0; b < rig.bones; ++b) {
            const auto& sk = rig.cardSkin[std::size_t(w) * rig.points + rig.boneStart[b]];
            hs::M34 M = hs::M34::zero();
            for (int k = 0; k < 4; ++k) if (sk.w[k] > 0) M.addScaled(inst->cardMats[sk.bone[k]], sk.w[k]);
            const hs::V3 want = M.point(rig.bindO[std::size_t(w) * rig.bones + b]);
            const auto& got = inst->wispNodes[std::size_t(w) * rig.bones + b]->world.translate;
            worst = std::max(worst, hs::len(want - hs::V3{got.x, got.y, got.z}));
        }
    auto* p0 = inst->wispNodes[0]->parent;
    spdlog::info("attached (wisp bones) to '{}' on {:08X}: {} strands, {} wisps x {} bones; first wisp bone '{}' under '{}'; "
                 "largest distance of a wisp bone from where the card puts it: {:.2f} units (FSMP may still be settling)",
                 inst->name, actor->GetFormID(), layout.strands, rig.wisps, rig.bones, inst->wispNodes[0]->name.c_str(),
                 p0 && p0->name.c_str() ? p0->name.c_str() : "(none)", worst);
    return inst;
}

void StepWisp(Instance& in, float dt, const hs::FrameInput& frameIn) {
    auto& rig = in.rig;
    for (std::size_t k = 0; k < rig.cardBones.size(); ++k) {
        const auto b = std::size_t(in.cardSkinIdx[k]);
        in.cardMats[k] = ToM34(in.bones[b]->world * in.skinToBone[b]);
    }
    in.sim.step(in.cardMats, dt, Cfg().p, frameIn);
    hs::computeWispBones(rig, in.sim, in.cardMats, in.sim.stats().drawScale, in.boneWorld);
    for (std::size_t k = 0; k < in.wispNodes.size(); ++k) {
        auto* node = in.wispNodes[k].get();
        if (!node || !node->parent) continue;
        const RE::NiTransform world = ToNi(in.boneWorld[k]);
        node->local = node->parent->world.Invert() * world;
        node->world = world;
    }
}

void RestoreWisp(Instance& in) {
    for (std::size_t k = 0; k < in.wispNodes.size(); ++k) {
        auto* node = in.wispNodes[k].get();
        if (!node) continue;
        node->local = in.wispBindLocal[k];
        if (node->parent) node->world = node->parent->world * node->local;
    }
}

float g_windNow = 0;
hsp::world::Frame g_world;
double g_dtSum = 0;
float g_lastAir = 0;
hs::V3 ReadWind(RE::PlayerCharacter* player) {
    constexpr float kScale = 140.0f;
    auto* cell = player->GetParentCell();
    auto* sky = RE::Sky::GetSingleton();
    const bool indoors = (cell && cell->IsInteriorCell()) || !sky || sky->mode.get() == RE::Sky::Mode::kInterior;
    if (indoors) return {0.0f, Cfg().indoorBreeze * kScale, 0.0f};
    const float sp = hs::weatherShare(sky->windSpeed);
    const float a = std::isfinite(sky->windAngle) ? sky->windAngle : 0.0f;
    return {std::sin(a) * sp * kScale, std::cos(a) * sp * kScale, 0.0f};
}

struct NpcSlot {
    RE::BGSHeadPart* editorPart = nullptr;
    hs::M34 solvedHead;
    std::uint32_t solvedHeadFrame = 0;
    RE::ObjectRefHandle handle;
    RE::FormID formID = 0;
    std::string label;
    const void* root3d = nullptr;
    const void* face = nullptr;
    std::unique_ptr<Instance> inst;
    bool swapped = false;
    bool cardCulled0 = false;
    bool wig = false;
    RE::NiPointer<RE::NiObject> cloneRoot;
    RE::NiPointer<RE::NiNode> cardParent;
    RE::NiPointer<RE::NiAVObject> card;
    std::string cardName;
    std::vector<RE::NiPointer<RE::NiNode>> ownBones;
    hsp::world::BodyCache body;
    std::vector<hs::Capsule> cols;
    std::vector<hs::Plane> planes;
    std::size_t bodyCount = 0;
    float pad = 0;
    std::uint32_t padFrame = 0;
    float wet = 0;
    float look = 0;
    float accDt = 0;
    float dist = 0;
    bool priority = false, onScreen = true;
    std::chrono::steady_clock::time_point lastOnScreen{};
    std::chrono::steady_clock::time_point outOfRange{};
    std::chrono::steady_clock::time_point joined{};
    RE::NiPointer<RE::NiAVObject> headNode;
    int rank = 0;
    std::uint32_t stride = 1;
    std::string why;
    double workerMsSum = 0;
    std::uint32_t steps = 0;
    float ownStaleMax = 0;
    std::uint32_t ownStaleFrames = 0;

    bool pinned = false;
    bool gameHides = true;
    bool seranaBraids = false;
    bool selfHidden = false;

    struct Piece { RE::NiPointer<RE::NiAVObject> obj; std::string name; bool culled0 = false; bool known = false; };
    std::vector<Piece> hiddenPieces;
    std::vector<Piece> keptPieces;

    struct Added { RE::NiPointer<RE::NiObject> cloneRoot; RE::NiPointer<RE::BSGeometry> shape; std::vector<RE::NiPointer<RE::NiAVObject>> bones; };
    std::vector<Added> addedPieces;
    bool matchedLine = false;

    int fadeDir = 0;
    std::chrono::steady_clock::time_point fadeStart{};
    float fadeWritten = 1.0f;
    bool leaving = false;
    RE::NiPointer<RE::NiAlphaProperty> cardAlpha0;
    RE::NiPointer<RE::NiAlphaProperty> cardAlphaMine;
    std::uint8_t cardThr0 = 0;
};
auto& g_npcs = *new std::vector<std::unique_ptr<NpcSlot>>();
auto& g_npcGrave = *new std::vector<std::unique_ptr<NpcSlot>>();
std::size_t g_playerCols = 0;
std::vector<hsp::world::HairZone> g_hairZones;
std::atomic<bool> g_npcTaskQueued{false};
RE::TESFaction* g_ostimFactions[2]{};
struct NpcRetry { std::uint32_t frame = 0; std::string why; };
std::unordered_map<RE::FormID, NpcRetry> g_npcRetry;
struct Proto {
    RE::NiPointer<RE::NiNode> root;
    std::uint32_t lastUse = 0;
    bool triRead = false;
    std::vector<std::int16_t> skinny;
    float skinnyScale = 0;
    std::string triNote;
};
auto& g_protos = *new std::unordered_map<std::string, Proto>();

RE::Actor* NpcActor(const NpcSlot& s) {
    auto ref = s.handle.get();
    return ref ? ref->As<RE::Actor>() : nullptr;
}

bool InTree(RE::NiAVObject* o, const void* root) {
    for (int d = 0; o && d < 64; ++d, o = o->parent)
        if (o == root) return true;
    return false;
}

bool NpcAlive(const NpcSlot& s) {
    auto* a = NpcActor(s);
    if (!a || a->Get3D(false) != s.root3d || !s.inst || !s.inst->shape) return false;
    if (static_cast<const void*>(a->GetFaceNodeSkinned()) != s.face) return false;

    if (s.wig && !(s.card && InTree(s.card.get(), s.root3d))) return false;
    return InTree(s.inst->shape.get(), s.root3d);
}

bool NpcTreeLive(const NpcSlot& s) {
    auto* a = NpcActor(s);
    auto* root = a ? a->Get3D(false) : nullptr;
    if (!root) return false;

    if (s.swapped) return s.cardParent && InTree(s.cardParent.get(), root);
    return root == s.root3d && s.inst && s.inst->shape && InTree(s.inst->shape.get(), root);
}

bool NpcBonesIntact(const NpcSlot& s) {
    if (!s.swapped || !s.inst || !s.inst->shape) return true;
    auto* skin = s.inst->shape->GetGeometryRuntimeData().skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms) return false;
    const std::uint32_t nb = skin->skinData->GetBoneCount();
    if (nb != s.inst->bones.size()) return false;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* ours = s.inst->bones[b].get();
        if (skin->bones[b] != ours || !ours || skin->boneWorldTransforms[b] != &ours->world) return false;
    }
    return true;
}

RE::BSDynamicTriShape* FirstDynShape(RE::NiAVObject* o, int depth = 0) {
    if (!o || depth > 12) return nullptr;
    if (auto* d = o->AsDynamicTriShape()) return d;
    if (auto* n = o->AsNode())
        for (auto& c : n->GetChildren())
            if (auto* r = FirstDynShape(c.get(), depth + 1)) return r;
    return nullptr;
}

Proto* LoadProto(const std::string& model, std::string& why) {
    if (auto it = g_protos.find(model); it != g_protos.end()) { it->second.lastUse = g_frame; return &it->second; }
    if (g_protos.size() >= 8) {
        auto old = std::min_element(g_protos.begin(), g_protos.end(), [](const auto& a, const auto& b) { return a.second.lastUse < b.second.lastUse; });
        g_protos.erase(old);
    }
    RE::BSModelDB::DBTraits::ArgsType args{};
    RE::NiPointer<RE::NiNode> root;
    const auto c0 = std::chrono::steady_clock::now();
    auto rc = RE::BSModelDB::Demand(model.c_str(), root, args);
    if (rc != RE::BSResource::ErrorCode::kNone || !root) {
        const std::string withPrefix = "meshes\\" + model;
        rc = RE::BSModelDB::Demand(withPrefix.c_str(), root, args);
    }
    if (rc != RE::BSResource::ErrorCode::kNone || !root) { why = std::format("could not load '{}' (error {})", model, int(rc)); return nullptr; }
    spdlog::info("NPC strands: loaded '{}' in {:.1f} ms", model, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count());
    auto& pr = g_protos[model];
    pr = Proto{};
    pr.root = std::move(root);
    pr.lastUse = g_frame;
    return &pr;
}

void ReadSkinny(Proto& pr, const std::string& model) {
    pr.triRead = true;
    std::filesystem::path p = std::filesystem::path("Data") / "Meshes" / model;
    p.replace_extension(".strands.tri");
    std::ifstream f(p, std::ios::binary);
    if (!f) { pr.triNote = "no .strands.tri (weight morph skipped)"; return; }
    const std::vector<char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (d.size() < 64 || std::memcmp(d.data(), "FRTRI003", 8) != 0) { pr.triNote = "tri unreadable (weight morph skipped)"; return; }
    std::uint32_t h[14];
    std::memcpy(h, d.data() + 8, sizeof(h));
    const std::uint32_t nv = h[0], nt = h[1], nq = h[2], nuv = h[5], flags = h[6], nm = h[7], nmodv = h[9];
    if (nq || nmodv) { pr.triNote = "tri has quads or modifiers (weight morph skipped)"; return; }
    std::size_t o = 64 + std::size_t(nv) * 12 + std::size_t(nt) * 12;
    if (flags & 1u) o += std::size_t(nuv) * 8 + std::size_t(nt) * 12;
    for (std::uint32_t m = 0; m < nm && m < 1000; ++m) {
        if (o + 4 > d.size()) break;
        std::uint32_t ln = 0;
        std::memcpy(&ln, &d[o], 4);
        o += 4;
        if (ln > 256 || o + ln + 4 > d.size()) break;
        const std::string name(&d[o], strnlen(&d[o], ln));
        o += ln;
        float sc = 0;
        std::memcpy(&sc, &d[o], 4);
        o += 4;
        const std::size_t bytes = std::size_t(nv) * 6;
        if (o + bytes > d.size()) break;
        if (name == "SkinnyMorph") {
            if (!std::isfinite(sc)) break;
            pr.skinny.resize(std::size_t(nv) * 3);
            std::memcpy(pr.skinny.data(), &d[o], bytes);
            pr.skinnyScale = sc;
            return;
        }
        o += bytes;
    }
    pr.triNote = "tri has no SkinnyMorph";
}

std::string ApplySkinnyMorph(RE::BSDynamicTriShape* s, Proto& pr, const std::string& model, float weight) {
    if (!pr.triRead) ReadSkinny(pr, model);
    if (pr.skinny.empty()) return pr.triNote;
    const float k = 1.0f - std::clamp(std::isfinite(weight) ? weight : 50.0f, 0.0f, 100.0f) / 100.0f;
    if (k < 1e-4f) return std::format("weight {:.0f}: no weight morph needed", weight);
    auto& dyn = s->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (!dyn.dynamicData) return "no vertex data (weight morph skipped)";
    const std::uint32_t n = std::min<std::uint32_t>(std::uint32_t(pr.skinny.size() / 3), dyn.dataSize / 16u);
    auto* v = static_cast<float*>(dyn.dynamicData);
    const float f = pr.skinnyScale * k;
    for (std::uint32_t i = 0; i < n; ++i) {
        v[i * 4] += float(pr.skinny[i * 3]) * f;
        v[i * 4 + 1] += float(pr.skinny[i * 3 + 1]) * f;
        v[i * 4 + 2] += float(pr.skinny[i * 3 + 2]) * f;
    }
    return std::format("weight {:.0f}: SkinnyMorph x{:.2f}", weight, k);
}

std::string OwnMaterial(RE::BSGeometry* shape, RE::BSGeometry* card) {
    auto& g = shape->GetGeometryRuntimeData();
    auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(g.shaderProperty.get());
    auto* src = lp ? static_cast<RE::BSLightingShaderMaterialBase*>(lp->material) : nullptr;
    if (!src) return "no hair material";
    auto* nm = static_cast<RE::BSLightingShaderMaterialBase*>(src->Create());
    if (!nm) return "could not copy the hair material";
    nm->CopyMembers(src);
    std::string tint = card ? "untinted" : "own material";
    RE::BSLightingShaderMaterialBase* cm = nullptr;
    if (card) {
        auto* cp = netimmerse_cast<RE::BSLightingShaderProperty*>(card->GetGeometryRuntimeData().shaderProperty.get());
        cm = cp ? static_cast<RE::BSLightingShaderMaterialBase*>(cp->material) : nullptr;
    }
    if (cm && cm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint && nm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
        const auto t = static_cast<RE::BSLightingShaderMaterialHairTint*>(cm)->tintColor;
        static_cast<RE::BSLightingShaderMaterialHairTint*>(nm)->tintColor = t;
        tint = std::format("tint {:.2f} {:.2f} {:.2f}", t.red, t.green, t.blue);
    }
    lp->SetMaterial(nm, true);
    lp->SetupGeometry(shape);
    lp->FinishSetupGeometry(shape);
    nm->~BSLightingShaderMaterialBase();
    RE::free(nm);
    return tint;
}

struct WigInfo { std::string model, wigPath; RE::NiAVObject* part = nullptr; };
bool FindWig(RE::Actor* a, WigInfo& out) {
    const auto& bp = a ? a->GetBiped(false) : RE::BSTSmartPointer<RE::BipedAnim>{};
    if (!bp) return false;
    auto* npc = a->GetActorBase();
    const int sex = (npc && npc->GetSex() == RE::SEX::kFemale) ? 1 : 0;
    for (std::uint32_t k = 0; k < RE::BIPED_OBJECTS::kTotal; ++k) {
        const auto& o = bp->objects[k];
        if (!o.addon || !o.partClone) continue;
        const char* m = o.addon->bipedModels[sex].GetModel();
        if (!m || !*m) continue;
        std::string p = m;
        for (char& c : p) c = (c == '/') ? '\\' : char(std::tolower(static_cast<unsigned char>(c)));
        if (p.rfind("meshes\\", 0) == 0) p.erase(0, 7);
        const auto w = p.find("\\wigs\\");
        if (w == std::string::npos || p.find("\\hair\\") == std::string::npos) continue;
        std::string base = p.substr(0, w) + p.substr(w + 5);
        if (base.size() > 6 && base.ends_with(".nif") && base[base.size() - 6] == '_' && std::isdigit(static_cast<unsigned char>(base[base.size() - 5])))
            base.erase(base.size() - 6, 2);
        if (LayoutFromNif(base).empty()) continue;
        out.model = base;
        out.wigPath = p;
        out.part = o.partClone.get();
        return true;
    }
    return false;
}

struct WigSeen { std::uint32_t frame = 0; bool has = false; };
std::unordered_map<RE::FormID, WigSeen> g_wigSeen;
bool HasConvertedWig(RE::Actor* a) {
    auto& e = g_wigSeen[a->GetFormID()];
    if (e.frame == 0 || g_frame - e.frame > 120) {
        WigInfo w;
        e.has = FindWig(a, w);
        e.frame = g_frame ? g_frame : 1;
    }
    const bool has = e.has;
    if (g_wigSeen.size() > 512) g_wigSeen.clear();
    return has;
}
RE::BSGeometry* FirstGeometry(RE::NiAVObject* o, int depth = 0) {
    if (!o || depth > 12) return nullptr;
    if (auto* g = o->AsGeometry()) return g;
    if (auto* n = o->AsNode())
        for (auto& c : n->GetChildren())
            if (auto* r = FirstGeometry(c.get(), depth + 1)) return r;
    return nullptr;
}

std::string LowerName(const char* s) {
    std::string r = s ? s : "";
    for (char& c : r) c = char(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

void AddPartNames(RE::BGSHeadPart* hp, std::unordered_set<std::string>& out, int depth = 0) {
    if (!hp || depth > 4) return;
    const char* e = hp->formEditorID.c_str();
    if (e && *e) out.insert(LowerName(e));
    for (auto* x : hp->extraParts) AddPartNames(x, out, depth + 1);
}

bool NamedFacialHair(const std::string& nm) {
    static constexpr const char* kWords[] = {"brow", "beard", "lash", "mustache", "moustache", "stubble", "whisker",
                                             "goatee", "sideburn", "facialhair", "scar"};
    for (const char* w : kWords)
        if (nm.find(w) != std::string::npos) return true;
    return false;
}

bool IsHairTint(RE::BSGeometry* g) {
    auto* lp = g ? netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().shaderProperty.get()) : nullptr;
    auto* m = lp ? static_cast<RE::BSLightingShaderMaterialBase*>(lp->material) : nullptr;
    return m && m->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint;
}

struct ReplacedHair {
    RE::BSGeometry* card = nullptr;
    struct Other { RE::NiAVObject* obj; bool known; };
    std::vector<Other> others;
    bool byRecord = false;
    std::string how;
};

void FindReplacedHair(RE::Actor* a, RE::NiAVObject* face, RE::TESNPC* npc, RE::BGSHeadPart* hpRec, RE::BGSHeadPart* hpOvr,
                      ReplacedHair& out, bool braids) {
    out = ReplacedHair{};
    std::unordered_set<std::string> recParts, keep, claimed;
    AddPartNames(hpRec, recParts);
    if (braids) AddPartNames(hsp::npchair::SeranaLine(), keep);
    else for (auto* x : hpOvr->extraParts) AddPartNames(x, keep);
    const std::string recName = hpRec ? LowerName(hpRec->formEditorID.c_str()) : std::string();
    const std::string ovrName = LowerName(hpOvr->formEditorID.c_str());
    if (npc && npc->headParts)
        for (std::int8_t i = 0; i < npc->numHeadParts; ++i)
            if (auto* p = npc->headParts[i]; p && p != hpRec) AddPartNames(p, claimed);
    if (auto* race = npc ? npc->race : nullptr) {
        const auto* frd = race->faceRelatedData[npc->GetSex() == RE::SEX::kFemale ? 1 : 0];
        if (frd && frd->headParts)
            for (auto* p : *frd->headParts)
                if (p && p->type != RE::BGSHeadPart::HeadPartType::kHair) AddPartNames(p, claimed);
    }
    struct Found { RE::BSGeometry* g; std::uint32_t verts; int cls; };
    std::vector<Found> found;
    static const std::string kHidden = "hs hidden ";
    RE::BSVisit::TraverseScenegraphGeometries(face, [&](RE::BSGeometry* g) {
        if (!g || !g->parent || !g->name.c_str()) return RE::BSVisit::BSVisitControl::kContinue;
        std::string orig = g->name.c_str();
        std::string nm = LowerName(orig.c_str());
        const bool leftHidden = nm.rfind(kHidden, 0) == 0;
        if (leftHidden) {
            orig.erase(0, kHidden.size());
            nm.erase(0, kHidden.size());
        }
        int cls = -1;
        if (braids && !recName.empty() && nm == recName) cls = 0;
        else if (nm == ovrName) cls = 2;
        else if (keep.contains(nm)) cls = -1;
        else if (!recName.empty() && nm == recName) cls = 0;
        else if (recParts.contains(nm)) cls = 1;
        else if (claimed.contains(nm)) cls = -1;
        else if (IsHairTint(g) && !NamedFacialHair(nm)) cls = 3;
        if (leftHidden) {
            g->name = RE::BSFixedString(orig.c_str());
            g->SetAppCulled((cls == 0 || cls == 1) && hsp::helmet::HeadgearShelterClass(a) > 0);
        }
        if (cls >= 0) {
            auto* tri = g->AsTriShape();
            found.push_back({g, tri ? tri->GetTrishapeRuntimeData().vertexCount : 0u, cls});
        }
        return RE::BSVisit::BSVisitControl::kContinue;
    });
    auto biggest = [&](int cls) -> RE::BSGeometry* {
        RE::BSGeometry* best = nullptr;
        std::uint32_t bv = 0;
        for (auto& f : found)
            if (f.cls == cls && (!best || f.verts > bv)) { best = f.g; bv = f.verts; }
        return best;
    };
    const bool recOnHead = biggest(0) != nullptr, ovrOnHead = biggest(2) != nullptr;
    if (recOnHead) { out.card = biggest(0); out.byRecord = true; out.how = "the record's hair"; }
    else if (ovrOnHead) { out.card = biggest(2); out.how = "the override hair, already in the FaceGen file"; }
    else if (auto* c1 = biggest(1)) { out.card = c1; out.how = "a piece of the record's hair (the hair itself is not on the head)"; }
    else if (auto* c3 = biggest(3)) { out.card = c3; out.how = "the largest hair shape on the head (the record's hair is not there)"; }
    for (auto& f : found) {
        if (f.g == out.card) continue;
        if (!braids && f.cls == 3 && (recOnHead || ovrOnHead)) continue;
        out.others.push_back({f.g, f.cls == 0 || f.cls == 1});
    }
}

std::string TintFromNpc(RE::BSGeometry* shape, RE::TESNPC* npc) {
    if (!shape || !npc || !npc->headRelatedData || !npc->headRelatedData->hairColor) return {};
    auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get());
    auto* m = lp ? static_cast<RE::BSLightingShaderMaterialBase*>(lp->material) : nullptr;
    if (!m || m->GetFeature() != RE::BSShaderMaterial::Feature::kHairTint) return {};
    const auto c = npc->headRelatedData->hairColor->color;
    auto& t = static_cast<RE::BSLightingShaderMaterialHairTint*>(m)->tintColor;
    t = RE::NiColor(c.red / 128.0f, c.green / 128.0f, c.blue / 128.0f);
    return std::format("tint {:.2f} {:.2f} {:.2f} (the NPC's hair colour)", t.red, t.green, t.blue);
}

bool AttachOverridePart(NpcSlot& slot, RE::Actor* a, RE::NiAVObject* root, RE::NiNode* parent, RE::NiNode* headNode,
                        RE::BGSHeadPart* part, RE::BSGeometry* tintFrom, RE::NiAVObject* skinRoot, RE::TESNPC* npc,
                        std::string& note, bool requireFit = false) {
    const char* model = slot.seranaBraids && part == hsp::npchair::SeranaLine() ?
        "Actors\\DLC01\\Character\\Hair\\DLC1FemaleSeranaHair_hairline.nif" : part->GetModel();
    const char* edid = part->formEditorID.c_str();
    if (!model || !*model || !edid || !*edid) { note = "no model"; return false; }
    std::string why;
    auto* pr = LoadProto(model, why);
    if (!pr) { note = why; return false; }
    auto* protoGeom = FirstGeometry(pr->root.get());
    RE::NiPointer<RE::NiObject> cl(pr->root->Clone());
    auto* clRoot = cl ? cl->AsNode() : nullptr;
    RE::NiPointer<RE::BSGeometry> shape(clRoot ? FirstGeometry(clRoot) : nullptr);
    if (!protoGeom || !shape) { note = "its model has no shape"; return false; }
    hsp::StripSmpData(clRoot);
    auto& g = shape->GetGeometryRuntimeData();
    auto& pg = protoGeom->GetGeometryRuntimeData();
    auto* skin = g.skinInstance.get();
    auto* pskin = pg.skinInstance.get();
    if (!skin || !pskin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms || skin == pskin ||
        skin->bones == pskin->bones) { note = "the clone shares its skin with the loaded mesh"; return false; }
    auto* dyn = shape->AsDynamicTriShape();
    if (dyn) {
        auto* pd = protoGeom->AsDynamicTriShape();
        auto& d1 = dyn->GetDynamicTrishapeRuntimeData();
        if (!pd || !d1.dynamicData || d1.dynamicData == pd->GetDynamicTrishapeRuntimeData().dynamicData) {
            note = "the clone shares its vertex data with the loaded mesh";
            return false;
        }
    }
    auto* sd = skin->skinData.get();
    const std::uint32_t nb = sd->GetBoneCount();
    if (nb == 0 || nb > 512) { note = "bad bone count"; return false; }

    bool btShared = false;
    auto sharesList = [&](const NpcSlot& o) {
        for (auto& ad : o.addedPieces) {
            auto* os = ad.shape ? ad.shape->GetGeometryRuntimeData().skinInstance.get() : nullptr;
            if (os && os != skin && os->boneWorldTransforms == skin->boneWorldTransforms) btShared = true;
        }
    };
    for (auto& sp : g_npcs) if (sp) sharesList(*sp);
    sharesList(slot);
    hsp::OwnBoneTransforms(skin, pskin, nb, btShared);
    if (g.shaderProperty && g.shaderProperty == pg.shaderProperty) {
        RE::NiPointer<RE::NiObject> pc(g.shaderProperty->Clone());
        auto* np = netimmerse_cast<RE::BSShaderProperty*>(pc.get());
        if (!np || np == pg.shaderProperty.get()) { note = "could not copy its shader property"; return false; }
        g.shaderProperty = RE::NiPointer<RE::BSShaderProperty>(np);
    }
    std::vector<std::string> names(nb);
    std::int32_t headIdx = -1;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* bn = skin->bones[b];
        names[b] = bn && bn->name.c_str() ? bn->name.c_str() : "";
        if (names[b] == "NPC Head [Head]") headIdx = std::int32_t(b);
    }
    std::vector<RE::NiAVObject*> targets(nb, nullptr);
    std::vector<RE::NiPointer<RE::NiNode>> made;
    for (std::uint32_t b = 0; b < nb; ++b) {
        RE::NiAVObject* t = names[b].empty() ? nullptr : root->GetObjectByName(RE::BSFixedString(names[b].c_str()));
        if (!t) {
            if (headIdx < 0) { note = std::format("bone '{}' is not on the skeleton and the piece has no head bone", names[b]); break; }
            auto* n = RE::NiNode::Create(0);
            if (!n) { note = "could not create a bone node"; break; }
            n->name = RE::BSFixedString(("HS " + names[b]).c_str());
            n->local = sd->GetBoneDataSkinToBone(std::uint32_t(headIdx)) * sd->GetBoneDataSkinToBone(b).Invert();
            headNode->AttachChild(n, true);
            made.emplace_back(n);
            t = n;
        }
        targets[b] = t;
    }
    if (!note.empty()) {
        for (auto& n : made) if (n && n->parent) n->parent->DetachChild(n.get());
        return false;
    }
    RE::NiUpdateData ud{};
    for (auto& n : made) n->Update(ud);
    for (std::uint32_t b = 0; b < nb; ++b) {
        skin->bones[b] = targets[b];
        skin->boneWorldTransforms[b] = &targets[b]->world;
    }
    skin->rootParent = skinRoot;
    std::string tint = OwnMaterial(shape.get(), tintFrom);
    if (tint.rfind("tint ", 0) != 0)
        if (const std::string t2 = TintFromNpc(shape.get(), npc); !t2.empty()) tint = t2;
    std::string fit = "not fitted to the face (its vertices are not on the CPU)";
    if (dyn) {
        hsp::helmet::CapFit cf;
        std::string fw;
        if (hsp::helmet::FitCapToHead(a, dyn, hs::kCapClearance, D3DThreadHere(), cf, fw))
            fit = std::format("{} of {} vertices lifted out of the face by up to {:.2f} ({} were under the skin, deepest {:.2f}{}; "
                              "{} face triangles, {:.1f} ms)", cf.lifted, cf.verts, cf.maxMove, cf.inside, cf.deepest,
                              cf.left || cf.skipped ? std::format(", {} still too low, {} left as they were", cf.left, cf.skipped) : std::string(),
                              cf.faceTris, cf.ms);
        else if (requireFit) {
            hsp::ParkSkinBones(shape.get());
            for (auto& n : made) if (n && n->parent) n->parent->DetachChild(n.get());
            note = fw;
            return false;
        } else fit = "not fitted to the face: " + fw;
    }
    if (shape->parent) shape->parent->DetachChild(shape.get());
    shape->name = part->formEditorID;
    parent->AttachChild(shape.get(), true);
    shape->Update(ud);
    for (auto& n : made) slot.ownBones.push_back(n);
    NpcSlot::Added ad;
    ad.cloneRoot = cl;
    ad.shape = shape;
    ad.bones.reserve(nb);
    for (std::uint32_t b = 0; b < nb; ++b) ad.bones.emplace_back(targets[b]);
    slot.addedPieces.push_back(std::move(ad));
    auto* tri = shape->AsTriShape();
    note = std::format("'{}' ({} vertices, {}, {})", edid, tri ? tri->GetTrishapeRuntimeData().vertexCount : 0u, tint, fit);
    return true;
}

void MatchNpcHairline(NpcSlot& slot, RE::Actor* actor, RE::NiAVObject* root, RE::NiNode* face,
                      RE::NiNode* head, RE::BGSHeadPart* hair, RE::NiAVObject* skinRoot,
                      RE::TESNPC* npc, std::string& log) {
    if (!hair || !slot.inst || !slot.inst->sim.layout().cap || !face || !head) return;
    for (auto* part : hair->extraParts) {
        if (!part || !LowerName(part->formEditorID.c_str()).starts_with("hairline")) continue;
        auto path = LowerName(part->GetModel());
        std::replace(path.begin(), path.end(), '/', '\\');
        if (!path.starts_with("actors\\character\\character assets\\hair\\male\\hairline") &&
            !path.starts_with("actors\\character\\character assets\\hair\\female\\hairline")) continue;
        auto* obj = face->GetObjectByName(part->formEditorID);
        auto* existing = obj ? obj->AsDynamicTriShape() : nullptr;
        if (!existing || !existing->parent || !IsHairTint(existing)) continue;
        std::string why;
        auto* proto = LoadProto(part->GetModel(), why);
        auto* source = proto ? FirstGeometry(proto->root.get()) : nullptr;
        auto* line = source ? source->AsDynamicTriShape() : nullptr;
        if (!line || !IsHairTint(line)) continue;
        const auto before = existing->GetTrishapeRuntimeData().vertexCount;
        const auto after = line->GetTrishapeRuntimeData().vertexCount;
        if (!before || !after || before == after) continue;
        NpcSlot::Piece original;
        original.obj.reset(existing);
        original.name = existing->name.c_str();
        original.culled0 = existing->GetAppCulled();
        original.known = true;
        std::string note;
        if (!AttachOverridePart(slot, actor, root, face, head, part, slot.inst->shape.get(), skinRoot, npc, note, true)) {
            log += std::format("; kept '{}' ({})", original.name, note);
            continue;
        }
        auto* replacement = slot.addedPieces.back().shape.get();
        replacement->SetAppCulled(original.culled0);
        existing->name = RE::BSFixedString(("HS hidden " + original.name).c_str());
        existing->SetAppCulled(true);
        slot.hiddenPieces.push_back(std::move(original));
        slot.matchedLine = true;
        std::erase_if(slot.inst->extraLooks, [&](const auto& item) { return item.shape.get() == existing; });
        log += std::format("; matched FaceGen hairline ({} vertices) to {}", before, note);
    }
    if (slot.matchedLine) CaptureExtraLooks(*slot.inst, actor);
}

void AddOverrideParts(NpcSlot& slot, RE::Actor* a, RE::NiAVObject* root, RE::NiNode* faceNode, RE::NiNode* headNode,
                      RE::BGSHeadPart* hp, RE::BSGeometry* tintFrom, RE::NiAVObject* skinRoot, RE::TESNPC* npc,
                      std::vector<RE::BSDynamicTriShape*>& shown, std::string& log, int depth = 0) {
    if (!hp || depth > 2) return;
    const auto parts = [&](auto&& one) {
        if (slot.seranaBraids) {
            if (!depth) one(hsp::npchair::SeranaLine());
        } else for (auto* x : hp->extraParts) one(x);
    };
    parts([&](RE::BGSHeadPart* x) {
        if (!x) return;
        const char* edid = x->formEditorID.c_str();
        if (!edid || !*edid) return;
        if (auto* have = faceNode->GetObjectByName(x->formEditorID)) {
            log += std::format("; '{}' is already on the head", edid);
            if (auto* d = have->AsDynamicTriShape()) shown.push_back(d);
            NpcSlot::Piece pc;
            pc.obj.reset(have);
            pc.name = edid;
            pc.culled0 = have->GetAppCulled();
            slot.keptPieces.push_back(std::move(pc));
        } else {
            std::string note;
            if (AttachOverridePart(slot, a, root, faceNode, headNode, x, tintFrom, skinRoot, npc, note)) {
                log += "; added " + note;
                if (auto* d = slot.addedPieces.back().shape->AsDynamicTriShape()) shown.push_back(d);
            } else {
                log += std::format("; '{}' NOT added: {}", edid, note);
            }
        }
        if (!slot.seranaBraids) AddOverrideParts(slot, a, root, faceNode, headNode, x, tintFrom, skinRoot, npc, shown, log, depth + 1);
    });
}

void SyncSelfHidden(NpcSlot& s, RE::Actor* a, bool keepHelmet) {
    if (!s.inst || !s.inst->shape || !a) return;
    const bool want = hsp::helmet::HeadgearHidesHair(a) && !(keepHelmet && s.inst->sim.hasHelmetFit());
    auto* shape = s.inst->shape.get();
    if (shape->GetAppCulled() != want) shape->SetAppCulled(want);
    for (auto& ad : s.addedPieces)
        if (ad.shape && ad.shape->GetAppCulled() != want) ad.shape->SetAppCulled(want);
    for (auto& pc : s.keptPieces)
        if (pc.obj && pc.obj->GetAppCulled() != (want || pc.culled0)) pc.obj->SetAppCulled(want || pc.culled0);
    if (want == s.selfHidden) return;
    s.selfHidden = want;
    if (!want) s.inst->sim.reset();
    spdlog::info("NPC strands: {}: {}", s.label,
                 want ? "its hair is hidden under its headgear (the headgear takes the hair slot; the game does not know this hair)"
                      : "its hair shows again (no headgear on the hair slot, or fitted under it)");
}

struct NpcWetMem {
    float wet = 0.0f;
    std::chrono::steady_clock::time_point at{};
    double gameHours = std::numeric_limits<double>::quiet_NaN();
};
std::unordered_map<RE::FormID, NpcWetMem> g_npcWetMem;

double CurrentGameHours() {
    if (auto* cal = RE::Calendar::GetSingleton(); cal && cal->gameDaysPassed && std::isfinite(cal->gameDaysPassed->value))
        return double(cal->gameDaysPassed->value) * 24.0;
    return std::numeric_limits<double>::quiet_NaN();
}
void RememberNpcWet(RE::FormID id, float wet) {
    if (wet > 0.005f) {
        if (g_npcWetMem.size() >= 256 && !g_npcWetMem.contains(id)) {
            const auto now = std::chrono::steady_clock::now();
            std::erase_if(g_npcWetMem, [&](const auto& kv) { return now - kv.second.at > std::chrono::minutes(10); });
        }
        g_npcWetMem[id] = {std::clamp(wet, 0.0f, 1.0f), std::chrono::steady_clock::now(), CurrentGameHours()};
    } else {
        g_npcWetMem.erase(id);
    }
}
float RestoreNpcWet(RE::FormID id) {
    const auto it = g_npcWetMem.find(id);
    if (it == g_npcWetMem.end() || it->second.wet <= 0.005f) return 0.0f;
    const auto& c = Cfg();
    const float realDt = std::max(std::chrono::duration<float>(std::chrono::steady_clock::now() - it->second.at).count(), 0.0f);
    const float realDry = realDt * hs::wet::DryRate(c.dryTime, c.dryGameHours, g_world.timescale);
    float gameDry = 0.0f;
    const double hNow = CurrentGameHours();
    if (c.dryGameHours > 0.0f && std::isfinite(hNow) && std::isfinite(it->second.gameHours) && hNow > it->second.gameHours)
        gameDry = float((hNow - it->second.gameHours) / double(c.dryGameHours));
    const float w = std::clamp(it->second.wet - std::max(realDry, gameDry), 0.0f, 1.0f);
    if (w <= 0.005f) { g_npcWetMem.erase(it); return 0.0f; }
    return w;
}

std::unique_ptr<NpcSlot> AttachNpc(RE::Actor* a, std::string& why) {
    auto* npc = a->GetActorBase();
    auto* hpRec = npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair) : nullptr;

    const auto choice = NpcHairChoice(a, npc);
    if (choice.untouched) { why = "keeping her current hair"; return nullptr; }
    auto* hpOvr = choice.part;
    const bool braids = choice.model != nullptr;
    const bool ovr = hpOvr && (braids || hpOvr != hpRec);
    auto* hp = ovr ? hpOvr : hpRec;

    WigInfo wig;
    const bool useWig = FindWig(a, wig);
    const char* requested = braids ? choice.model : (hp ? hp->GetModel() : nullptr);
    if (!useWig && (!requested || !*requested)) { why = "no hair head part"; return nullptr; }
    const std::string model = useWig ? wig.model : std::string(requested);
    const std::string tag = LayoutFromNif(model);
    if (tag.empty()) { why = "its hair '" + model + "' is not converted"; return nullptr; }
    if (tag.find(";bones=") != std::string::npos) { why = "wisp-bone hair (player only)"; return nullptr; }
    hs::Layout L;
    if (!hs::parseLayout(tag, L, why)) return nullptr;
    const std::uint32_t want = L.strands * L.points * 2 + L.extra;
    auto* root = a->Get3D(false);
    auto* face = a->GetFaceNodeSkinned();
    if (!root || !face) { why = "no 3D / face node yet"; return nullptr; }

    auto slot = std::make_unique<NpcSlot>();
    slot->editorPart = EditorHair(a->GetFormID());
    slot->seranaBraids = braids && !useWig;
    slot->handle = a->GetHandle();
    slot->formID = a->GetFormID();
    slot->wet = Cfg().wetnessOn ? RestoreNpcWet(a->GetFormID()) : 0.0f;
    slot->label = std::format("{} {:08X}", a->GetName() ? a->GetName() : "", a->GetFormID());
    slot->root3d = root;
    slot->face = face;
    slot->pad = Cfg().armourPadding * hsp::world::ArmourFactor(a);
    slot->padFrame = g_frame;
    slot->lastOnScreen = std::chrono::steady_clock::now();
    slot->headNode.reset(root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")));

    if (!useWig) {
        std::vector<RE::BSDynamicTriShape*> shapes;
        std::unordered_set<RE::NiAVObject*> seen;
        CollectShapes(face, 0, seen, shapes);
        for (auto* s : shapes) {
            if (s->GetTrishapeRuntimeData().vertexCount != want) continue;
            if (ovr && s->name != hp->formEditorID) continue;
            const std::string mat = OwnMaterial(s, nullptr);
            slot->inst = TryAttach(a, s, tag, model, true, why);
            if (!slot->inst) return nullptr;
            if (slot->wet > 0.01f) {
                slot->look = hs::wet::LookWet(Cfg().npcWetLook ? slot->wet : 0.0f, CharStyle(slot->formID, hsp::length::Kind::kGrease));
                slot->inst->lookWet = slot->look;
                ApplyLook(*slot->inst, slot->look);
            }
            spdlog::info("NPC strands: {} already has the strand hair '{}' (head built in game): simulated in place, {}{}", slot->label, model, mat,
                         slot->wet > 0.01f ? std::format(", restored wet {:.0f}%", slot->wet * 100.0f) : std::string());
            return slot;
        }
    }

    RE::BSGeometry* card = nullptr;
    RE::NiAVObject* swapObj = nullptr;
    ReplacedHair replaced;
    if (useWig) {
        swapObj = wig.part;
        card = FirstGeometry(wig.part);
        if (!swapObj->parent) { why = "its wig is not in the actor's 3D"; return nullptr; }
        if (swapObj->GetAppCulled()) { why = "its wig is hidden"; return nullptr; }
    } else if (ovr) {
        if (braids && hsp::helmet::HoodHidesHair(a, Cfg())) {
            why = "its hair is hidden (hood)";
            return nullptr;
        }
        FindReplacedHair(a, face, npc, hpRec, hpOvr, replaced, braids);
        card = replaced.card;

        if (card && card->GetAppCulled() && !(Cfg().helmetHair && Cfg().helmetHairNPCs && hsp::helmet::HasOpenHeadgear(a, Cfg()))) {
            why = "its hair is hidden (helmet)";
            return nullptr;
        }
        swapObj = card;
    } else {
        auto* cardObj = face->GetObjectByName(hp->formEditorID);
        if (!cardObj) {
            const std::string hidden = std::string("HS hidden ") + hp->formEditorID.c_str();
            if (auto* h = face->GetObjectByName(RE::BSFixedString(hidden.c_str()))) {
                h->name = hp->formEditorID;
                h->SetAppCulled(hsp::helmet::HeadgearShelterClass(a) > 0);
                cardObj = h;
                spdlog::info("NPC strands: {}: its FaceGen hair was left renamed and hidden; restored", a->GetName() ? a->GetName() : "");
            }
        }
        card = cardObj ? cardObj->AsGeometry() : nullptr;
        if (!card || !card->parent) { why = std::format("no FaceGen hair '{}' on the head", hp->formEditorID.c_str()); return nullptr; }
        if (card->GetAppCulled() && !(Cfg().helmetHair && Cfg().helmetHairNPCs && hsp::helmet::HasOpenHeadgear(a, Cfg()))) {
            why = "its hair is hidden (helmet)";
            return nullptr;
        }

        if (hsp::helmet::HoodHidesHair(a, Cfg())) {
            why = "its hair is hidden (hood)";
            return nullptr;
        }
        swapObj = card;
    }
    auto* headObj = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
    auto* headNode = headObj ? headObj->AsNode() : nullptr;
    if (!headNode) { why = "no head bone"; return nullptr; }
    auto* pr = LoadProto(model, why);
    if (!pr) return nullptr;
    auto* protoShape = FirstDynShape(pr->root.get());
    if (!protoShape || protoShape->GetTrishapeRuntimeData().vertexCount != want) { why = "the loaded mesh does not match its layout tag"; return nullptr; }

    RE::NiPointer<RE::NiObject> cl(pr->root->Clone());
    auto* clRoot = cl ? cl->AsNode() : nullptr;
    RE::NiPointer<RE::BSDynamicTriShape> shape(clRoot ? FirstDynShape(clRoot) : nullptr);
    if (!shape) { why = "the clone has no dynamic shape"; return nullptr; }

    const int smpStripped = hsp::StripSmpData(clRoot);
    auto& g = shape->GetGeometryRuntimeData();
    auto& pg = protoShape->GetGeometryRuntimeData();
    auto* skin = g.skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms || skin == pg.skinInstance.get() ||
        skin->bones == pg.skinInstance->bones) { why = "the clone shares its skin with the loaded mesh"; return nullptr; }
    {
        auto& d1 = shape->GetDynamicTrishapeRuntimeData();
        auto& d0 = protoShape->GetDynamicTrishapeRuntimeData();
        if (!d1.dynamicData || d1.dynamicData == d0.dynamicData || d1.dataSize < want * 16u) { why = "the clone shares its vertex data with the loaded mesh"; return nullptr; }
    }

    bool btShared = false;
    for (auto& sp : g_npcs) {
        auto* os = sp && sp->inst && sp->inst->shape ? sp->inst->shape->GetGeometryRuntimeData().skinInstance.get() : nullptr;
        if (os && os != skin && os->boneWorldTransforms == skin->boneWorldTransforms) btShared = true;
    }
    const bool btOwn = hsp::OwnBoneTransforms(skin, pg.skinInstance.get(), skin->skinData->GetBoneCount(), btShared);
    {
        static std::unordered_set<std::string> btLogged;
        if (btLogged.insert(model).second)
            spdlog::info("NPC strands: '{}': the clone's bone transform list {}", model,
                         btOwn ? "was the loaded mesh's or another copy's: it got its own" : "is its own");
    }
    if (g.shaderProperty && g.shaderProperty == pg.shaderProperty) {
        RE::NiPointer<RE::NiObject> pc(g.shaderProperty->Clone());
        auto* np = netimmerse_cast<RE::BSShaderProperty*>(pc.get());
        if (!np || np == pg.shaderProperty.get()) { why = "could not copy the hair's shader property"; return nullptr; }
        g.shaderProperty = RE::NiPointer<RE::BSShaderProperty>(np);
    }

    auto* sd = skin->skinData.get();
    const std::uint32_t nb = sd->GetBoneCount();
    if (nb == 0 || nb > 512) { why = "bad bone count"; return nullptr; }
    std::vector<std::string> names(nb);
    std::int32_t headIdx = -1;
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* bn = skin->bones[b];
        names[b] = bn && bn->name.c_str() ? bn->name.c_str() : "";
        if (names[b] == "NPC Head [Head]") headIdx = std::int32_t(b);
    }
    if (headIdx < 0) { why = "the strand mesh has no head bone"; return nullptr; }
    const RE::NiTransform headS2B = sd->GetBoneDataSkinToBone(std::uint32_t(headIdx));
    std::vector<RE::NiAVObject*> targets(nb, nullptr);
    for (std::uint32_t b = 0; b < nb; ++b) {
        RE::NiAVObject* t = names[b].empty() ? nullptr : root->GetObjectByName(RE::BSFixedString(names[b].c_str()));
        if (!t) {
            auto* n = RE::NiNode::Create(0);
            if (!n) { why = "could not create a bone node"; break; }
            n->name = RE::BSFixedString(("HS " + names[b]).c_str());
            n->local = headS2B * sd->GetBoneDataSkinToBone(b).Invert();
            headNode->AttachChild(n, true);
            slot->ownBones.emplace_back(n);
            t = n;
        }
        targets[b] = t;
    }
    auto undoBones = [&] { for (auto& n : slot->ownBones) if (n && n->parent) n->parent->DetachChild(n.get()); slot->ownBones.clear(); };
    if (!why.empty()) { undoBones(); return nullptr; }
    RE::NiUpdateData ud{};
    for (auto& n : slot->ownBones) n->Update(ud);
    for (std::uint32_t b = 0; b < nb; ++b) {
        skin->bones[b] = targets[b];
        skin->boneWorldTransforms[b] = &targets[b]->world;
    }

    auto* cs = card ? card->GetGeometryRuntimeData().skinInstance.get() : nullptr;
    auto* faceAsNode = static_cast<RE::NiNode*>(face);
    if (cs && cs->rootParent) {
        skin->rootParent = cs->rootParent;
    } else if (swapObj) {
        skin->rootParent = static_cast<RE::NiAVObject*>(swapObj->parent);
    } else {
        auto* fg = FirstGeometry(face);
        auto* fs = fg ? fg->GetGeometryRuntimeData().skinInstance.get() : nullptr;
        skin->rootParent = (fs && fs->rootParent) ? fs->rootParent : static_cast<RE::NiAVObject*>(faceAsNode);
    }

    std::string tint = OwnMaterial(shape.get(), card);

    if ((useWig || (ovr && !card)) && tint.rfind("tint ", 0) != 0 && npc->headRelatedData && npc->headRelatedData->hairColor) {
        auto& g2 = shape->GetGeometryRuntimeData();
        auto* lp2 = netimmerse_cast<RE::BSLightingShaderProperty*>(g2.shaderProperty.get());
        auto* m2 = lp2 ? static_cast<RE::BSLightingShaderMaterialBase*>(lp2->material) : nullptr;
        if (m2 && m2->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
            const auto c = npc->headRelatedData->hairColor->color;
            auto& t = static_cast<RE::BSLightingShaderMaterialHairTint*>(m2)->tintColor;
            t = RE::NiColor(c.red / 128.0f, c.green / 128.0f, c.blue / 128.0f);
            tint = std::format("tint {:.2f} {:.2f} {:.2f} (the NPC's hair colour)", t.red, t.green, t.blue);
        }
    }
    const std::string morph = ApplySkinnyMorph(shape.get(), *pr, model, npc->weight);

    const std::string lengthName = shape->name.c_str() ? shape->name.c_str() : "";
    if (shape->parent) shape->parent->DetachChild(shape.get());
    slot->cloneRoot = cl;
    slot->cardParent.reset(swapObj ? swapObj->parent : faceAsNode);
    slot->card.reset(swapObj);
    slot->cardCulled0 = swapObj ? swapObj->GetAppCulled() : false;
    slot->wig = useWig;
    if (useWig) {
        swapObj->SetAppCulled(true);
    } else if (!swapObj) {
        shape->name = hp->formEditorID;
    } else {
        slot->cardName = card->name.c_str() ? card->name.c_str() : "";
        shape->name = card->name;
        card->name = RE::BSFixedString(("HS hidden " + slot->cardName).c_str());
        swapObj->SetAppCulled(true);
    }
    slot->cardParent->AttachChild(shape.get(), true);
    shape->Update(ud);
    slot->swapped = true;

    slot->inst = TryAttach(a, shape.get(), tag, model, false, why);
    if (!slot->inst) {
        slot->cardParent->DetachChild(shape.get());
        if (swapObj) swapObj->SetAppCulled(slot->cardCulled0);
        if (!useWig && card) card->name = RE::BSFixedString(slot->cardName.c_str());
        hsp::ParkSkinBones(shape.get());
        undoBones();
        slot->swapped = false;
        return nullptr;
    }

    if (!lengthName.empty()) slot->inst->name = lengthName;

    std::string ovrNote;
    if (ovr && !useWig) {
        slot->gameHides = replaced.byRecord;
        for (auto& ot : replaced.others) {
            auto* o = ot.obj;
            NpcSlot::Piece pc;
            pc.obj.reset(o);
            pc.name = o->name.c_str() ? o->name.c_str() : "";
            pc.culled0 = o->GetAppCulled();
            pc.known = ot.known;
            o->name = RE::BSFixedString(("HS hidden " + pc.name).c_str());
            o->SetAppCulled(true);
            ovrNote += (slot->hiddenPieces.empty() ? "; also hidden: '" : ", '") + pc.name + "'";
            slot->hiddenPieces.push_back(std::move(pc));
        }
        std::vector<RE::BSDynamicTriShape*> shown;
        AddOverrideParts(*slot, a, root, faceAsNode, headNode, hpOvr, card, skin->rootParent, npc, shown, ovrNote);
        CaptureExtraLooks(*slot->inst, a);
        hsp::helmet::SetAddedHairShapes(slot->formID, shown);
        if (!slot->gameHides) SyncSelfHidden(*slot, a, false);
    } else if (!useWig && card) {
        MatchNpcHairline(*slot, a, root, faceAsNode, headNode, hp, skin->rootParent, npc, ovrNote);
    }
    if (slot->wet > 0.01f) {
        slot->look = hs::wet::LookWet(Cfg().npcWetLook ? slot->wet : 0.0f, CharStyle(slot->formID, hsp::length::Kind::kGrease));
        slot->inst->lookWet = slot->look;
        ApplyLook(*slot->inst, slot->look);
    }
    spdlog::info("NPC strands: {} gets '{}' in place of {}: {} hair bones under the head, {}, {}{}{}{}",
                 slot->label, model,
                 useWig ? std::format("its wig '{}'", wig.wigPath)
                        : (ovr ? (card ? std::format("FaceGen hair '{}' (hair override: {})", slot->cardName, replaced.how)
                                       : std::string("no hair (hair override: the head has none)"))
                               : std::format("FaceGen hair '{}'", slot->cardName)),
                 slot->ownBones.size(), tint, morph,
                 smpStripped ? std::format(", FSMP data removed from the copy ({})", smpStripped) : std::string(), ovrNote,
                 slot->wet > 0.01f ? std::format(", restored wet {:.0f}%", slot->wet * 100.0f) : std::string());
    return slot;
}

void NpcFadeRestoreCard(NpcSlot& s);
void DetachNpc(NpcSlot& s, bool restore) {
    RememberNpcWet(s.formID, s.wet);
    auto* actor = NpcActor(s);
    NpcFadeRestoreCard(s);
    if (s.inst) s.inst->sim.setReveal(1.0f);
    s.fadeDir = 0;

    if (s.inst) Detach(*s.inst, restore && !s.swapped, actor, restore && !s.swapped);

    bool culled = false;
    if (s.swapped && s.inst && s.inst->shape) {
        auto* shape = s.inst->shape.get();
        culled = shape->GetAppCulled();
        if (auto* p = shape->parent) p->DetachChild(shape);
        hsp::ParkSkinBones(shape);
    }

    if (!s.gameHides) culled = s.cardCulled0;

    if (!restore && s.swapped && s.card) {
        if (!s.wig && !s.cardName.empty()) s.card->name = RE::BSFixedString(s.cardName.c_str());
        s.card->SetAppCulled(s.cardCulled0);
    }
    if (restore && s.swapped && s.wig) {
        if (s.card) {
            s.card->SetAppCulled(s.cardCulled0);
            RE::NiUpdateData ud{};
            s.card->Update(ud);
        }
    } else if (restore && s.swapped) {
        if (s.cardCulled0 && actor && hsp::helmet::HeadgearShelterClass(actor) > 0) culled = true;
        if (s.cardParent && s.card) {
            RE::NiAVObject* fresh = nullptr;
            for (auto& c : s.cardParent->GetChildren())
                if (c && c.get() != s.card.get() && !s.cardName.empty() && c->name == s.cardName.c_str()) fresh = c.get();
            if (fresh) {
                if (!s.cardName.empty()) s.card->name = RE::BSFixedString(s.cardName.c_str());
                s.card->SetAppCulled(s.cardCulled0);
                if (s.card->parent) s.card->parent->DetachChild(s.card.get());
                spdlog::info("NPC strands: {}: the game rebuilt its FaceGen hair meanwhile; the old one is dropped", s.label);
            } else {
                if (!s.card->parent) s.cardParent->AttachChild(s.card.get(), true);
                if (!s.cardName.empty()) s.card->name = RE::BSFixedString(s.cardName.c_str());
                s.card->SetAppCulled(culled);

                if (!culled && s.gameHides && actor)
                    if (const std::uint32_t n = hsp::helmet::HideLikeHeadgear(actor, s.card.get()))
                        spdlog::info("NPC strands: {}: its FaceGen hair is back under its headgear ({} partition(s) hidden)", s.label, n);
                RE::NiUpdateData ud{};
                s.card->Update(ud);
            }
        }
    }

    if (!s.addedPieces.empty() || !s.hiddenPieces.empty() || !s.keptPieces.empty()) {
        hsp::helmet::SetAddedHairShapes(s.formID, {});
        if (!s.gameHides)
            for (auto& pc : s.keptPieces)
                if (pc.obj) pc.obj->SetAppCulled(pc.culled0);
        s.keptPieces.clear();
        for (auto& ad : s.addedPieces) {
            if (!ad.shape) continue;
            if (auto* p = ad.shape->parent) p->DetachChild(ad.shape.get());
            hsp::ParkSkinBones(ad.shape.get());
        }
        for (auto& pc : s.hiddenPieces) {
            if (!pc.obj) continue;
            auto* par = pc.obj->parent;
            RE::NiAVObject* fresh = nullptr;
            if (restore && par && !pc.name.empty())
                for (auto& c : par->GetChildren())
                    if (c && c.get() != pc.obj.get() && c->name == pc.name.c_str()) fresh = c.get();
            if (!pc.name.empty()) pc.obj->name = RE::BSFixedString(pc.name.c_str());
            if (fresh) {
                pc.obj->SetAppCulled(pc.culled0);
                par->DetachChild(pc.obj.get());
            } else if (restore) {
                pc.obj->SetAppCulled(pc.known ? culled : pc.culled0);
                RE::NiUpdateData ud{};
                pc.obj->Update(ud);
            } else {
                pc.obj->SetAppCulled(pc.culled0);
            }
        }
        s.hiddenPieces.clear();

    }

    for (auto& n : s.ownBones)
        if (n && n->parent) n->parent->DetachChild(n.get());
    spdlog::info("NPC strands: {} {}", s.label,
                 restore ? (s.swapped ? (s.wig ? "has its wig back" : "has its FaceGen hair back") : "left the budget") : "3D gone");
}

std::uint32_t g_npcGraveFrame = 0;
void LeaveNpc(std::vector<std::unique_ptr<NpcSlot>>::iterator& it) {
    g_npcGraveFrame = g_frame;
    DetachNpc(**it, NpcTreeLive(**it));
    g_npcGrave.push_back(std::move(*it));
    it = g_npcs.erase(it);
}

constexpr std::uint8_t kFadeThrMax = 255;
float NpcFadeSeconds() { return Cfg().enabled ? std::clamp(Cfg().npcFade, 0.0f, 1.0f) : 0.0f; }

void NpcFadeRestoreCard(NpcSlot& s) {
    if (!s.cardAlpha0) return;
    if (auto* g = s.card ? s.card->AsGeometry() : nullptr) g->GetGeometryRuntimeData().alphaProperty = s.cardAlpha0;
    s.cardAlpha0.reset();
}

bool NpcFadeCardClone(NpcSlot& s) {
    if (s.cardAlpha0) return true;
    auto* g = s.card ? s.card->AsGeometry() : nullptr;
    if (!g) return false;
    auto& rd = g->GetGeometryRuntimeData();
    auto* ap = rd.alphaProperty.get();
    if (!ap) return false;
    RE::NiPointer<RE::NiObject> cl(ap->Clone());
    auto* mine = cl ? netimmerse_cast<RE::NiAlphaProperty*>(cl.get()) : nullptr;
    if (!mine) return false;
    s.cardThr0 = ap->alphaThreshold;
    s.cardAlpha0.reset(ap);
    s.cardAlphaMine.reset(mine);
    rd.alphaProperty.reset(mine);
    return true;
}

void NpcFadeSetCard(NpcSlot& s, float shown) {
    if (!s.cardAlpha0) return;
    auto* g = s.card ? s.card->AsGeometry() : nullptr;
    auto* ap = g ? g->GetGeometryRuntimeData().alphaProperty.get() : nullptr;
    if (!ap || ap == s.cardAlpha0.get()) return;
    const float thr = float(s.cardThr0) + (float(kFadeThrMax) - float(s.cardThr0)) * std::clamp(shown, 0.0f, 1.0f);
    ap->alphaThreshold = std::uint8_t(std::clamp<long>(std::lround(thr), 0, kFadeThrMax));
}

bool NpcCanFade(const NpcSlot& s, RE::Actor* a) {
    if (s.seranaBraids || (s.inst && (s.inst->npcLength || s.inst->ext))) return false;
    if (NpcFadeSeconds() < 0.02f || !a) return false;
    if (!s.swapped || s.wig || !s.card || !s.inst || !s.inst->shape || s.inst->wispMode) return false;
    if (s.cardCulled0 || !s.gameHides || !s.keptPieces.empty()) return false;
    if (!s.matchedLine && (!s.hiddenPieces.empty() || !s.addedPieces.empty())) return false;
    if (s.inst->shape->GetAppCulled()) return false;
    if (hsp::helmet::HeadgearShelterClass(a) > 0 || hsp::helmet::HasOpenHeadgear(a, Cfg())) return false;

    auto* g = s.card->AsGeometry();
    auto* ap = g ? (s.cardAlpha0 ? s.cardAlpha0.get() : g->GetGeometryRuntimeData().alphaProperty.get()) : nullptr;
    return ap && ap->GetAlphaTesting();
}

float NpcFadeElapsed(const NpcSlot& s) {
    return std::max(std::chrono::duration<float>(std::chrono::steady_clock::now() - s.fadeStart).count(), 0.0f);
}
float NpcFadeT(const NpcSlot& s) {
    return std::clamp(NpcFadeElapsed(s) / std::max(NpcFadeSeconds(), 0.02f), 0.0f, 1.0f);
}
float NpcFadeShown(const NpcSlot& s) {
    const float t = NpcFadeT(s);
    const float e = t * t * (3.0f - 2.0f * t);
    return s.fadeDir > 0 ? e : 1.0f - e;
}

void NpcFadeInBegin(NpcSlot& s) {
    auto& in = *s.inst;
    if (!NpcFadeCardClone(s)) return;
    s.fadeDir = 1;
    s.fadeStart = std::chrono::steady_clock::now();
    s.fadeWritten = 0.0f;
    NpcFadeSetCard(s, 0.0f);
    s.card->SetAppCulled(false);
    in.sim.setReveal(0.0f);
    auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (dyn.dynamicData && dyn.dataSize >= in.sim.vertexCount() * 16u) in.sim.writeRestRevealed(static_cast<float*>(dyn.dynamicData));
}

void NpcFadeInEnd(NpcSlot& s) {
    NpcFadeRestoreCard(s);
    if (s.card) s.card->SetAppCulled(true);
    if (s.inst) s.inst->sim.setReveal(1.0f);
    s.fadeDir = 0;
}

bool NpcFadeOutBegin(NpcSlot& s) {
    if (s.leaving) return true;
    auto* a = NpcActor(s);
    if (!s.onScreen || !NpcCanFade(s, a) || !NpcTreeLive(s)) return false;
    const float dur = std::max(NpcFadeSeconds(), 0.02f);

    const float tIn = s.fadeDir > 0 ? NpcFadeT(s) : 1.0f;
    const float shown = s.fadeDir > 0 ? NpcFadeShown(s) : 1.0f;
    if (!NpcFadeCardClone(s)) return false;
    auto& in = *s.inst;
    ClearGpuHair(in);
    in.gpuActive = false;
    if (in.layers) { hsp::layers::Detach(std::move(in.layers), "the copy fades out", !g_fallbackActive); in.layersState = 0; }
    s.fadeDir = -1;
    s.fadeStart = std::chrono::steady_clock::now() - std::chrono::milliseconds(long(dur * (1.0f - tIn) * 1000.0f));
    s.leaving = true;
    NpcFadeSetCard(s, shown);
    s.card->SetAppCulled(false);
    return true;
}

bool NpcFadeTick(NpcSlot& s) {
    if (!s.fadeDir || !s.inst) return false;
    const float shown = NpcFadeShown(s);
    s.inst->sim.setReveal(shown);
    NpcFadeSetCard(s, shown);
    return true;
}

bool NpcFadeOver(const NpcSlot& s) {
    if (!s.fadeDir) return true;
    const float el = NpcFadeElapsed(s), dur = std::max(NpcFadeSeconds(), 0.02f);
    if (el < dur) return false;
    return (s.fadeDir > 0 ? s.fadeWritten >= 0.999f : s.fadeWritten <= 0.001f) || el > dur + 0.5f;
}

void DropNpcs(bool restore) {
    if (g_npcs.empty() && g_npcGrave.empty()) return;
    WaitWorkerIdle();
    for (auto& s : g_npcs) DetachNpc(*s, restore && NpcTreeLive(*s));
    g_npcs.clear();
    g_npcGrave.clear();
}

NpcSlot* FindNpc(RE::FormID id) {
    for (auto& s : g_npcs) if (s->formID == id) return s.get();
    return nullptr;
}

bool ValidHairPoint(const RE::NiPoint3& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

RE::NiPoint3 HeadPoint(RE::Actor* a, RE::NiAVObject* head) {
    if (!head)
        if (auto* root = a->Get3D(false))
            head = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"));
    if (head && ValidHairPoint(head->world.translate)) return head->world.translate;
    auto p = a->GetPosition();
    p.z += 110.0f;
    return p;
}

bool OnScreen(const RE::NiPoint3& p) {
    auto* cam = RE::Main::WorldRootCamera();
    if (!cam) return true;
    float x = 0, y = 0, z = 0;
    if (!cam->WorldPtToScreenPt3(p, x, y, z, 1e-5f)) return false;
    return x > -0.15f && x < 1.15f && y > -0.15f && y < 1.15f;
}

RE::NiPoint3 CameraPos(RE::PlayerCharacter* player) {
    if (auto* cam = RE::Main::WorldRootCamera()) return cam->world.translate;
    auto p = player->GetPosition();
    p.z += 110.0f;
    return p;
}

bool InOStimScene(RE::Actor* a) {
    for (auto* f : g_ostimFactions)
        if (f && a->GetFactionRank(f, false) >= 0) return true;
    return false;
}

std::unordered_map<RE::FormID, std::chrono::steady_clock::time_point> g_lastSpoke;
bool RecentlyTalking(RE::Actor* a, std::chrono::steady_clock::time_point now) {
    const RE::FormID id = a->GetFormID();
    if (!a->QSpeakingDone()) {
        g_lastSpoke[id] = now;
        return true;
    }
    const auto it = g_lastSpoke.find(id);
    return it != g_lastSpoke.end() && now - it->second < std::chrono::seconds(10);
}

bool g_npcSoon = false;
void ScheduleNpcs(RE::PlayerCharacter* player) {
    if (!g_npcGrave.empty() && g_frame - g_npcGraveFrame >= 5) g_npcGrave.clear();
    if (!g_npcGrave.empty()) g_npcSoon = true;
    else g_npcSoon = false;
    const auto& c = Cfg();
    const int maxN = (c.enabled && c.npcs) ? std::clamp(int(std::lround(c.npcMax)), 0, 16) : 0;
    const RE::NiPoint3 cam = CameraPos(player);
    const RE::NiPoint3 pp = player->GetPosition();
    const auto now = std::chrono::steady_clock::now();
    for (auto it = g_lastSpoke.begin(); it != g_lastSpoke.end();)
        it = now - it->second > std::chrono::seconds(60) ? g_lastSpoke.erase(it) : std::next(it);
    RE::FormID speaker = 0;
    if (c.npcScenes)
        if (auto* mtm = RE::MenuTopicManager::GetSingleton(); mtm && mtm->menuOpen)
            if (auto sp = mtm->speaker.get()) speaker = sp->GetFormID();

    struct Cand {
        RE::Actor* a;
        RE::FormID id;
        float d, key;
        bool prio, on, member, pinned, ovr, assigned, visible, owner;
        const char* why;
    };
    std::vector<Cand> cands;
    auto* pl = RE::ProcessLists::GetSingleton();
    const auto epoch = hsp::length::Epoch();
    if (epoch != g_npcEditsEpoch || g_npcFollowersOnly != c.npcFollowersOnly) {
        g_npcEditsEpoch = epoch;
        auto next = hsp::length::NpcSettings();
        if (g_npcFollowersOnly != c.npcFollowersOnly || next.bases != g_npcSettings.bases ||
            next.offActors != g_npcSettings.offActors) g_npcRetry.clear();
        g_npcFollowersOnly = c.npcFollowersOnly;
        g_npcSettings = std::move(next);
    }

    for (auto it = g_npcs.begin(); it != g_npcs.end();) {
        auto* actor = NpcActor(**it);
        if (!actor || NpcPermitted(actor)) { ++it; continue; }
        g_npcRetry.erase((*it)->formID);
        LeaveNpc(it);
        g_npcSoon = true;
    }
    const auto& bases = g_npcSettings.bases;
    const bool anyOverride = c.enabled && (!bases.empty() || hsp::npchair::Active(c.seranaHair));
    const bool showList = hsp::menu::WantsNpcChoices();
    std::vector<hsp::menu::NpcChoice> choices;
    auto saved = hsp::length::NpcIDs();
    std::sort(saved.begin(), saved.end());
    std::vector<RE::NiPointer<RE::Actor>> actors;
    if (pl && (maxN > 0 || anyOverride || showList)) {
        actors.reserve(pl->highActorHandles.size() + saved.size());
        for (auto& h : pl->highActorHandles)
            if (auto a = h.get(); a && a.get() != player && a->Get3D(false)) actors.push_back(std::move(a));
    }

    for (auto id : saved) {
        if (std::any_of(actors.begin(), actors.end(), [id](const auto& a) { return a->GetFormID() == id; })) continue;
        if (auto* a = RE::TESForm::LookupByID<RE::Actor>(id); a && a != player) actors.emplace_back(a);
    }
    if (!bases.empty() || !g_npcEdits.empty()) {
        g_npcEdits.clear();
        for (const auto& ap : actors) {
            if (!NpcPermitted(ap.get())) continue;
            auto* base = SavedNpcBase(ap->GetActorBase());
            if (!base || !ap->Get3D(false)) continue;
            auto found = bases.find(base->GetFormID());
            if (found == bases.end()) continue;
            const auto& style = found->second;
            RE::BGSHeadPart* chosen = nullptr;
            if (style.hair) {
                auto* hp = RE::TESForm::LookupByID<RE::BGSHeadPart>(style.hair);
                if (hp && !hp->IsDeleted() && hp->type == RE::BGSHeadPart::HeadPartType::kHair &&
                    !hp->flags.any(RE::BGSHeadPart::Flag::kIsExtraPart) && hp->GetModel() && *hp->GetModel()) {
                    const auto tag = LayoutFromNif(hp->GetModel());
                    if (!tag.empty() && tag.find(";bones=") == std::string::npos) chosen = hp;
                }
            }
            g_npcEdits.emplace(ap->GetFormID(), AppliedNpc{style,chosen});
        }
        for (auto it = g_npcs.begin(); it != g_npcs.end();) {
            if ((*it)->editorPart == EditorHair((*it)->formID)) { ++it; continue; }
            spdlog::info("NPC hair: applying changed hairstyle on {}", (*it)->label);
            LeaveNpc(it);
            g_npcSoon = true;
        }
    }
    {
        for (const auto& ap : actors) {
            auto* a = ap.get();
            const auto id = a->GetFormID();
            const bool listed = g_npcEdits.contains(id) || std::binary_search(saved.begin(), saved.end(), id);
            auto* base = showList ? SavedNpcBase(a->GetActorBase()) : nullptr;
            auto addChoice = [&](bool nearby) {
                if (showList && (nearby || listed))
                    choices.push_back({id, a->GetName() ? a->GetName() : "", nearby ? cam.GetDistance(a->GetPosition()) : 0.0f, nearby, base ? base->GetFormID() : 0u});
            };
            if (!a->Get3D(false) || a->IsDisabled() || a->IsDeleted()) { addChoice(false); continue; }
            if (!NpcPermitted(a)) {
                g_npcRetry.erase(id);
                addChoice(base != nullptr);
                continue;
            }
            auto* npc = a->GetActorBase();
            const auto choice = NpcHairChoice(a, npc);
            if (choice.untouched) { addChoice(base != nullptr); continue; }
            auto* hpOvr = choice.part;
            auto* hp = hpOvr ? hpOvr : (npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair) : nullptr);
            const auto* model = choice.model ? choice.model : (hp ? hp->GetModel() : nullptr);
            const auto& tag = model && *model ? LayoutFromNif(model) : std::string{};
            const bool hairOk = !tag.empty() && tag.find(";bones=") == std::string::npos;
            const bool ovr = c.enabled && hpOvr && hairOk;
            const bool assigned = c.enabled && c.hairLength && listed &&
                (CharStyle(id, hsp::length::Kind::kLength) > 0 || CharStyle(id, hsp::length::Kind::kCurl) > 0 ||
                 CharStyle(id, hsp::length::Kind::kGrease) > 0);
            const bool pinned = ovr || assigned;
            if (!showList && !pinned && maxN <= 0) continue;
            const bool eligible = hairOk || HasConvertedWig(a);
            addChoice(eligible || base != nullptr);
            if (!eligible || (!pinned && maxN <= 0)) continue;
            const auto pos = a->GetPosition();
            NpcSlot* member = FindNpc(id);
            if (assigned && member && member->fadeDir && NpcAlive(*member)) {
                NpcFadeInEnd(*member);
                member->leaving = false;
            }
            if (member && member->leaving) continue;
            const RE::NiPoint3 headPt = HeadPoint(a, member ? member->headNode.get() : nullptr);
            const float measured = cam.GetDistance(headPt);
            const float d = std::isfinite(measured) ? measured : 1.0e8f;
            const char* reason = nullptr;
            if (c.npcScenes) {
                if (a->GetFormID() == speaker) reason = "dialogue";
                else if (InOStimScene(a)) reason = "OStim scene";
                else if (g_fallbackActive && !TimeFrozen() && pp.GetDistance(pos) < c.npcSceneRange) reason = "scene with you";
            }

            const bool follower = member && a->IsPlayerTeammate();
            const float lim = c.npcDistance * (member ? (follower ? 2.0f : 1.15f) : 1.0f) * (reason ? 2.0f : 1.0f);
            if (!pinned && d > lim) {
                if (!member) continue;
                if (member->outOfRange.time_since_epoch().count() == 0) member->outOfRange = now;
                if (now - member->outOfRange > std::chrono::seconds(follower ? 20 : 3)) continue;
            } else if (member) {
                member->outOfRange = {};
            }
            if (!member) {
                auto it = g_npcRetry.find(a->GetFormID());
                if (it != g_npcRetry.end() && g_frame < it->second.frame &&
                    (!assigned || it->second.frame - g_frame <= 15)) continue;
            }

            const bool visible = std::isfinite(measured) ?
                (OnScreen(headPt) || (assigned && OnScreen({headPt.x, headPt.y, headPt.z - 45.0f}))) :
                (member && member->onScreen);
            bool on = visible;
            if (member) {
                if (on) member->lastOnScreen = now;
                else if (now - member->lastOnScreen < std::chrono::seconds(2)) on = true;
            }
            const bool talking = RecentlyTalking(a, now);
            const float key = d * (member ? 0.85f : 1.0f) * (talking ? 0.5f : 1.0f);

            const bool wasClose = member && member->why == "close";
            const bool close = !reason && c.npcCloseFirst > 0.0f &&
                               (wasClose ? d < 1.3f * c.npcCloseFirst : (on && d < c.npcCloseFirst));
            const bool owner = member && member->inst && member->inst->npcLength;
            cands.push_back({a, id, d, key, reason != nullptr || close, on, member != nullptr, pinned, ovr,
                             assigned, visible, owner,
                             reason ? reason : (close ? "close" : (talking ? "talking" : (ovr ? "hair override" : "near")))});
        }
    }
    if (showList) hsp::menu::PublishNpcChoices(std::move(choices));
    const int nPin = hsp::npc_length::Rank(cands);
    for (auto& sp : g_npcs) sp->pinned = false;
    auto rankOf = [&](RE::FormID id) -> int {
        for (std::size_t i = 0; i < cands.size(); ++i) if (cands[i].a->GetFormID() == id) return int(i);
        return -1;
    };
    for (auto& sp : g_npcs) {
        const int r = rankOf(sp->formID);
        if (r < 0) continue;
        const auto& cd = cands[std::size_t(r)];
        sp->rank = r;
        sp->dist = cd.d;
        sp->priority = cd.prio;
        sp->onScreen = cd.on;
        sp->why = cd.assigned ? "saved length" : cd.why;
        sp->pinned = cd.pinned;
        if (sp->inst && sp->inst->npcLength != cd.assigned) {
            auto& in = *sp->inst;
            in.npcLength = cd.assigned;
            if (!cd.assigned && in.ext) {
                hsp::ext::Detach(std::move(in.ext), "NPC length released", true);
                SyncExtTrim(in);
            }
            in.extNextTry = 0;
        }
    }

    for (auto it = g_npcs.begin(); it != g_npcs.end();) {
        auto& s = **it;
        auto* a = NpcActor(s);
        if (s.leaving) {
            const bool gone = !NpcAlive(s) || !NpcBonesIntact(s) || !c.enabled || !s.inst || !s.inst->shape ||
                              s.inst->shape->GetAppCulled();
            if (gone || NpcFadeOver(s)) LeaveNpc(it);
            else { g_npcSoon = true; ++it; }
            continue;
        }
        if (s.fadeDir > 0) {
            if (NpcFadeOver(s) || !NpcCanFade(s, a)) NpcFadeInEnd(s);
            else g_npcSoon = true;
        }
        const bool keepHelmet = c.helmetHair && c.helmetHairNPCs && a && hsp::helmet::HasOpenHeadgear(a, c);

        if (s.swapped && !s.gameHides && a) SyncSelfHidden(s, a, keepHelmet);

        const bool hidden = !keepHelmet && s.gameHides && s.inst && s.inst->shape &&
                            (s.inst->shape->GetAppCulled() ||
                             (s.swapped && s.cardCulled0 && a && hsp::helmet::HeadgearShelterClass(a) > 0) ||
                             (s.swapped && !s.wig && a && hsp::helmet::HoodHidesHair(a, c)));
        const bool bonesOk = NpcBonesIntact(s);
        if (!bonesOk) spdlog::warn("NPC strands: {}: the hair copy's skin bones were changed by something else; it leaves", s.label);
        const bool alive = NpcAlive(s);
        if (alive && !hidden && bonesOk && rankOf(s.formID) >= 0) { ++it; continue; }
        {
            std::string why;
            if (!alive) {
                auto* a2 = NpcActor(s);
                if (!a2) why = "the actor is gone";
                else if (a2->Get3D(false) != s.root3d) why = "its 3D was rebuilt";
                else if (static_cast<const void*>(a2->GetFaceNodeSkinned()) != s.face) why = "its face node was rebuilt";
                else if (s.wig && !(s.card && InTree(s.card.get(), s.root3d))) why = "its wig left the 3D";
                else if (!s.inst || !s.inst->shape) why = "no shape";
                else why = "our copy left the tree (something took it out)";
            } else if (hidden) why = "its hair is hidden (headgear)";
            else if (!bonesOk) why = "its skin bones changed";
            else why = "out of range or budget";
            const bool fades = alive && !hidden && bonesOk && NpcFadeOutBegin(s);
            spdlog::info("NPC strands: {} leaves{}: {}", s.label, fades ? " (fading out)" : "", why);
            if (fades) { g_npcSoon = true; ++it; continue; }
        }
        LeaveNpc(it);
    }

    auto budgetUsed = [] { int n = 0; for (auto& sp : g_npcs) if (!sp->pinned && !sp->leaving) ++n; return n; };
    auto worse = [](const auto& x, const auto& y) {
        return ((x->pinned || x->leaving) ? -1 : x->rank) < ((y->pinned || y->leaving) ? -1 : y->rank);
    };
    while (budgetUsed() > maxN) {
        auto worst = std::max_element(g_npcs.begin(), g_npcs.end(), worse);
        if (worst == g_npcs.end() || (*worst)->pinned || (*worst)->leaving) break;
        const bool fades = NpcFadeOutBegin(**worst);
        spdlog::info("NPC strands: {} leaves{}: over the limit", (*worst)->label, fades ? " (fading out)" : "");
        if (fades) g_npcSoon = true;
        else LeaveNpc(worst);
    }

    int best = -1;
    for (int i = 0; i < std::min<int>(nPin + maxN, int(cands.size())); ++i)
        if (!cands[std::size_t(i)].member) { best = i; break; }
    if (best < 0) return;

    if (!cands[std::size_t(best)].pinned && budgetUsed() >= maxN) {
        auto worst = std::max_element(g_npcs.begin(), g_npcs.end(), worse);
        if (worst == g_npcs.end() || (*worst)->pinned || (*worst)->leaving || (*worst)->rank < nPin + maxN) return;
        const auto& w = **worst;
        const auto& nb = cands[std::size_t(best)];

        const bool partnerIn = nb.prio && !w.priority;
        const int stay = !partnerIn ? 20 : (std::string_view(nb.why) == "close" ? 6 : 2);
        const bool settled = w.joined.time_since_epoch().count() == 0 || now - w.joined > std::chrono::seconds(stay);
        const bool offLong = !w.onScreen && now - w.lastOnScreen > std::chrono::seconds(3);
        const bool better = partnerIn || offLong || nb.d < 0.6f * w.dist;
        if (!settled || !better) return;
        const bool fades = NpcFadeOutBegin(**worst);
        spdlog::info("NPC strands: {} leaves{}: makes room for {} ({})", w.label, fades ? " (fading out)" : "",
                     nb.a->GetName() ? nb.a->GetName() : "", nb.why);
        if (!fades) LeaveNpc(worst);
        g_npcSoon = true;
        return;
    }
    const auto& cd = cands[std::size_t(best)];
    std::string why;
    auto slot = AttachNpc(cd.a, why);
    if (!slot) {
        auto& r = g_npcRetry[cd.a->GetFormID()];
        r.frame = g_frame + ((cd.assigned || cd.ovr || cd.prio) ? 15 : 600);
        if (cd.assigned) g_npcSoon = true;
        if (r.why != why) spdlog::info("NPC strands: not on {} {:08X} ({}): {}", cd.a->GetName() ? cd.a->GetName() : "", cd.a->GetFormID(), cd.why, why);
        r.why = why;
        return;
    }
    slot->rank = best; slot->dist = cd.d; slot->priority = cd.prio; slot->onScreen = cd.on; slot->why = cd.why;
    slot->pinned = cd.pinned;
    slot->inst->npcLength = cd.assigned;
    if (cd.assigned) slot->why = "saved length";
    slot->joined = now;
    slot->lastOnScreen = now;
    g_npcSoon = true;
    const bool fadeIn = cd.on && NpcCanFade(*slot, cd.a);
    if (fadeIn) NpcFadeInBegin(*slot);
    if (cd.pinned)
        spdlog::info("NPC strands: {} in ({}, {:.0f} units, outside the limit of {})", slot->label, slot->why, cd.d, maxN);
    else
        spdlog::info("NPC strands: {} in ({}, {:.0f} units, {} of {})", slot->label, cd.why, cd.d, budgetUsed() + 1, maxN);
    g_npcs.push_back(std::move(slot));
}

void NpcMaintenance(RE::PlayerCharacter* player) {
    if (!player || WorkerBusy()) return;
    ScheduleNpcs(player);
}

void QueuePlayerRigid() {
    if (g_rigidTaskQueued.exchange(true)) return;
    auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) { g_rigidTaskQueued = false; return; }
    tasks->AddTask([] {
        std::lock_guard lk(g_hairLock);
        g_rigidTaskQueued = false;
        if (WorkerBusy() && !WaitWorkerIdleFor(20)) return;
        auto* player = RE::PlayerCharacter::GetSingleton();
        if (!player) return;
        for (auto& ip : g_instances) {
            if (!ip || ip->actorID != 0x14 || ip->wispMode || !ip->shape) continue;
            const char* why = nullptr;
            const bool want = WantPlayerRigid(*ip, player, why);
            if (ip->rigid != want) SwitchPlayerRigid(*ip, want, why);
        }
    });
}

std::atomic<bool> g_layersTaskQueued{false};
std::atomic<bool> g_layersTaskAttach{false};
void QueueLayersAttach(bool attach) {
    if (attach) g_layersTaskAttach = true;
    if (g_layersTaskQueued.exchange(true)) return;
    auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) { g_layersTaskQueued = false; return; }
    tasks->AddTask([] {
        std::lock_guard lk(g_hairLock);
        g_layersTaskQueued = false;

        const bool attach = g_layersTaskAttach.exchange(false);
        if (WorkerBusy() && !(attach && WaitWorkerIdleFor(20))) return;
        auto* player = RE::PlayerCharacter::GetSingleton();
        if (!player) return;
        for (auto& ip : g_instances) {
            if (!ip) continue;
            if (!ip->layers) LayersMaintain(*ip, player, true, true);
            if (!ip->ext) ExtMaintain(*ip, player, true, true);
            else {
                ExtShellMaintain(*ip, player, true);
                if (hsp::ext::Alive(*ip->ext)) {
                    for (int i = 0; i < 3 && hsp::ext::PartsPending(*ip->ext); ++i)
                        ExtAttachMore(*ip, player, true);
                }
                if (!ip->fine) FineMaintain(*ip, player, true, true);
                SplitMaintain(*ip, player, true, true);
            }
        }
        for (auto& sp : g_npcs) {
            if (!sp || !sp->inst || sp->fadeDir || !NpcAlive(*sp)) continue;
            auto* a = NpcActor(*sp);
            if (!a) continue;
            auto& in = *sp->inst;
            if (!in.layers) LayersMaintain(in, a, false, true);
            if (in.ext) ExtShellMaintain(in, a, true);
            else if (in.npcLength) {
                ExtMaintainBody(in, a, false, true);
                SyncExtTrim(in);
            }
        }
    });
}

void QueueNpcMaintenance() {
    if (g_npcTaskQueued.exchange(true)) return;
    auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) { g_npcTaskQueued = false; return; }
    tasks->AddTask([] {
        std::lock_guard lk(g_hairLock);
        g_npcTaskQueued = false;
        if (WorkerBusy() && !WaitWorkerIdleFor(20)) return;
        NpcMaintenance(RE::PlayerCharacter::GetSingleton());
    });
}

struct NearBody {
    hsp::world::BodyCache cache;
    std::vector<hs::Capsule> cols;
    float pad = 0;
    std::uint32_t padFrame = 0;
    std::uint32_t lastSeen = 0;
};
auto& g_nearBodies = *new std::unordered_map<RE::FormID, NearBody>();

void AppendNearCapsules(const std::vector<hs::Capsule>& src, const hs::V3& head, float maxDist, std::uint8_t addFlags,
                        std::vector<hs::Capsule>& dst) {
    for (hs::Capsule cap : src) {
        const hs::V3 mid = (cap.a + cap.b) * 0.5f;
        const float reach = maxDist + hs::len(cap.b - cap.a) * 0.5f + cap.r;
        const hs::V3 d = mid - head;
        if (hs::dot(d, d) > reach * reach) continue;
        cap.flags |= addFlags;
        if (addFlags & hs::kColExternal) cap.flags &= static_cast<std::uint8_t>(~hs::kColOwnHead);
        dst.push_back(cap);
    }
}

void GatherNearbyBodies(RE::PlayerCharacter* player) {
    const auto& c = Cfg();
    g_playerCols = g_world.colliders.size();
    if (!c.collisionsOn || !c.npcCollisions) {
        for (auto& s : g_npcs) { s->cols.clear(); s->planes.clear(); }
    }
    if (!c.collisionsOn) return;
    if (!g_fallbackRaceMenu && InOStimScene(player)) hsp::world::GatherSceneBed(player, g_world.planes);

    const auto pp = player->GetPosition();
    const RE::NiPoint3 pHeadNi = HeadPoint(player, nullptr);
    const hs::V3 pHead{pHeadNi.x, pHeadNi.y, pHeadNi.z};

    struct SimActor { NpcSlot* slot; RE::Actor* a; RE::NiPoint3 pos; hs::V3 head; };
    std::vector<SimActor> simNpcs;
    if (c.npcCollisions) {
        for (auto& sp : g_npcs) {
            auto& s = *sp;
            s.cols.clear();
            s.bodyCount = 0;
            if (!NpcAlive(s)) continue;
            auto* a = NpcActor(s);
            if (!a) continue;
            if (g_frame - s.padFrame >= 120) { s.padFrame = g_frame; s.pad = c.armourPadding * hsp::world::ArmourFactor(a); }
            hsp::world::GatherBody(a, s.body, s.pad, c, s.cols, false, &g_hairZones);
            s.bodyCount = s.cols.size();
            const RE::NiPoint3 hNi = HeadPoint(a, s.headNode.get());
            simNpcs.push_back({&s, a, a->GetPosition(), {hNi.x, hNi.y, hNi.z}});
        }
    }

    if (auto* pl = RE::ProcessLists::GetSingleton()) {
        for (auto& h : pl->highActorHandles) {
            auto ap = h.get();
            auto* a = ap.get();
            if (!a || a == player || !a->Get3D(false)) continue;
            const auto pos = a->GetPosition();
            const float dPlayer = pp.GetDistance(pos);
            bool close = dPlayer < 300.0f;
            if (!close) {
                for (const auto& sn : simNpcs) {
                    if (sn.pos.GetDistance(pos) < 260.0f) { close = true; break; }
                }
            }

            if (!close && dPlayer < 1000.0f) close = InOStimScene(a);
            if (!close) continue;
            NearBody& nb = g_nearBodies[a->GetFormID()];
            nb.lastSeen = g_frame;
            if (g_frame - nb.padFrame >= 120 || nb.padFrame == 0) {
                nb.padFrame = g_frame;
                nb.pad = c.armourPadding * hsp::world::ArmourFactor(a);
            }
            nb.cols.clear();
            hsp::world::GatherBody(a, nb.cache, nb.pad, c, nb.cols, true, &g_hairZones);
            AppendNearCapsules(nb.cols, pHead, 65.0f, hs::kColExternal, g_world.colliders);
            for (const auto& sn : simNpcs) {
                if (a != sn.a) AppendNearCapsules(nb.cols, sn.head, 65.0f, hs::kColExternal, sn.slot->cols);
            }
        }
    }

    std::vector<hs::Capsule> own;
    if (g_playerCols > 0) {
        const std::size_t nOwn = std::min(g_playerCols, g_world.colliders.size());
        own.assign(g_world.colliders.begin(), g_world.colliders.begin() + std::ptrdiff_t(nOwn));
        hsp::world::AppendPlayerExternalFace(player, c, own);
    }
    for (std::size_t i = 0; i < simNpcs.size(); ++i) {
        auto& sn = simNpcs[i];
        if (!own.empty()) AppendNearCapsules(own, sn.head, 65.0f, hs::kColExternal, sn.slot->cols);
        if (((g_frame + i) & 1u) == 0) {
            hsp::world::GatherWorldPlanes(sn.a, c, sn.slot->planes);
            if (!g_fallbackRaceMenu && InOStimScene(sn.a)) hsp::world::GatherSceneBed(sn.a, sn.slot->planes);
        }
    }

    for (auto it = g_nearBodies.begin(); it != g_nearBodies.end();) {
        if (g_frame - it->second.lastSeen > 120) it = g_nearBodies.erase(it);
        else ++it;
    }
}

std::shared_ptr<const hs::PartnerHair> PartnerHairFor(const Instance& in) {
    hs::V3 lo, hi;
    if (!in.ext || g_npcs.empty() || !Cfg().collisionsOn || !Cfg().npcCollisions || g_fallbackRaceMenu ||
        !hsp::ext::Bounds(*in.ext, lo, hi)) return {};
    const hs::V3 centre = (lo + hi) * 0.5f;
    const NpcSlot* nearHair[2]{};
    float rank[2] = {1e25f, 1e25f};
    for (const auto& sp : g_npcs) {
        const auto& s = *sp;
        if (!s.solvedHeadFrame || g_frame - s.solvedHeadFrame > 8 || s.selfHidden || !s.headNode ||
            !s.inst || s.inst->wispMode || (!s.onScreen && !s.priority)) continue;
        hs::V3 a, b;
        if (!s.inst->sim.bounds(a, b) || a.x > hi.x + 4 || b.x < lo.x - 4 ||
            a.y > hi.y + 4 || b.y < lo.y - 4 || a.z > hi.z + 4 || b.z < lo.z - 4) continue;
        const hs::V3 delta = (a + b) * 0.5f - centre;
        const float score = hs::dot(delta, delta);
        if (!(score < rank[1]) || !NpcAlive(s) || s.inst->shape->GetAppCulled()) continue;
        const int k = score < rank[0] ? 0 : 1;
        if (!k) { nearHair[1] = nearHair[0]; rank[1] = rank[0]; }
        nearHair[k] = &s;
        rank[k] = score;
    }
    std::shared_ptr<const hs::PartnerHair> result;
    for (const auto* s : nearHair)
        if (s) result = hs::CapturePartnerHair(s->inst->sim, s->solvedHead, ToM34(s->headNode->world), result);
    return result;
}

void NoteDrawnStats(Instance& in, const float* dyn) {
    if ((g_frame & 15u) == 0) {
        const hs::StretchStats ss = in.sim.drawnStretch(dyn, in.mats, (g_frame >> 4) & 7u, 8);
        in.stretchPeak = std::max(in.stretchPeak, ss.maxRatio);
        in.stretchOverPeak = std::max(in.stretchOverPeak, ss.over15);
        in.stretchAbsPeak = std::max(in.stretchAbsPeak, ss.maxAbs);
        in.stretchAbsOverPeak = std::max(in.stretchAbsOverPeak, ss.overAbs);
    }
    const auto& st = in.sim.stats();
    for (int k = 0; k < 4; ++k) in.pushPeak[k] = std::max(in.pushPeak[k], st.maxPush[k]);
    in.pushSdfPeak = std::max(in.pushSdfPeak, st.maxPushHeadSdf);
    in.peakTip = std::max(in.peakTip, st.maxTipOffset);
}

std::string DrawnStatsText(Instance& in) {
    int top = 0;
    for (int k = 1; k < 4; ++k)
        if (in.pushPeak[k] > in.pushPeak[top]) top = k;
    const std::string s = std::format("drawn segments up to {:.2f}x rest ({} over 1.5x in a 1/8 sample; against the rest length "
                                      "itself {:.2f}x, {} over 1.5x), largest push {:.2f} by {} "
                                      "(own body {:.2f}, of it the head SDF {:.2f}; own hands {:.2f}, other actor {:.2f}, world plane {:.2f})",
                                      in.stretchPeak, in.stretchOverPeak, in.stretchAbsPeak, in.stretchAbsOverPeak, in.pushPeak[top],
                                      in.pushPeak[top] > 0.0f ? hs::pushClassName(top) : "none",
                                      in.pushPeak[0], in.pushSdfPeak, in.pushPeak[1], in.pushPeak[2], in.pushPeak[3]);
    in.stretchPeak = 0;
    in.stretchOverPeak = 0;
    in.stretchAbsPeak = 0;
    in.stretchAbsOverPeak = 0;
    for (float& v : in.pushPeak) v = 0;
    in.pushSdfPeak = 0;
    return s;
}

bool NpcCoatWanted(const NpcSlot& s) {
    const auto& c = Cfg();
    return c.coatPass && c.npcWetLook && s.look > 0.01f && s.inst && !s.inst->wispMode;
}
void SendNpcCoat(NpcSlot& s, Instance& in) {
    if (!NpcCoatWanted(s) || !in.mvKey || (in.shape && hsp::helmet::HairShapeHidden(in.shape.get()))) {
        if (in.ext) hsp::ext::SubmitCoat(*in.ext, in.sim, 0.0f, nullptr, nullptr, nullptr);
        if (in.npcCoatSent && in.mvKey) hsp::render::SubmitHairCoat(in.mvKey, nullptr, 0, nullptr, nullptr, nullptr);
        in.npcCoatSent = false;
        return;
    }
    if (!s.onScreen) return;
    static std::vector<float> coat;
    const auto& L = in.sim.layout();
    coat.resize(L.strands);
    double hx = 0, hy = 0, hz = 0;
    for (std::uint32_t k = 0; k < L.strands; ++k) {
        coat[k] = s.look * in.sim.strandPatch(k);
        const hs::V3 q = in.sim.worldPoint(k, 0);
        hx += q.x; hy += q.y; hz += q.z;
    }
    const double inv = L.strands ? 1.0 / L.strands : 0.0;
    const float head[3] = {float(hx * inv), float(hy * inv), float(hz * inv)};
    float tint[3] = {1, 1, 1}, hue[3] = {1, 1, 1};
    if (in.tintMat && MatLive(in)) {
        tint[0] = in.tintMat->tintColor.red; tint[1] = in.tintMat->tintColor.green; tint[2] = in.tintMat->tintColor.blue;
    }
    if (in.tintMat && (in.tint0.red + in.tint0.green + in.tint0.blue) > 0.01f) { hue[0] = in.tint0.red; hue[1] = in.tint0.green; hue[2] = in.tint0.blue; }
    in.npcCoatSent = hsp::render::SubmitHairCoat(in.mvKey, coat.data(), coat.size(), tint, hue, head);
    if (in.ext) hsp::ext::SubmitCoat(*in.ext, in.sim, s.look, tint, hue, head);
}

bool SendExtCoat(Instance& in, float wetness) {
    if (!in.coatMeshSet) return false;
    const bool hidden = in.shape && hsp::helmet::HairShapeHidden(in.shape.get());
    const bool want = !hidden && (in.ext || in.fine || in.splitShapes) && !in.wispMode && Cfg().coatPass && wetness > 0.01f;
    if (!in.ext && !in.fine && !in.splitShapes) return false;
    float tint[3] = {1, 1, 1}, hue[3] = {1, 1, 1}, head[3] = {0, 0, 0};
    if (want) {
        const auto& L = in.sim.layout();
        double hx = 0, hy = 0, hz = 0;
        for (std::uint32_t k = 0; k < L.strands; ++k) {
            const hs::V3 q = in.sim.worldPoint(k, 0);
            hx += q.x; hy += q.y; hz += q.z;
        }
        const double inv = L.strands ? 1.0 / L.strands : 0.0;
        head[0] = float(hx * inv); head[1] = float(hy * inv); head[2] = float(hz * inv);
        if (in.tintMat && MatLive(in)) {
            tint[0] = in.tintMat->tintColor.red; tint[1] = in.tintMat->tintColor.green; tint[2] = in.tintMat->tintColor.blue;
        }
        if (in.tintMat && (in.tint0.red + in.tint0.green + in.tint0.blue) > 0.01f) { hue[0] = in.tint0.red; hue[1] = in.tint0.green; hue[2] = in.tint0.blue; }
    }
    std::uint32_t sent = in.ext ? hsp::ext::SubmitCoat(*in.ext, in.sim, want ? wetness : 0.0f, tint, hue, head) : 0u;
    if (in.fine) sent += hsp::ext::SubmitCoat(*in.fine, in.sim, want ? wetness : 0.0f, tint, hue, head);
    if (in.splitShapes) sent += hsp::ext::SubmitCoat(*in.splitShapes, in.sim, want ? wetness : 0.0f, tint, hue, head);
    return want && sent > 0;
}

bool NpcRainAt(RE::Actor* a, const hsp::Config& c, float& rainMax, float& effRain) {
    const float rainInt = g_world.rainIntensity;
    float npcExp = g_world.exposure;
    const int shelter = hsp::helmet::HeadgearShelterClass(a);
    if (shelter == 2) npcExp = std::min(npcExp, 0.15f);
    else if (shelter == 1) npcExp = std::min(npcExp, 0.40f);
    rainMax = std::clamp(c.rainMaxWet, 0.0f, 1.0f) * (0.45f + 0.55f * std::min(rainInt, 1.0f)) * std::clamp(npcExp * 1.25f, 0.0f, 1.0f);
    auto* cell = a ? a->GetParentCell() : nullptr;
    effRain = rainInt * npcExp;
    return g_world.raining && effRain > 0.02f && cell && !cell->IsInteriorCell();
}
void KeepDrawnPose(Instance& in, const void* data, std::uint32_t dataSize, float stepDt);
float* StartDrawnPose(Instance& in, const void* data, std::uint32_t dataSize, float stepDt);
void FinishDrawnPose(Instance& in, const void* data, std::uint32_t dataSize);
int DrawAheadPose(Instance& in, float dt, bool count = true);
int NpcFullRateNow();

constexpr std::uint32_t kNpcLodStride = 3;
constexpr float kNpcDetailFar = 450.0f, kNpcDetailNear = 350.0f;

constexpr float kNpcMaxDt = 0.045f;
std::uint32_t NpcStride(const NpcSlot& s, int fullRate, float camDist) {
    const bool whole = s.rank < fullRate && camDist < (s.stride > 1 ? kNpcDetailNear : kNpcDetailFar);
    return whole ? 1u : kNpcLodStride;
}

void StepNpcs(float dt, const hs::V3& wind, RE::PlayerCharacter* player) {
    if (g_npcs.empty()) return;
    const auto& c = Cfg();
    const RE::NiPoint3 cam = CameraPos(player);
    const int fullRate = NpcFullRateNow();
    const float dryRate = hs::wet::DryRate(c.dryTime, c.dryGameHours, g_world.timescale);
    int skipDried = 0;
    for (std::size_t i = 0; i < g_npcs.size(); ++i) {
        auto& s = *g_npcs[i];
        if (!NpcAlive(s)) continue;
        auto& in = *s.inst;
        auto* a = NpcActor(s);
        if (s.headNode && !ValidHairPoint(s.headNode->world.translate)) continue;

        if (c.wetnessOn && g_world.skippedHours > 0.0 && s.wet > 0.0f && in.sim.stats().underwater <= 0.02f) {
            float rainMax = 0.0f, effRain = 0.0f;
            const bool rainHere = NpcRainAt(a, c, rainMax, effRain);
            s.wet = hs::wet::AfterSkip(s.wet, g_world.skippedHours, c.dryGameHours, 1.0f, rainHere ? effRain : 0.0f, rainMax,
                                       c.dryTime, c.rainSoakTime);
            ++skipDried;
        }
        EnsurePartitionSetup(in);
        if (!in.wispMode) {
            if (c.helmetHair && c.helmetHairNPCs) hsp::helmet::SyncActor(a, in.shape.get(), in.sim, c);

            else hsp::helmet::RestoreActor(s.formID, a, in.shape.get(), &in.sim, !s.swapped);

            if (c.npcCollisions) hsp::helmet::SyncHeadSdf(a, in.shape.get(), in.sim, c, in.sdf, D3DThreadHere());
            else if (in.sim.hasHeadSDF()) in.sim.clearHeadSDF();
        }
        if (!s.fadeDir) LayersMaintain(in, a, false);
        if (in.npcLength || in.ext) {
            ExtMaintainBody(in, a, false, false);
            SyncExtTrim(in);
        }
        EarSyncAndLog(in, a);
        if (in.shape->GetAppCulled()) continue;

        if (c.wetnessOn) {
            const float d = std::clamp(std::isfinite(dt) ? dt : 0.0f, 0.0f, 0.25f);
            float rainMax = 0.0f, effRain = 0.0f;
            const bool rainHere = NpcRainAt(a, c, rainMax, effRain);
            if (in.sim.stats().underwater > 0.02f) s.wet += d / 2.0f;
            else if (rainHere && s.wet < rainMax) s.wet = std::min(rainMax, s.wet + (d / std::max(c.rainSoakTime, 1.0f)) * effRain);
            else if (rainHere && s.wet > rainMax) s.wet = std::max(rainMax, s.wet - d * dryRate * 0.65f);
            else s.wet -= d * dryRate;
            s.wet = std::clamp(s.wet, 0.0f, 1.0f);
        } else s.wet = 0;
        RememberNpcWet(s.formID, s.wet);
        const float npcGrease = CharStyle(s.formID, hsp::length::Kind::kGrease);
        s.look = hs::wet::LookWet(c.npcWetLook ? s.wet : 0.0f, npcGrease);
        in.lookWet = s.look;
        ApplyLook(in, s.look);
        SendNpcCoat(s, in);
        ApplyShadows(in);

        ApplyAlphaCutoff(in);
        const bool fading = NpcFadeTick(s);
        {
            float stale = 0.0f;
            for (auto& n : s.ownBones) {
                if (!n || !n->parent) continue;
                const RE::NiTransform w = n->parent->world * n->local;
                stale = std::max(stale, n->world.translate.GetDistance(w.translate));
                n->world = w;
            }
            s.ownStaleMax = std::max(s.ownStaleMax, stale);
            if (stale > 0.5f) ++s.ownStaleFrames;
        }

        bool ok = true;
        for (std::size_t b = 0; b < in.bones.size(); ++b) {
            if (!in.bones[b]) { ok = false; break; }
            in.mats[b] = ToM34(in.bones[b]->world * in.skinToBone[b]);
        }
        hs::WriteGuard wg;
        const bool useWg = ok && c.collisionsOn && c.npcCollisions;
        if (useWg) wg = {&in.mats, &s.cols, &s.planes, c.p.colliderMargin, c.p.headMargin};

        if (in.resultReady) {
            PresentExtensions(in);
            {
                auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
                RE::BSSpinLockGuard guard(dyn.lock);
                if (dyn.dynamicData && dyn.dataSize >= std::size_t(in.sim.vertexCount() + (in.sim.writesKeptCards() ? in.sim.layout().extra : 0u)) * 16u) {
                    hs::TangentOut to;
                    const bool tan = TangentTarget(in, to);
                    in.sim.write(static_cast<float*>(dyn.dynamicData), useWg ? &wg : nullptr, tan ? &to : nullptr, ViewFor(in), LayersCentres(in));
                    if (in.ext) hsp::ext::WriteDrape(*in.ext, in.sim, static_cast<float*>(dyn.dynamicData));
                    NoteDrawnStats(in, static_cast<const float*>(dyn.dynamicData));
                    s.fadeWritten = in.sim.reveal();

                    if (in.ext || (in.aheadArm > 0 && !fading)) {
                        KeepDrawnPose(in, dyn.dynamicData, dyn.dataSize, in.jobDt);
                        if (in.aheadArm > 0) --in.aheadArm;
                    } else if (!in.heldPose.empty()) {
                        std::vector<std::uint8_t>().swap(in.heldPose);
                        std::vector<std::uint8_t>().swap(in.heldExtra);
                        std::vector<std::uint8_t>().swap(in.aheadPrev);
                    }
                }
            }
            UploadTangents(in);
            LayersAfterWrite(in);
            in.resultReady = false;
            s.workerMsSum += in.workerMs;
            ++s.steps;
        } else if (c.async && s.onScreen && !fading && !in.wispMode) {
            in.aheadArm = kAheadArm;
            DrawAheadPose(in, g_frameDt);
        }

        if (ok && !in.wispMode && s.onScreen && s.wet > 0.12f) TickDrips(in, a, dt, s.wet, false, &in.jobCols, in.jobIn.waterZ);
        else {
            in.dripPosSet = false;
            in.drip.reset();
            in.dripBurst = 0.0f;
            in.dripUnder = false;
        }
        s.accDt = std::min(s.accDt + (std::isfinite(dt) ? dt : 0.0f), 0.25f);
        if (!ok) continue;

        if (in.npcLength && !s.onScreen) {
            const auto p = HeadPoint(a, s.headNode.get());
            if (OnScreen(p) || OnScreen({p.x, p.y, p.z - 45.0f})) {
                s.onScreen = true;
                s.lastOnScreen = std::chrono::steady_clock::now();
            }
        }
        const bool warming = in.ext && in.npcWarm && !hsp::ext::AddedShown(*in.ext, 0);
        if (in.npcWarm) --in.npcWarm;
        if (!s.onScreen && !s.priority && !fading && !warming) continue;
        hs::FrameInput fi;
        fi.wind = wind;
        fi.inScene = !g_fallbackRaceMenu && InOStimScene(a);
        const float wz = a->GetWaterHeight();
        fi.waterZ = (std::isfinite(wz) && wz > -1e29f) ? wz : -1e30f;
        fi.wetness = c.wetnessOn ? s.wet : 0.0f;
        fi.curl = CharStyle(s.formID, hsp::length::Kind::kCurl);
        fi.grease = npcGrease;
        fi.tailBundle = s.swapped && in.ext && hsp::ext::RigidTie(*in.ext);
        fi.cameraDist = cam.GetDistance(HeadPoint(a, s.headNode.get()));
        s.stride = NpcStride(s, fullRate, fi.cameraDist);
        const float stepDt = g_frozen ? FrozenDt(in.sim) : s.accDt;
        if (s.headNode) {
            s.solvedHead = ToM34(s.headNode->world);
            s.solvedHeadFrame = g_frame;
        }
        if (!g_frozen) s.accDt = 0;
        if (c.async) {
            in.jobMats = in.mats;
            in.jobCols = s.cols;
            in.jobPlanes = s.planes;
            in.jobIn = fi;
            in.jobP = c.p;
            in.jobP.strandStride = s.stride;
            in.jobP.maxDt = std::max(in.jobP.maxDt, kNpcMaxDt);
            in.jobP.fixedStep = 0.0f;
            in.jobDt = stepDt;
            in.jobQueued = true;
            LayersQueue(in);
            ExtQueue(in);
            if (in.jobIn.tailBundle) in.jobIn.tiePose = hsp::ext::TiePose(*in.ext);
            g_jobList.push_back(&in);
        } else {
            fi.colliders = &s.cols;
            fi.planes = &s.planes;
            const auto c0 = std::chrono::steady_clock::now();
            hs::Params np = c.p;
            np.strandStride = s.stride;
            np.maxDt = std::max(np.maxDt, kNpcMaxDt);
            np.fixedStep = 0.0f;
            if (fi.tailBundle) {
                ExtQueue(in);
                fi.tiePose = hsp::ext::TiePose(*in.ext);
            }
            in.sim.step(in.mats, stepDt, np, fi);
            ExtSync(in, stepDt, np, fi);
            s.workerMsSum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
            ++s.steps;
            {
                auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
                RE::BSSpinLockGuard guard(dyn.lock);
                if (dyn.dynamicData && dyn.dataSize >= std::size_t(in.sim.vertexCount() + (in.sim.writesKeptCards() ? in.sim.layout().extra : 0u)) * 16u) {
                    hs::TangentOut to;
                    const bool tan = TangentTarget(in, to);
                    in.sim.write(static_cast<float*>(dyn.dynamicData), useWg ? &wg : nullptr, tan ? &to : nullptr, ViewFor(in), LayersCentres(in));
                    if (in.ext) hsp::ext::WriteDrape(*in.ext, in.sim, static_cast<float*>(dyn.dynamicData));
                    NoteDrawnStats(in, static_cast<const float*>(dyn.dynamicData));
                    s.fadeWritten = in.sim.reveal();
                    if (in.ext) KeepDrawnPose(in, dyn.dynamicData, dyn.dataSize, stepDt);
                }
            }

            if (!in.ext) {
                std::vector<std::uint8_t>().swap(in.heldPose);
                std::vector<std::uint8_t>().swap(in.heldExtra);
                std::vector<std::uint8_t>().swap(in.aheadPrev);
            }
            UploadTangents(in);
            LayersSync(in, c.p);
        }
    }
    static auto lastSkipLog = std::chrono::steady_clock::time_point{};
    if (skipDried && std::chrono::steady_clock::now() - lastSkipLog >= std::chrono::seconds(2)) {
        lastSkipLog = std::chrono::steady_clock::now();
        spdlog::info("wetness: {} wet NPC hair(s) dried by the {:.2f} game hours that passed outside the frames", skipDried, g_world.skippedHours);
    }
}

void PublishStats() {
    hsp::menu::LiveStats ls;
    for (auto& s : g_npcs) {
        if (s->pinned) ++ls.npcPinned;
        else if (!s->leaving) ++ls.npcs;
        if (s->steps) ls.npcMs += float(s->workerMsSum / s->steps);
        if (!ls.npcList.empty()) ls.npcList += ", ";
        ls.npcList += std::format("{} ({})", s->label.substr(0, s->label.rfind(' ')), s->why);
    }
    ls.hairs = int(g_instances.size());
    ls.wind = g_windNow;
    ls.wetness = g_world.wetness;
    ls.colliders = int(g_world.colliders.size());
    ls.renderer = hsp::render::StatusLine();
    for (auto& ip : g_instances) {
        ls.guides = std::max(ls.guides, int(ip->sim.stats().guides));
        ls.pinned = std::max(ls.pinned, int(ip->sim.stats().pinned));
        ls.guidePeak = std::max(ls.guidePeak, ip->sim.stats().guidePeak);
    }
    for (auto& ip : g_instances) {
        ls.air = std::max(ls.air, ip->sim.stats().airSpeed);
        ls.underwater = std::max(ls.underwater, ip->sim.stats().underwater);
    }
    g_lastAir = ls.air;
    for (auto& ip : g_instances) {
        const auto& st = ip->sim.stats();
        ls.peakTip = std::max(ls.peakTip, ip->panelPeak);
        ls.atLimit = std::max(ls.atLimit, st.atBound);
        ls.resets += st.resets;
        if (ip->panelSteps) ls.msPerFrame += float(ip->panelMs / ip->panelSteps);
        ip->panelMs = 0; ip->panelSteps = 0; ip->panelPeak = 0;
    }
    hsp::menu::Publish(ls);
}

float* StartDrawnPose(Instance& in, const void* data, std::uint32_t dataSize, float stepDt) {
    const std::size_t bytes = std::size_t(in.sim.vertexCount()) * 16u;
    if (bytes > dataSize) { in.heldPose.clear(); in.heldExtra.clear(); in.aheadPrev.clear(); return nullptr; }
    const std::uint32_t resets = in.sim.stats().resets, repeated = in.sim.stats().repeatedPoses;
    in.drawnOn = false;
    if (in.paced) {
        const bool same = in.heldPose.size() == bytes && in.heldFrom == data && in.heldSize == dataSize && resets == in.aheadResets;
        if (!same || in.fineGone) {
            in.aheadPrev.clear();
        } else if (std::fabs(in.jobTime - in.poseTime) > 1e-6) {
            in.aheadPrev.swap(in.heldPose);
            in.extraWas.swap(in.heldExtra);
            in.poseWasTime = in.poseTime;
        }
        in.poseTime = in.jobTime;
        in.fineGone = false;
    } else if (in.heldPose.size() == bytes && in.heldFrom == data && in.heldSize == dataSize && resets == in.aheadResets &&
        repeated == in.aheadRepeated && std::isfinite(stepDt) && stepDt > 1e-4f) {
        in.aheadPrev.swap(in.heldPose);
        in.aheadGap = stepDt;
    } else {
        in.aheadPrev.clear();
    }
    in.aheadResets = resets;
    in.aheadRepeated = repeated;
    in.aheadAge = 0;
    in.heldPose.resize(bytes);
    in.heldFrom = data;
    in.heldSize = dataSize;
    return reinterpret_cast<float*>(in.heldPose.data());
}
void FinishDrawnPose(Instance& in, const void* data, std::uint32_t dataSize) {
    const std::size_t bytes = std::size_t(in.sim.vertexCount()) * 16u;

    const std::size_t extraBytes = std::size_t(in.sim.heldKeptCount()) * 16u;
    const std::size_t end = bytes + std::size_t(in.sim.layout().extra) * 16u;
    if (extraBytes > 0 && extraBytes <= end - bytes && end <= dataSize) {
        in.heldExtraOffset = end - extraBytes;
        in.heldExtra.resize(extraBytes);
        std::memcpy(in.heldExtra.data(), static_cast<const std::uint8_t*>(data) + in.heldExtraOffset, extraBytes);
    } else {
        in.heldExtra.clear();
    }
}
void KeepDrawnPose(Instance& in, const void* data, std::uint32_t dataSize, float stepDt) {
    if (float* to = StartDrawnPose(in, data, dataSize, stepDt)) {
        std::memcpy(to, data, std::size_t(in.sim.vertexCount()) * 16u);
        FinishDrawnPose(in, data, dataSize);
    }
}

const std::vector<std::uint8_t>& ShownPose(const Instance& in) {
    return in.drawnOn && in.drawnPose.size() == in.heldPose.size() ? in.drawnPose : in.heldPose;
}

int HoldDrawnPose(Instance& in, bool count = true, bool verifyOnly = false) {
    if (in.wispMode || !in.shape || in.heldPose.empty()) return 0;
    auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (!dyn.dynamicData || dyn.dynamicData != in.heldFrom || dyn.dataSize != in.heldSize || dyn.dataSize < in.heldPose.size()) return 0;
    const auto& pose = ShownPose(in);
    bool changed = std::memcmp(dyn.dynamicData, pose.data(), pose.size()) != 0;
    if (changed && !verifyOnly) std::memcpy(dyn.dynamicData, pose.data(), pose.size());
    if (!in.heldExtra.empty() && in.heldExtraOffset + in.heldExtra.size() <= dyn.dataSize) {
        auto* exDst = static_cast<std::uint8_t*>(dyn.dynamicData) + in.heldExtraOffset;
        const auto& extra = in.drawnOn && in.extraDrawn.size() == in.heldExtra.size() ? in.extraDrawn : in.heldExtra;
        if (std::memcmp(exDst, extra.data(), extra.size()) != 0) {
            if (!verifyOnly) std::memcpy(exDst, extra.data(), extra.size());
            changed = true;
        }
    }
    if (count) ++in.heldFrames;
    return changed ? 2 : 1;
}

bool FinePoseHeld(Instance& in) {
    auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    return in.fine && dyn.dynamicData && dyn.dynamicData == in.heldFrom && dyn.dataSize == in.heldSize && dyn.dataSize >= in.heldPose.size() &&
           hsp::ext::FineSame(*in.fine, static_cast<const float*>(dyn.dynamicData), reinterpret_cast<const float*>(ShownPose(in).data()), in.sim.layout().points);
}

std::uint64_t LengthShapeBit(const RE::NiAVObject* shape) {
    return std::uint64_t{1} << ((reinterpret_cast<std::uintptr_t>(shape) >> 4) & 63);
}
void RestoreLengthPose(RE::NiAVObject* object, bool visible) {
    if (!(g_lengthShapes.load(std::memory_order_relaxed) & LengthShapeBit(object))) return;
    std::unique_lock lk(g_hairLock, std::try_to_lock);
    if (!lk || !Cfg().enabled) return;
    auto restore = [&](Instance& in) {
        if (!in.shape || !((in.extTrim && in.ext) || in.fine || SplitOpen(in)) || in.heldPose.empty()) return false;
        if (visible ? in.shape.get() != object : in.shape->parent != object) return false;
        const int result = !(in.extTrim && in.ext) && !SplitOpen(in) && FinePoseHeld(in) ? 1 : HoldDrawnPose(in, false);
        if (!visible) {
            if (result == 2) ++in.faceRestores;
            return false;
        }
        ++in.guardCalls;
        if (!result) ++in.guardInvalid;
        if (result == 2) ++in.guardRestores;
        if (Cfg().debugLog && result && HoldDrawnPose(in, false, true) == 1) ++in.guardVerified;
        return true;
    };
    for (const auto& ip : g_instances) if (restore(*ip)) return;
    for (const auto& sp : g_npcs) if (sp->inst && sp->inst->ext && restore(*sp->inst)) return;
}

using FacePass = void (*)(RE::BSFaceGenNiNode*, RE::NiUpdateData&, std::uint32_t);
using VisiblePass = void (*)(RE::BSDynamicTriShape*, RE::NiCullingProcess&, std::int32_t);
FacePass g_facePass = nullptr;
VisiblePass g_visiblePass = nullptr;
void LengthFacePass(RE::BSFaceGenNiNode* face, RE::NiUpdateData& data, std::uint32_t flags) {
    g_facePass(face, data, flags);
    RestoreLengthPose(face, false);
}
void LengthVisiblePass(RE::BSDynamicTriShape* shape, RE::NiCullingProcess& process, std::int32_t group) {
    RestoreLengthPose(shape, true);
    g_visiblePass(shape, process, group);
}
void InstallLengthGuard() {
    REL::Relocation<std::uintptr_t> node{ RE::VTABLE_BSFaceGenNiNode[0] };
    REL::Relocation<std::uintptr_t> tri{ RE::VTABLE_BSDynamicTriShape[0] };
    const auto faceSlot = REL::Relocate(0x2C, 0x2C, 0x2D);
    const auto slot = REL::Relocate(0x34, 0x34, 0x35);
    g_facePass = reinterpret_cast<FacePass>(node.write_vfunc(faceSlot, LengthFacePass));
    g_visiblePass = reinterpret_cast<VisiblePass>(tri.write_vfunc(slot, LengthVisiblePass));
    spdlog::info("installed: BSFaceGenNiNode::UpdateDownwardPass (vtable slot {:#x})", faceSlot);
    spdlog::info("installed: BSDynamicTriShape::OnVisible (vtable slot {:#x})", slot);
}
void LogLengthGuard(Instance& in) {
    if (in.guardCalls || in.faceRestores)
        spdlog::debug("hair length '{}': {} visible passes, {} poses restored, {} verified, {} changed buffers skipped, {} FaceGen restores, {}/{} render checks matched",
                      in.name, in.guardCalls, in.guardRestores, in.guardVerified, in.guardInvalid, in.faceRestores, in.renderMatches, in.renderChecks);
    in.guardCalls = in.guardRestores = in.guardVerified = in.guardInvalid = 0;
    in.faceRestores = in.renderChecks = in.renderMatches = 0;
}

int DrawAheadPose(Instance& in, float dt, bool count) {
    if (in.wispMode || !in.shape || in.heldPose.empty()) return 0;

    if (in.layers || in.ext || SplitOpen(in) || (in.fine && hsp::ext::FineShown(*in.fine))) return HoldDrawnPose(in, count);
    if (std::isfinite(dt) && dt > 0) in.aheadAge = std::min(in.aheadAge + dt, 0.25f);
    if (in.aheadPrev.size() != in.heldPose.size()) return HoldDrawnPose(in, count);
    auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
    RE::BSSpinLockGuard guard(dyn.lock);
    if (!dyn.dynamicData || dyn.dynamicData != in.heldFrom || dyn.dataSize != in.heldSize || dyn.dataSize < in.heldPose.size()) return 0;
    if (count) ++in.heldFrames;
    int res = 3;
    if (!hs::drawAhead(static_cast<float*>(dyn.dynamicData), reinterpret_cast<const float*>(in.heldPose.data()),
                       reinterpret_cast<const float*>(in.aheadPrev.data()), in.heldPose.size() / 16u, in.aheadAge, in.aheadGap)) {
        std::memcpy(dyn.dynamicData, in.heldPose.data(), in.heldPose.size());
        res = 2;
    } else {
        if (count) ++in.aheadFrames;
    }
    if (!in.heldExtra.empty() && in.heldExtraOffset + in.heldExtra.size() <= dyn.dataSize) {
        auto* exDst = static_cast<std::uint8_t*>(dyn.dynamicData) + in.heldExtraOffset;
        if (std::memcmp(exDst, in.heldExtra.data(), in.heldExtra.size()) != 0)
            std::memcpy(exDst, in.heldExtra.data(), in.heldExtra.size());
    }
    return res;
}

void PlaceStrands(Instance& in, void* data, std::uint32_t dataSize, bool late) {
    if (!in.paced || in.heldPose.empty() || data != in.heldFrom || dataSize != in.heldSize || dataSize < in.heldPose.size()) return;
    const float k = in.aheadPrev.size() == in.heldPose.size() ? hs::poseShare(g_poseClock.want(), in.poseTime, in.poseWasTime) : 0.0f;
    const double gap = in.poseTime - in.poseWasTime;
    in.drawnOn = k != 0.0f;
    const bool extra = !in.heldExtra.empty() && in.heldExtraOffset + in.heldExtra.size() <= dataSize;
    if (in.drawnOn) {
        in.drawnPose.resize(in.heldPose.size());
        const std::size_t per = std::size_t(in.sim.layout().points) * 2;
        hs::drawBetween(reinterpret_cast<float*>(in.drawnPose.data()), reinterpret_cast<const float*>(in.heldPose.data()),
                        reinterpret_cast<const float*>(in.aheadPrev.data()), in.heldPose.size() / 16u / per, per, k, gap, Cfg().p.parallel);
        in.extraDrawn = in.heldExtra;
        if (extra && in.extraWas.size() == in.heldExtra.size())
            hs::drawBetween(reinterpret_cast<float*>(in.extraDrawn.data()), reinterpret_cast<const float*>(in.heldExtra.data()),
                            reinterpret_cast<const float*>(in.extraWas.data()), in.heldExtra.size() / 16u, 1, k, gap, false);
    } else if (!late) {
        return;
    }
    const auto& pose = ShownPose(in);
    std::memcpy(data, pose.data(), pose.size());
    if (extra) {
        const auto& ex = in.drawnOn ? in.extraDrawn : in.heldExtra;
        std::memcpy(static_cast<std::uint8_t*>(data) + in.heldExtraOffset, ex.data(), ex.size());
    }
}
void KeepCoatVerts(Instance& in, const void* data) {
    if (!in.coatMeshSet || !Cfg().coatPass || in.lookWet <= 0.01f) return;
    g_coatVerts.resize(std::size_t(in.sim.vertexCount()) * 4);
    std::memcpy(g_coatVerts.data(), data, g_coatVerts.size() * 4);
}

void PaceHair(Instance& in, bool cut) {
    in.paced = Cfg().evenFrames && Cfg().async && !in.wispMode;
    const double want = g_poseClock.want();
    const bool par = Cfg().p.parallel;
    if (in.ext) hsp::ext::Pace(*in.ext, in.paced, in.jobTime, want, cut, par);
    if (in.fine) hsp::ext::Pace(*in.fine, in.paced, in.jobTime, want, cut, par);
    if (in.splitShapes) hsp::ext::Pace(*in.splitShapes, in.paced, in.jobTime, want, cut, par);
    if (in.layers) hsp::layers::Pace(*in.layers, in.paced, in.jobTime, want, cut, par);
}

void PlacePose(Instance& in, float dt) {
    if (!in.paced) { DrawAheadPose(in, dt); return; }
    if (in.wispMode || !in.shape || in.heldPose.empty()) return;
    const double want = g_poseClock.want();
    {
        auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (!dyn.dynamicData || dyn.dynamicData != in.heldFrom || dyn.dataSize != in.heldSize) return;
        PlaceStrands(in, dyn.dynamicData, dyn.dataSize, true);
        KeepCoatVerts(in, dyn.dynamicData);
    }
    ++in.heldFrames;
    if (in.drawnOn) ++in.aheadFrames;
    if (in.ext) hsp::ext::Place(*in.ext, want);
    if (in.fine) hsp::ext::Place(*in.fine, want);
    if (in.splitShapes) hsp::ext::Place(*in.splitShapes, want);
    if (in.layers) hsp::layers::Place(*in.layers, want);
}

int NpcFullRateNow() {
    const int full = std::max(0, int(std::lround(Cfg().npcFullRate)));
    return full > 0 ? std::max(1, full - g_npcFullCut) : 0;
}

std::uint64_t g_playerUpdates = 0;

void OnPlayerUpdate(RE::PlayerCharacter* player, float dt) {
    std::lock_guard lk(g_hairLock);
    ++g_playerUpdates;
    if (g_fallbackRaceMenu && WorkerBusy()) {
        auto* tree = player ? player->Get3D(false) : nullptr;
        for (auto& ip : g_instances) {
            if (tree && ip->shape && !InTree(ip->shape.get(), tree)) {
                WaitWorkerIdleFor(8);
                break;
            }
        }
    }
    if (WorkerBusy()) {
        if (std::isfinite(dt) && dt > 0) g_pendingDt = std::min(g_pendingDt + dt, 0.25f);
        ++g_lateFrames;
        ++g_lateSinceLog;
        g_poseClock.tick(dt, true, Cfg().evenFrames);
        if (Cfg().enabled) {
            for (auto& ip : g_instances) PlacePose(*ip, dt);
            for (auto& sp : g_npcs)
                if (sp->inst && sp->onScreen && NpcAlive(*sp)) {
                    sp->inst->aheadArm = kAheadArm;
                    DrawAheadPose(*sp->inst, dt);
                }
        }
        return;
    }
    g_frameDt = (std::isfinite(dt) && dt > 0) ? dt : 0.0f;
    g_poseClock.tick(g_frameDt, false, Cfg().evenFrames);
    ++g_onTimeFrames;

    if (const std::uint32_t n = g_lateFrames + g_onTimeFrames; n >= 60) {
        const int full = std::max(0, int(std::lround(Cfg().npcFullRate)));
        const int was = g_npcFullCut;
        if (g_lateFrames * 100u > n * 8u) {
            g_quietFrames = 0;
            if (!g_npcs.empty() && g_npcFullCut < full - 1) ++g_npcFullCut;
        } else if (g_lateFrames == 0) {
            g_quietFrames += n;
            if (g_quietFrames >= 300 && g_npcFullCut > 0) { --g_npcFullCut; g_quietFrames = 0; }
        } else {
            g_quietFrames = 0;
        }
        if (g_npcs.empty()) g_npcFullCut = 0;

        bool split = false;
        for (const auto& ip : g_instances) split |= ip->split && ip->split->opened() > 0;
        if (split && Cfg().splitAuto && g_lateFrames * 100u > n * 8u) {
            if (g_splitQuiet < 600 && g_splitShare < 1.0f) g_splitWaits = std::min(g_splitWaits * 2u, 40000u);
            g_splitQuiet = 0;
            if (g_splitShare > 0.25f) {
                g_splitShare = std::max(g_splitShare - 0.15f, 0.25f);
                spdlog::info("split ends: the solver was late in {} of the last {} frames: {:.0f}% of the strands split now", g_lateFrames, n, g_splitShare * 100.0f);
            }
        } else if (g_lateFrames == 0) {
            g_splitQuiet += n;
            if (g_splitQuiet >= g_splitWaits && g_splitShare < 1.0f) {
                g_splitShare = std::min(g_splitShare + 0.15f, 1.0f);
                g_splitQuiet = 0;
            }
        } else {
            g_splitQuiet = 0;
        }
        if (g_npcFullCut != was && g_cutLogs++ < 20)
            spdlog::info("NPC strands: the solver worker was late in {} of the last {} frames: {} NPC hair(s) solve every strand now (iNPCFullRate {}){}",
                         g_lateFrames, n, NpcFullRateNow(), full, g_cutLogs == 20 ? " (no more of these lines)" : "");
        g_lateFrames = g_onTimeFrames = 0;
    }
    if (g_pendingDt > 0 && !g_frozen) { dt += g_pendingDt; g_pendingDt = 0; }
    ++g_frame;
    ApplyPanelChanges();

    {
        static bool tidLogged = false;
        if (!tidLogged) {
            tidLogged = true;
            spdlog::info("threads: hair update on thread {} ({})", ::GetCurrentThreadId(),
                         g_fallbackActive ? "driven from the render hook" : "PlayerCharacter::Update");
        }
        if (g_renderTid.load() == 0) ++g_tidWaitFrames;
    }

    if (!Cfg().liveTangents || !Cfg().enabled) {
        for (auto& ip : g_instances) StopTangents(*ip);
        for (auto& sp : g_npcs)
            if (sp->inst) StopTangents(*sp->inst);
    }
    if (g_frame % 15 == 0) PublishStats();

    if (player && (g_frame % 5 == 0 || (g_npcSoon && g_frame % 2 == 0) ||
                   g_npcEditsEpoch != hsp::length::Epoch() || g_npcFollowersOnly != Cfg().npcFollowersOnly)) {
        if (g_fallbackActive) QueueNpcMaintenance();
        else NpcMaintenance(player);
    }
    if (!Cfg().enabled || !player) { SyncNativeLocks(nullptr); return; }
    auto* root = player->Get3D(false);

    for (auto it = g_instances.begin(); it != g_instances.end();) {
        auto& in = **it;

        const char* why = !in.shape ? "no shape"
                          : !in.shape->parent ? "the engine took the hair shape out of the tree"
                          : root != in.root3d ? "the player's 3D was rebuilt"
                          : !InTree(in.shape.get(), root) ? "the engine replaced the face node (old hair left the tree)"
                                              : nullptr;
        if (why) {
            spdlog::info("'{}': {}", in.name, why);
            Detach(in, false, player, false);
            it = g_instances.erase(it);
            StartReattachPoll(why);
        } else {
            ++it;
        }
    }
    if (g_instances.empty()) { hsp::render::ClearSubmitted(); hsp::render::SetPlayerHairCoat(false); }
    if (const std::uint32_t serial = hsp::helmet::PlayerHeadEquipSerial(); serial != g_headSerialSeen) {
        g_headSerialSeen = serial;
        StartReattachPoll("head-slot equip change");
    }
    if (!root) { SyncNativeLocks(nullptr); return; }
    PollDiscover(player);
    SyncNativeLocks(player);
    const hs::V3 wind = ReadWind(player);
    hs::FrameInput frameIn;
    frameIn.wind = wind;
    frameIn.inScene = !g_fallbackRaceMenu && InOStimScene(player);
    frameIn.lateBones = g_fallbackActive && !g_fallbackRaceMenu && !frameIn.inScene;
    g_windNow = hs::len(wind);

    float underwater = 0;
    for (auto& ip : g_instances) underwater = std::max(underwater, ip->sim.stats().underwater);

    g_hairZones.clear();
    {
        hs::V3 lo, hi;
        for (auto& ip : g_instances)
            if (!ip->wispMode && ip->sim.bounds(lo, hi)) g_hairZones.push_back({lo, hi});
        for (auto& ip : g_instances)
            if (ip->ext && hsp::ext::Bounds(*ip->ext, lo, hi)) g_hairZones.push_back({lo, hi});
        for (auto& sp : g_npcs)
            if (sp->inst && !sp->inst->wispMode && sp->inst->sim.bounds(lo, hi)) g_hairZones.push_back({lo, hi});
        for (auto& sp : g_npcs)
            if (sp->inst && sp->inst->ext && hsp::ext::Bounds(*sp->inst->ext, lo, hi)) g_hairZones.push_back({lo, hi});
    }
    if (g_frozen) {
        g_world.kick = {};
        g_world.skippedHours = 0;
    } else {
        hsp::world::Gather(player, dt, underwater, Cfg(), g_world, &g_hairZones);
        GatherNearbyBodies(player);
    }
    frameIn.colliders = &g_world.colliders;
    frameIn.planes = &g_world.planes;
    frameIn.waterZ = g_world.waterZ;
    frameIn.wetness = g_world.wetness;

    if (auto* cam = RE::PlayerCamera::GetSingleton(); cam && cam->cameraRoot) {
        const auto& c = cam->cameraRoot->world.translate;
        const auto pp = player->GetPosition();
        const float dx = c.x - pp.x, dy = c.y - pp.y, dz = c.z - (pp.z + 110.0f);
        frameIn.cameraDist = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    g_dtSum += std::isfinite(dt) ? dt : 0.0;

    bool extCoatWanted = false;
    for (auto& ip : g_instances) {
        auto& in = *ip;

        hs::FrameInput fin = frameIn;
        fin.curl = CharStyle(in.actorID, hsp::length::Kind::kCurl);
        fin.grease = CharStyle(in.actorID, hsp::length::Kind::kGrease);
        const float look = hs::wet::LookWet(g_world.wetness, fin.grease);
        in.lookWet = look;
        EnsurePartitionSetup(in);
        if (!in.wispMode) ApplyLook(in, look);
        if (!in.wispMode && in.shape) {
            if (Cfg().helmetHair) hsp::helmet::SyncActor(player, in.shape.get(), in.sim, Cfg());
            else hsp::helmet::RestoreActor(in.actorID, player, in.shape.get(), &in.sim, true);
            hsp::helmet::SyncHeadSdf(player, in.shape.get(), in.sim, Cfg(), in.sdf, D3DThreadHere());
        }
        if (in.actorID == 0x14 && !g_frozen && !in.rigid && !WorkerBusy()) {
            const char* whyRigid = nullptr;
            if (WantPlayerRigid(in, player, whyRigid)) {
                if (g_fallbackActive) QueuePlayerRigid();
                else SwitchPlayerRigid(in, true, whyRigid);
            }
        }
        LayersMaintain(in, player, true);
        ExtMaintain(in, player, true);
        EarSyncAndLog(in, player);
        for (auto& n : in.rigidBones)
            if (n && n->parent) n->world = n->parent->world * n->local;

        if (in.actorID == 0x14 && !g_frozen) {
            const char* whyRigid = nullptr;
            const bool wantRigid = WantPlayerRigid(in, player, whyRigid);
            if (in.rigid != wantRigid && !WorkerBusy()) {
                if (g_fallbackActive) QueuePlayerRigid();
                else SwitchPlayerRigid(in, wantRigid, whyRigid);
            }
        }
        fin.tailBundle = in.rigid && in.ext && hsp::ext::RigidTie(*in.ext);
        if (in.ext) fin.partnerHair = PartnerHairFor(in);
        if (in.actorID == 0x14) CheckSkinBones(in);
        ApplyAlphaCutoff(in);
        ReleaseRigidGrave();
        bool ok = true;
        for (std::size_t b = 0; b < in.bones.size(); ++b) {
            if (!in.bones[b]) { ok = false; break; }
            in.mats[b] = ToM34(in.bones[b]->world * in.skinToBone[b]);
        }
        if (!ok) continue;
        const auto c0 = std::chrono::steady_clock::now();
        if (hs::len(g_world.kick) > 1e-3f) in.sim.addImpulse(g_world.kick);
        hs::WriteGuard wg;
        const bool useWg = Cfg().collisionsOn;
        if (useWg) wg = {&in.mats, &g_world.colliders, &g_world.planes, Cfg().p.colliderMargin, Cfg().p.headMargin};
        bool haveResult = true;
        const bool previewFit = g_fallbackRaceMenu && !in.wispMode && in.sim.hasHelmetFit()
                             && !in.resultReady && in.heldPose.empty();
        bool extSeeded = false;
        const bool doWarmSeed = in.warmSeed && !in.wispMode && !in.resultReady && in.heldPose.empty() && Cfg().async;
        if (previewFit && Cfg().async) {
            in.sim.step(in.mats, 1.0f / 120.0f, Cfg().p, fin);
            in.jobDt = 1.0f / 120.0f;
            in.workerMs = 0;
            in.resultReady = true;
        } else if (doWarmSeed) {
            in.warmSeed = false;
            in.sim.step(in.mats, 1.0f / 60.0f, Cfg().p, fin);
            if (in.ext) {
                hsp::ext::SetSafePoint(!g_fallbackActive);
                ExtQueue(in);
                hsp::ext::Run(*in.ext, in.sim, in.mats, 1.0f / 60.0f, Cfg().p, fin);
                in.jobTime = g_poseClock.now;
                PaceHair(in, true);
                PresentExtensions(in);
                extSeeded = true;
            }
            if (in.layers) {
                LayersQueue(in);
                LayerTails(in);
                hsp::layers::Run(*in.layers, in.sim, in.mats, Cfg().p);
            }
            in.jobDt = 1.0f / 60.0f;
            in.workerMs = 0;
            in.resultReady = true;
        }
        if (in.wispMode) {
            StepWisp(in, dt, fin);
        } else if (Cfg().async) {
            haveResult = in.resultReady;
            if (haveResult && Cfg().logEverySeconds > 0 && Cfg().logEverySeconds <= 3 && in.actorID == 0x14) {
                using Clock = std::chrono::steady_clock;
                static auto due = Clock::time_point{};
                static uint64_t total = 0, results = 0, smoothed = 0;
                const auto& plan = in.sim.stepPlan();
                const auto steps = plan.mode == hs::StepPlan::kFixed ? int(plan.k) : int(plan.mode != hs::StepPlan::kNone);
                total += steps;
                ++results;
                smoothed += in.sim.rateBlend();
                const auto now = Clock::now();
                if (now >= due) {
                    const auto& st = in.sim.stats();
                    spdlog::info("Options sample guides={} rate={} density={:.2f} interval={} extra={} shine={} solved={} followers={} pinned={} worker={:.3f} steps={} bad={} integrated={} results={} smoothed={}",
                        in.jobP.guideBudget, in.jobP.maxPhysicsHz, Cfg().layerDensity, Cfg().tangentInterval, int(Cfg().hairLayers),
                        int(Cfg().liveTangents), in.sim.layout().strands - st.followers - st.pinned, st.followers, st.pinned,
                        in.workerMs, steps, st.nonFinite, total, results, smoothed);
                    due = now + std::chrono::milliseconds(250);
                }
            }
            if (in.resultReady) {
                if (previewFit || doWarmSeed) in.jobTime = g_poseClock.now;
                PaceHair(in, previewFit || extSeeded || in.sim.stats().resets != in.aheadResets);

                if (!previewFit && !extSeeded) PresentExtensions(in);
                {
                    auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
                    RE::BSSpinLockGuard guard(dyn.lock);
                    if (dyn.dynamicData && dyn.dataSize >= std::size_t(in.sim.vertexCount() + (in.sim.writesKeptCards() ? in.sim.layout().extra : 0u)) * 16u) {
                        hs::TangentOut to;
                        const bool tan = TangentTarget(in, to);
                        float* copy = StartDrawnPose(in, dyn.dynamicData, dyn.dataSize, in.jobDt);
                        WriteStrands(in, static_cast<float*>(dyn.dynamicData), useWg ? &wg : nullptr, tan ? &to : nullptr, copy);
                        if (in.ext) hsp::ext::WriteDrape(*in.ext, in.sim, static_cast<float*>(dyn.dynamicData));
                        in.sim.committedKept();
                        NoteDrawnStats(in, static_cast<const float*>(dyn.dynamicData));
                        FineAfterWrite(in, dyn.dynamicData, copy, tan ? &to : nullptr, in.jobDt);
                        if (copy) FinishDrawnPose(in, dyn.dynamicData, dyn.dataSize);
                        if (copy) PlaceStrands(in, dyn.dynamicData, dyn.dataSize, false);
                        KeepCoatVerts(in, dyn.dynamicData);
                    }
                }
                UploadTangents(in);
                SplitShow(in);
                if (previewFit) {
                    spdlog::info("RaceMenu: first helmet pose for '{}' written={}, shell={}", in.name,
                                 !in.heldPose.empty(), in.sim.hasHelmetShell());
                } else {
                    LayersAfterWrite(in);
                }
                in.resultReady = false;
                in.workerMsSum += in.workerMs;
            } else {
                PlacePose(in, g_frameDt);
            }
            in.jobMats = in.mats;
            in.jobCols = g_world.colliders;
            in.jobPlanes = g_world.planes;
            in.jobIn = fin;
            in.jobP = Cfg().p;
            if (in.actorID == 0x14 && !g_fallbackRaceMenu && !fin.inScene && !in.wispMode && !in.split) {
                in.jobP.guideBudget = static_cast<uint32_t>(Cfg().guideCount);
                if (!g_frozen && !in.ext) in.jobP.maxPhysicsHz = static_cast<uint32_t>(Cfg().physicsHz);
            }
            in.jobDt = g_frozen ? FrozenDt(in.sim) : dt;
            in.jobTime = g_poseClock.now;
            in.jobQueued = true;
            LayersQueue(in);
            ExtQueue(in);
            if (in.jobIn.tailBundle && in.ext) in.jobIn.tiePose = hsp::ext::TiePose(*in.ext);
            if (in.split) in.split->queue(in.sim);
            g_jobList.push_back(&in);
        } else {
            if (fin.tailBundle && in.ext) {
                hsp::ext::SetSafePoint(!g_fallbackActive);
                ExtQueue(in);
                fin.tiePose = hsp::ext::TiePose(*in.ext);
            }
            const float syncDt = g_frozen ? FrozenDt(in.sim) : dt;
            SplitSync(in);
            if (in.split) {
                in.split->queue(in.sim);
                in.split->stepMain(in.sim, in.mats, syncDt, Cfg().p, fin);
            } else {
                in.sim.step(in.mats, syncDt, Cfg().p, fin);
            }
            fin.tiePose = nullptr;
            PaceHair(in, true);
            ExtSync(in, syncDt, Cfg().p, fin);
            if (in.split) in.split->finish(in.sim, syncDt);
            in.workerMsSum += 0;
            in.heldPose.clear();
            in.heldExtra.clear();
            in.aheadPrev.clear();
            {
                auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
                RE::BSSpinLockGuard guard(dyn.lock);
                if (dyn.dynamicData && dyn.dataSize >= std::size_t(in.sim.vertexCount() + (in.sim.writesKeptCards() ? in.sim.layout().extra : 0u)) * 16u) {
                    hs::TangentOut to;
                    const bool tan = TangentTarget(in, to);
                    WriteStrands(in, static_cast<float*>(dyn.dynamicData), useWg ? &wg : nullptr, tan ? &to : nullptr);
                    if (in.ext) hsp::ext::WriteDrape(*in.ext, in.sim, static_cast<float*>(dyn.dynamicData));
                    in.sim.committedKept();
                    FineAfterWrite(in, dyn.dynamicData, nullptr, tan ? &to : nullptr, syncDt);
                    if (in.extTrim || in.fine || SplitOpen(in)) KeepDrawnPose(in, dyn.dynamicData, dyn.dataSize, syncDt);
                    NoteDrawnStats(in, static_cast<const float*>(dyn.dynamicData));
                }
            }
            UploadTangents(in);
            SplitShow(in);
            LayersSync(in, Cfg().p);
        }
        if (!in.wispMode) {
            ApplyShadows(in);
            TickDrips(in, player, dt, g_world.wetness, true, &g_world.colliders, g_world.waterZ);
        }
        if (!in.wispMode && haveResult && (Cfg().testLines || (Cfg().coatPass && look > 0.01f))) {
            const auto& L = in.sim.layout();
            g_renderPts.resize(std::size_t(L.strands) * L.points * 3);
            for (std::uint32_t s = 0, k = 0; s < L.strands; ++s)
                for (std::uint32_t j = 0; j < L.points; ++j, k += 3) {
                    const hs::V3 q = in.sim.worldPoint(s, j);
                    g_renderPts[k] = q.x; g_renderPts[k + 1] = q.y; g_renderPts[k + 2] = q.z;
                }
            g_renderMob.resize(L.strands);
            for (std::uint32_t s = 0; s < L.strands; ++s) g_renderMob[s] = in.sim.strandMobility(s);

            g_renderCoat.assign(L.strands, 0.0f);
            const bool hidden = in.shape && hsp::helmet::HairShapeHidden(in.shape.get());
            if (!hidden && Cfg().coatPass && look > 0.01f)
                for (std::uint32_t s = 0; s < L.strands; ++s) g_renderCoat[s] = look * in.sim.strandPatch(s);
            hsp::render::Submit(g_renderPts, L.strands, L.points, g_renderMob, g_renderCoat);
        }
        extCoatWanted |= SendExtCoat(in, look);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        in.msSum += ms; ++in.steps; in.panelMs += ms; ++in.panelSteps;
        in.peakTip = std::max(in.peakTip, in.sim.stats().maxTipOffset);
        in.panelPeak = std::max(in.panelPeak, in.sim.stats().maxTipOffset);
    }
    std::uint64_t lengthShapes = 0;
    for (const auto& ip : g_instances) {
        if (!(ip->extTrim || ip->fine || SplitOpen(*ip)) || !ip->shape || ip->heldPose.empty()) continue;
        lengthShapes |= LengthShapeBit(ip->shape.get());
        if (ip->shape->parent) lengthShapes |= LengthShapeBit(ip->shape->parent);
    }
    hsp::render::SetPlayerHairCoat(extCoatWanted);

    const auto now = std::chrono::steady_clock::now();
    if (Cfg().logEverySeconds > 0 && now - g_lastStats > std::chrono::seconds(Cfg().logEverySeconds)) {
        WaitWorkerIdle();
        const double real = std::chrono::duration<double>(now - g_lastStats).count();
        if (g_lastStats.time_since_epoch().count() != 0 && real > 0)
            spdlog::info("world: game time / real time {:.2f}, air {:.0f}, weather {:.0f}, wind {:.0f}%, length wind {:.0f}%, moving {:.0f}%, wet {:.0f}%, colliders {} (gear {}, armour pad {:.1f}, planes {}), water {}, raining {} (rain {:.2f}, sky exposure {:.2f}), fire heat {:.2f}, timescale {:.0f}",
                         g_dtSum / real, g_lastAir, g_windNow, 100.0f * Cfg().p.windResponse / hs::Params::kMenuWind,
                         100.0f * Cfg().hang.wind, 100.0f * Cfg().p.moveWind / hs::Params::kMenuMoveWind, g_world.wetness * 100.0f, g_world.colliders.size(), g_world.gear,
                         g_world.armourPad, g_world.planes.size(),
                         g_world.waterZ > -1e29f ? std::format("{:.0f}", g_world.waterZ) : std::string("none"), g_world.raining,
                         g_world.rainIntensity, g_world.exposure, g_world.heat, g_world.timescale);
        g_dtSum = 0;
        g_lastStats = now;
        if (g_pool && !g_batchMs.empty()) {
            std::vector<double> b = g_batchMs;
            std::sort(b.begin(), b.end());
            spdlog::info("solver pool: {} thread(s), {} batches: {:.2f} ms median, {:.2f} ms 95th percentile, {:.2f} ms longest (start to the "
                         "last hair's end); {} frame(s) came while one still ran (no hair stepped in them)",
                         g_pool->threads(), b.size(), b[b.size() / 2], b[std::min(b.size() - 1, b.size() * 95 / 100)], b.back(), g_lateSinceLog);
            g_batchMs.clear();
            g_lateSinceLog = 0;
        }
        for (auto& ip : g_instances) {
            auto& in = *ip;

            if (!in.wispMode && in.tintMat && MatLive(in) && in.lookWet > 0.01f)
                spdlog::info("'{}': wet look at {:.0f}%: tint {:.2f} {:.2f} {:.2f} (dry {:.2f} {:.2f} {:.2f}; {}), clearcoat {}", in.name,
                             in.lookWet * 100.0f, in.tintMat->tintColor.red, in.tintMat->tintColor.green, in.tintMat->tintColor.blue,
                             in.tint0.red, in.tint0.green, in.tint0.blue,
                             hsp::render::CommunityShadersLoaded() ? "Community Shaders: power fWetDeepen, x (1 - fWetDarken)" : "x (1 - fWetDarkenVanilla)",
                             Cfg().coatPass ? "on" : "off");
            if (!in.steps) continue;
            LogLengthGuard(in);
            const auto& st = in.sim.stats();
            if (Cfg().async)
                spdlog::info("'{}': worker thread {:.3f} ms/step (main thread {:.3f} ms/frame below); {} frames drew the last pose again "
                             "(the worker had no finished step), {} of them ahead along the hair's last motion",
                             in.name, in.workerMsSum / in.steps, in.msSum / in.steps, in.heldFrames, in.aheadFrames);
            in.workerMsSum = 0;
            in.heldFrames = 0;
            in.aheadFrames = 0;
            spdlog::info("'{}': {:.3f} ms/frame over {} frames, peak tip offset {:.2f} (limit {:.2f}), tips at limit now {:.0f}%, resets {}, non-finite {}, repeated poses held {}, "
                         "bone-target segments over 1.15x rest shortened now {} (FSMP stretch); head fit {} strands / {} points kept clear of the head (up to {:.2f}, built in {:.1f} ms)",
                         in.name, in.msSum / in.steps, in.steps, in.peakTip, Cfg().p.freedomTip, st.atBound * 100.0f, st.resets, st.nonFinite,
                         st.repeatedPoses - in.lastRepeated, st.targetClamped, in.sim.headFixStrands(), in.sim.headFixPoints(), in.sim.headFixMax(), in.sim.headFixMs());
            in.lastRepeated = st.repeatedPoses;
            if (!in.wispMode) spdlog::info("'{}': {}", in.name, DrawnStatsText(in));
            if (in.split)
                spdlog::info("'{}': {}; {:.0f}% of the strands allowed, {:.3f} ms/frame on the main thread", in.name, in.split->stats(),
                             100.0f * std::clamp(Cfg().splitShare, 0.0f, 1.0f) * (Cfg().splitAuto ? g_splitShare : 1.0f),
                             in.splitMs / std::max<std::uint32_t>(in.splitFrames, 1));
            in.splitMs = 0;
            in.splitFrames = 0;
            in.msSum = 0; in.steps = 0; in.peakTip = 0;
            if (in.tanUploads && !in.tanQueued)
                spdlog::info("'{}': live tangents: {:.0f} KB uploaded per frame in {:.1f} boxes ({} uploads since the last line)", in.name,
                             in.tanKB / in.tanUploads, double(in.tanBoxes) / in.tanUploads, in.tanUploads);
            else if (in.tanUploads) LogQueuedTangents(in, "'" + in.name + "'");
            if (in.tanCadence.poses) {
                const auto& t = in.tanCadence;
                spdlog::info("'{}': tangent schedule base interval={} packed={} visited={} refresh={} poses={} uploadKB/pose={:.1f}",
                    in.name, t.interval, t.work, t.visits, t.forced, t.poses, in.tanKB / double(t.poses));
                in.tanCadence.resetStats();
            }
            in.tanKB = 0; in.tanUploads = 0; in.tanBoxes = 0; in.tanMerged = 0;
        }
        if (!g_npcs.empty()) {
            std::string list;
            for (auto& sp : g_npcs) {
                list += std::format("{}{} ({}, rank {}, {:.0f} units{}, {:.2f} ms/step{}, wet {:.0f}%)", list.empty() ? "" : "; ", sp->label, sp->why, sp->rank,
                                    sp->dist, sp->onScreen ? "" : ", off screen", sp->steps ? sp->workerMsSum / sp->steps : 0.0,
                                    sp->stride > 1 ? std::format(", 1 strand in {} solved", sp->stride) : std::string(), sp->wet * 100.0f);
                sp->workerMsSum = 0;
                sp->steps = 0;
            }
            spdlog::info("NPC strands {}/{}{}: {}", std::count_if(g_npcs.begin(), g_npcs.end(), [](const auto& p) { return !p->leaving; }),
                         int(std::lround(Cfg().npcMax)),
                         g_npcFullCut > 0 ? std::format(" (the worker was late: {} solve every strand, iNPCFullRate {})", NpcFullRateNow(),
                                                        int(std::lround(Cfg().npcFullRate)))
                                          : std::string(),
                         list);
            for (auto& sp : g_npcs) {
                if (!sp->inst || sp->inst->wispMode) continue;
                auto& in = *sp->inst;
                const auto& st = in.sim.stats();
                spdlog::info("NPC '{}': peak tip offset {:.2f} (limit {:.2f}), tips at limit now {:.0f}%, repeated poses held {}, "
                             "frames without a step {} ({} drawn ahead), {}; "
                             "own hair bones left by the engine up to {:.2f} units from the head ({} frames over 0.5, set by us), resting {:.0f}%", sp->label,
                             in.peakTip, Cfg().p.freedomTip, st.atBound * 100.0f, st.repeatedPoses - in.lastRepeated, in.heldFrames,
                             in.aheadFrames, DrawnStatsText(in), sp->ownStaleMax, sp->ownStaleFrames, st.resting * 100.0f);
                in.heldFrames = 0;
                in.aheadFrames = 0;
                sp->ownStaleMax = 0;
                sp->ownStaleFrames = 0;
                in.lastRepeated = st.repeatedPoses;
                in.peakTip = 0;
                if (in.tanUploads && in.tanQueued) LogQueuedTangents(in, "NPC '" + sp->label + "'");
                in.tanKB = 0; in.tanUploads = 0; in.tanBoxes = 0; in.tanMerged = 0;
            }
        }

        if (const std::string t = hsp::tangpu::StatsText(); !t.empty()) spdlog::info("{}", t);
    }

    if (!g_fallbackRaceMenu) StepNpcs(dt, wind, player);
    for (const auto& sp : g_npcs) {
        const auto& ip = sp->inst;
        if (!ip || !ip->extTrim || !ip->shape || ip->heldPose.empty()) continue;
        lengthShapes |= LengthShapeBit(ip->shape.get());
        if (ip->shape->parent) lengthShapes |= LengthShapeBit(ip->shape->parent);
    }
    g_lengthShapes.store(lengthShapes, std::memory_order_relaxed);
    Dispatch(std::move(g_jobList));
    g_jobList.clear();
}

using UpdateFn = void (*)(RE::PlayerCharacter*, float);
UpdateFn g_origUpdate = nullptr;
bool g_firstCall = true;

std::chrono::steady_clock::time_point g_lastUpdate{}, g_lastFallback{};
unsigned g_fallbackSwitches = 0;
void FallbackDrive() {
    const auto now = std::chrono::steady_clock::now();
    if (g_lastUpdate.time_since_epoch().count() == 0) return;
    auto* ui = RE::UI::GetSingleton();
    const bool paused = ui && ui->GameIsPaused();

    const bool raceMenu = paused && Cfg().raceMenuHair && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    if (paused && !raceMenu) return;
    if (now - g_lastUpdate < std::chrono::milliseconds(raceMenu ? 8 : 250)) return;
    const bool frozen = !raceMenu && TimeFrozen();

    static std::uint32_t s_lastFallbackFc = 0;
    auto* gfx = RE::BSGraphics::State::GetSingleton();
    const std::uint32_t fc = gfx ? gfx->GetFrameCount() : 0u;
    if (g_fallbackActive) {
        if (fc != 0u && fc == s_lastFallbackFc) return;
        if (fc == 0u && now - g_lastFallback < std::chrono::milliseconds(8)) return;
    }
    s_lastFallbackFc = fc;
    float dt = g_fallbackActive ? std::chrono::duration<float>(now - g_lastFallback).count() : 1.0f / 60.0f;
    g_lastFallback = now;
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (!player) return;
    if (!g_fallbackActive) {
        g_fallbackActive = true;
        g_fallbackSince = now;
        if (g_fallbackSwitches++ < 3)
            spdlog::info("PlayerCharacter::Update silent for 250 ms ({}): driving the hair from the world render hook",
                         raceMenu ? "RaceMenu" : frozen ? "time is frozen: the hair keeps its pose" : "scene / paused AI");
    }

    const DWORD tid = ::GetCurrentThreadId();
    hsp::helmet::SetGpuReadThread(tid);
    g_fallbackRaceMenu = raceMenu;
    g_frozen = frozen;
    OnPlayerUpdate(player, frozen ? 0.0f : std::clamp(dt, 0.0f, 0.1f));
    g_frozen = false;
    g_fallbackRaceMenu = false;
    if (g_hookAltTid.load(std::memory_order_relaxed)) hsp::helmet::SetGpuReadThread(0ul);
}

bool RegisterHairMV(Instance& in, bool player) {
    if (in.wispMode || !in.shape || in.partSetupPending) return false;
    const auto& L = in.sim.layout();
    const std::uint32_t nv = L.strands * L.points * 2;
    const auto& sk = in.sim.pointSkin();
    if (sk.size() != std::size_t(L.strands) * L.points) return false;

    const std::uint8_t* src = nullptr;
    std::uint32_t stride = 0, uvOff = 0;
    const char* source = "the vertex buffer copy";
    if (in.vcOk && !in.vcBufs.empty() && in.vcBufs[0]) {
        const auto& vb = *in.vcBufs[0];
        if (vb.map.empty() && vb.count >= nv && vb.uvOff + 4 <= vb.stride && vb.data.size() >= std::size_t(nv) * vb.stride) {
            src = vb.data.data();
            stride = vb.stride;
            uvOff = vb.uvOff;
        }
    }

    if (!src) if (auto* skin = in.shape->GetGeometryRuntimeData().skinInstance.get(); skin && skin->skinPartition) {
        auto* part = skin->skinPartition.get();
        auto* bd = part->numPartitions ? part->partitions[0].buffData : nullptr;
        if (bd && bd->rawVertexData && part->vertexCount >= nv) {
            auto vd = bd->vertexDesc;
            if (vd.HasFlag(RE::BSGraphics::Vertex::VF_UV) && vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0) + 4 <= vd.GetSize()) {
                src = bd->rawVertexData;
                stride = vd.GetSize();
                uvOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
                source = "the skin partition's CPU vertex data";
            }
        }
    }
    if (!src) {
        if (!in.mvSrcLogged) {
            in.mvSrcLogged = true;
            spdlog::info("'{}': motion vectors waiting: no usable UV source yet (buffer copy {}, retrying)", in.name,
                         in.vcOk ? "split over partitions" : "not made");
        }
        return false;
    }
    hsp::render::CoatMesh m;
    m.strands = L.strands;
    m.points = L.points;
    m.uv.resize(std::size_t(nv) * 2);
    for (std::uint32_t v = 0; v < nv; ++v) {
        std::uint16_t h[2];
        std::memcpy(h, src + std::size_t(v) * stride + uvOff, 4);
        m.uv[v * 2] = HalfToFloat(h[0]);
        m.uv[v * 2 + 1] = HalfToFloat(h[1]);
        if (!(std::fabs(m.uv[v * 2]) < 16.0f) || !(std::fabs(m.uv[v * 2 + 1]) < 16.0f)) {
            spdlog::info("'{}': motion vectors off: UVs from {} are not plausible (vertex {})", in.name, source, v);
            in.mvRetry = 0xFFFFFFFFu;
            return false;
        }
    }
    m.boneIdx.resize(sk.size() * 4);
    m.weights.resize(sk.size() * 4);
    for (std::size_t i = 0; i < sk.size(); ++i)
        for (int k = 0; k < 4; ++k) { m.boneIdx[i * 4 + k] = sk[i].bone[k]; m.weights[i * 4 + k] = sk[i].w[k]; }
    if (MatLive(in) && in.mat->diffuseTexture && in.mat->diffuseTexture->rendererTexture)
        m.diffuse = in.mat->diffuseTexture->rendererTexture->resourceView;
    if (!m.diffuse) return false;
    if (auto* ap = in.shape->GetGeometryRuntimeData().alphaProperty.get()) m.alphaRef = float(ap->alphaThreshold) / 255.0f;
    const auto key = reinterpret_cast<std::uintptr_t>(in.shape.get());
    if (!hsp::render::SetHairMesh(key, m, player)) return false;
    in.mvKey = key;
    spdlog::info("'{}' ({:08X}): motion-vector mesh registered, UVs from {}", in.name, in.actorID, source);
    return true;
}

constexpr float kNpcMotionRange = 450.0f;
void SubmitMotionFrames() {
    if (!Cfg().enabled || !hsp::render::WantsHairFrames()) return;
    static std::uint32_t tick = 0;
    static std::vector<float> bones;
    ++tick;
    auto send = [&](Instance& in, bool player) {
        if (in.wispMode || !in.shape || hsp::helmet::HairShapeHidden(in.shape.get())) return;
        if (!in.mvKey) {
            if (tick < in.mvRetry || WorkerBusy()) return;
            in.mvRetry = tick + 60;
            if (!RegisterHairMV(in, player)) return;
        }
        bones.resize(in.bones.size() * 12);
        for (std::size_t b = 0; b < in.bones.size(); ++b) {
            if (!in.bones[b]) return;
            const hs::M34 mt = ToM34(in.bones[b]->world * in.skinToBone[b]);
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) bones[b * 12 + r * 4 + c] = mt.m[r][c];
        }
        const std::uint32_t nv = in.sim.vertexCount();
        auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (!dyn.dynamicData || dyn.dataSize < nv * 16u) return;
        if (!hsp::render::SubmitHairFrame(in.mvKey, static_cast<const float*>(dyn.dynamicData), nv, bones.data(), in.bones.size()))
            in.mvKey = 0;
    };

    const bool motion = hsp::render::HairFramesForMotion();
    if (motion)
        for (auto& ip : g_instances) send(*ip, ip->actorID == 0x14);
    for (auto& sp : g_npcs)
        if (sp->inst && sp->onScreen && NpcAlive(*sp) && ((motion && (sp->priority || sp->dist < kNpcMotionRange)) || NpcCoatWanted(*sp))) {
            send(*sp->inst, false);
            if (sp->inst->ext) hsp::ext::SubmitMotion(*sp->inst->ext, WorkerBusy());
        }

    if (!motion && hsp::render::HairFramesForPlayerCoat()) {
        const bool busyNow = WorkerBusy();
        for (auto& ip : g_instances) {
                if (ip->ext) hsp::ext::SubmitMotion(*ip->ext, busyNow);
                if (ip->fine) hsp::ext::SubmitMotion(*ip->fine, busyNow);
                if (ip->splitShapes) hsp::ext::SubmitMotion(*ip->splitShapes, busyNow);
            }
    }
    if (!motion) return;

    const bool busy = WorkerBusy();
    for (auto& ip : g_instances)
        if (ip->layers) hsp::layers::SubmitMotion(*ip->layers, busy);
    for (auto& ip : g_instances) {
            if (ip->ext) hsp::ext::SubmitMotion(*ip->ext, busy);
            if (ip->fine) hsp::ext::SubmitMotion(*ip->fine, busy);
            if (ip->splitShapes) hsp::ext::SubmitMotion(*ip->splitShapes, busy);
        }
    for (auto& sp : g_npcs)
        if (sp->inst && sp->inst->layers && sp->onScreen && (sp->priority || sp->dist < kNpcMotionRange) && NpcAlive(*sp)) hsp::layers::SubmitMotion(*sp->inst->layers, busy);
}

void FrameTick() {
    hsp::gpu::RenderThread();
    hsp::report::PollKey();
    std::lock_guard lk(g_hairLock);
    if (g_renderTid.load() == 0) {
        g_renderTid = ::GetCurrentThreadId();
        spdlog::info("threads: world render hook on thread {}", g_renderTid.load());
    }

    hsp::tangpu::Flush();
    if (Cfg().debugLog) {
        for (auto& ip : g_instances) {
            if (!ip->extTrim || ip->heldPose.empty()) continue;
            ++ip->renderChecks;
            if (HoldDrawnPose(*ip, false, true) == 1) ++ip->renderMatches;
        }
    }
    SubmitMotionFrames();
    FallbackDrive();

    {
        static std::uint64_t seenUpdates = 0;
        static std::uint32_t lastFc = 0, holdFrames = 0, holdRewritten = 0, holdLogs = 0;
        static std::chrono::steady_clock::time_point lastMark{};
        const auto now = std::chrono::steady_clock::now();
        auto* st = RE::BSGraphics::State::GetSingleton();
        const std::uint32_t fc = st ? st->GetFrameCount() : 0u;
        if (fc != lastFc || now - lastMark > std::chrono::milliseconds(50)) {
            lastFc = fc;
            lastMark = now;
            if (Cfg().enabled && g_playerUpdates == seenUpdates) {
                int r = 0;
                for (auto& ip : g_instances) r = std::max(r, HoldDrawnPose(*ip, false));
                if (r) { ++holdFrames; if (r == 2) ++holdRewritten; }
            } else if (holdFrames) {
                if (holdFrames >= 3 && holdLogs++ < 20)
                    spdlog::info("no hair update for {} frames (a menu that pauses the game, or PlayerCharacter::Update silent): "
                                 "the game had put the hair's own pose into it in {} of them; the last drawn pose went back each time",
                                 holdFrames, holdRewritten);
                holdFrames = 0;
                holdRewritten = 0;
            }
            seenUpdates = g_playerUpdates;
        }
    }

    for (auto& ip : g_instances) {
        auto& in = *ip;
        if (in.wispMode || !in.coatMeshSet || g_coatVerts.empty() || !Cfg().coatPass || in.lookWet <= 0.01f) continue;

        if (in.shape && hsp::helmet::HairShapeHidden(in.shape.get())) {
            hsp::render::SubmitCoatFrame(nullptr, 0, nullptr, 0, nullptr);
            break;
        }
        std::vector<float> bones(in.bones.size() * 12);
        bool ok = true;
        for (std::size_t b = 0; b < in.bones.size() && ok; ++b) {
            if (!in.bones[b]) { ok = false; break; }
            const hs::M34 m = ToM34(in.bones[b]->world * in.skinToBone[b]);
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) bones[b * 12 + r * 4 + c] = m.m[r][c];
        }
        float tint[3] = {1, 1, 1};
        if (in.tintMat && MatLive(in)) {
            tint[0] = in.tintMat->tintColor.red; tint[1] = in.tintMat->tintColor.green; tint[2] = in.tintMat->tintColor.blue;
        }
        if (ok) hsp::render::SubmitCoatFrame(g_coatVerts.data(), g_coatVerts.size(), bones.data(), bones.size(), tint);
        break;
    }
    if (WorkerBusy()) return;
    for (auto& ip : g_instances) TickWetColours(*ip, ip->lookWet);
}
void HookedUpdate(RE::PlayerCharacter* a_this, float a_delta) {
    g_updateTid.store(::GetCurrentThreadId(), std::memory_order_relaxed);
    g_updNoHook.fetch_add(1, std::memory_order_relaxed);

    hsp::helmet::SetGpuReadThread(g_hookAltTid.load(std::memory_order_relaxed) ? 0ul : ::GetCurrentThreadId());
    g_origUpdate(a_this, a_delta);
    g_lastUpdate = std::chrono::steady_clock::now();
    if (g_fallbackActive) { g_fallbackActive = false; if (g_fallbackSwitches <= 3) spdlog::info("PlayerCharacter::Update is back: driving from it again"); }
    if (g_firstCall) { g_firstCall = false; spdlog::info("PlayerCharacter::Update reaches the plugin"); }
    g_frozen = TimeFrozen();
    OnPlayerUpdate(a_this, g_frozen ? 0.0f : a_delta);
    g_frozen = false;
}

bool HasStrandTag(const char* model) {
    std::ifstream f(std::filesystem::path("Data") / "Meshes" / model, std::ios::binary);
    if (!f) return false;
    std::string data(std::size_t(1) << 16, ' ');
    f.read(data.data(), std::streamsize(data.size()));
    data.resize(std::size_t(f.gcount()));
    return data.find("v1;points=") != std::string::npos;
}

void RedirectStrandTris() {
    auto* dh = RE::TESDataHandler::GetSingleton();
    if (!dh) return;
    std::size_t parts = 0, slots = 0, foreign = 0;
    std::string example, other;
    for (auto* hp : dh->GetFormArray<RE::BGSHeadPart>()) {
        if (!hp) continue;
        const char* m = hp->GetModel();
        if (!m || !*m) continue;
        std::filesystem::path rel(m);
        if (rel.extension() != ".nif" && rel.extension() != ".NIF") continue;
        rel.replace_extension(".strands.tri");
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path("Data") / "Meshes" / rel, ec)) continue;
        if (!HasStrandTag(m)) {
            ++foreign;
            if (other.empty()) other = m;
            continue;
        }
        const std::string relStr = rel.string();
        bool any = false;
        for (auto& mt : hp->morphs) {
            const char* t = mt.GetModel();
            if (!t || !*t) continue;
            mt.SetModel(relStr.c_str());
            ++slots;
            any = true;
        }
        if (any) { ++parts; if (example.empty()) example = std::format("{} -> {}", hp->GetFormEditorID() ? hp->GetFormEditorID() : m, relStr); }
    }
    spdlog::info("strand tris: {} head parts ({} morph slots) now use their hair's .strands.tri{}", parts, slots,
                 example.empty() ? std::string() : " (e.g. " + example + ")");
    if (foreign)
        spdlog::warn("{} head parts use another mod's hair mesh and get no strands (e.g. {}). Hair Strands has to win these files: put it below the other hair mod",
                     foreign, other);
}

void FixKnownRecords() {
    auto* dh = RE::TESDataHandler::GetSingleton();
    if (!dh) return;
    constexpr const char* kUnlocked = "Vanilla hair remake_Unlocked.esp";
    auto* elfLine = dh->LookupForm<RE::BGSHeadPart>(0x9E2, kUnlocked);
    auto* humanLine = dh->LookupForm<RE::BGSHeadPart>(0x9D3, kUnlocked);
    if (!elfLine || !humanLine) return;
    int fixed = 0;
    for (const RE::FormID id : { RE::FormID(0xAC7), RE::FormID(0xAC8) }) {
        auto* hp = dh->LookupForm<RE::BGSHeadPart>(id, kUnlocked);
        if (!hp) continue;
        for (auto& part : hp->extraParts) {
            if (part == elfLine) {
                part = humanLine;
                ++fixed;
            }
        }
    }
    if (fixed)
        spdlog::info("record fixes: {} VHR Unlocked orc-to-female-human hair(s) now use the human hairline (00_HairLineMaleOrc_to_female_human_12)", fixed);
}

void OnMessage(SKSE::MessagingInterface::Message* m) {
    if (!m) return;
    switch (m->type) {
    case SKSE::MessagingInterface::kPostLoad:
        hsp::render::ObserveCall();
        hsp::menu::Register(Cfg());
        break;
    case SKSE::MessagingInterface::kDataLoaded:
        InstallLengthGuard();
        hsp::world::RegisterEvents();
        hsp::helmet::RegisterEvents();
        hsp::length::InstallEvents();
        hsp::report::InstallInput();
        hsp::render::Install();
        hsp::gpu::Install();
        hsp::gpu::Options(Cfg().enabled && Cfg().gpuHair, Cfg().gpuNpcs);
        FixKnownRecords();
        RedirectStrandTris();
        hsp::npchair::Load([](const char* model) { return !LayoutFromNif(model).empty(); });
        if (auto* dh = RE::TESDataHandler::GetSingleton()) {
            g_ostimFactions[0] = dh->LookupForm<RE::TESFaction>(0xD93, "OStim.esp");
            g_ostimFactions[1] = dh->LookupForm<RE::TESFaction>(0xECA, "OStim.esp");
            spdlog::info("NPC strands: OStim factions {}", g_ostimFactions[0] || g_ostimFactions[1] ? "found (scene partners come first)" : "not loaded");
        }
        break;
    case SKSE::MessagingInterface::kPreLoadGame:
        hsp::menu::PublishNpcChoices({});
        g_playerHairStart = PlayerHairStart::loading;
        SyncNativeLocks(nullptr);
        DetachAll(false);
        DropNpcs(false);
        hsp::helmet::ResetAll(false);
        g_npcRetry.clear();
        g_npcWetMem.clear();
        g_npcEdits.clear();
        g_npcSettings = {};
        g_npcEditsEpoch = UINT32_MAX;
        g_layersLastShown.clear();
        g_nearBodies.clear();
        hsp::world::ResetCaches();
        hsp::world::ForgetGameClock();
        g_restCache.clear();
        g_detachedShapes.clear();
        g_pollUntil = {};
        g_discoverSig.clear();
        break;
    case SKSE::MessagingInterface::kPostLoadGame:
        g_loggedNone = false;
        g_layoutCache.clear();
        g_headSerialSeen = hsp::helmet::PlayerHeadEquipSerial();
        g_restCache.clear();
        hsp::world::ForgetGameClock();
        g_playerHairStart = PlayerHairStart::pending;
        break;
    case SKSE::MessagingInterface::kNewGame:
        hsp::menu::PublishNpcChoices({});
        g_loggedNone = false;
        g_layoutCache.clear();
        g_headSerialSeen = hsp::helmet::PlayerHeadEquipSerial();
        g_restCache.clear();
        g_npcWetMem.clear();
        g_npcRetry.clear();
        g_npcEdits.clear();
        g_npcSettings = {};
        g_npcEditsEpoch = UINT32_MAX;
        g_layersLastShown.clear();
        hsp::world::ForgetGameClock();
        g_playerHairStart = PlayerHairStart::pending;
        break;
    default:
        break;
    }
}

}

hsp::layers::D3D hsp::layers::CurrentD3D() { return LayersD3D(); }

namespace {
std::string JsonEsc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
        else if (c < 0x20) o += std::format("\\u{:04x}", unsigned(c));
        else o += char(c);
    }
    return o;
}
std::string JsonF(float v) { return std::isfinite(v) ? std::format("{:.6g}", v) : std::string("null"); }
}

void hsp::report::SaveNow(const char* source) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard lk(g_hairLock);
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (!player) { spdlog::warn("hair report ({}): no player: not saved", source); return; }
    const bool idle = WaitWorkerIdleFor(300);
    std::vector<hsp::report::Shape> shapes;
    std::vector<std::string> notes;
    std::string hairsJson;
    std::uint32_t hairIdx = 0;
    std::vector<hs::V3> probeHair;
    for (auto& ip : g_instances) {
        Instance& in = *ip;
        if (in.actorID != 0x14 || !in.shape) continue;
        if (in.wispMode) { notes.push_back("hair '" + in.name + "' runs as a wisp rig (bones only): not in the report"); continue; }
        const hs::Layout& L = in.sim.layout();
        const std::uint32_t NV = in.sim.vertexCount(), nb = std::uint32_t(in.bones.size());
        if (!NV || !nb || !L.points || in.skinToBone.size() != nb) continue;

        std::vector<hs::M34> mats(nb);
        std::uint32_t headIdx = 0;
        bool bonesOk = true;
        for (std::uint32_t b = 0; b < nb; ++b) {
            if (!in.bones[b]) { bonesOk = false; break; }
            mats[b] = ToM34(in.bones[b]->world * in.skinToBone[b]);
            if (in.bones[b]->name == "NPC Head [Head]") headIdx = b;
        }
        if (!bonesOk) { notes.push_back("hair '" + in.name + "': a skin bone is gone: not in the report"); continue; }

        std::vector<float> dyn4((std::size_t(NV) + L.extra) * 4, 0.0f);
        std::uint32_t src = hsp::report::kSourceDynamic;
        bool haveExtra = false;
        float keptVsShape = -1.0f;
        {
            auto& dyn = in.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            const bool shapeOk = dyn.dynamicData && dyn.dataSize >= NV * 16u;
            if (idle && shapeOk && L.extra && dyn.dataSize >= dyn4.size() * sizeof(float)) {
                const std::size_t offset = std::size_t(NV) * 16u;
                std::memcpy(dyn4.data() + NV * 4u, static_cast<const std::uint8_t*>(dyn.dynamicData) + offset, std::size_t(L.extra) * 16u);
                if (!in.heldExtra.empty() && in.heldFrom == dyn.dynamicData && in.heldSize == dyn.dataSize &&
                    in.heldExtraOffset >= offset && in.heldExtraOffset + in.heldExtra.size() <= dyn4.size() * sizeof(float))
                    std::memcpy(reinterpret_cast<std::uint8_t*>(dyn4.data()) + in.heldExtraOffset, in.heldExtra.data(), in.heldExtra.size());
                haveExtra = true;
            }
            if (in.heldPose.size() == std::size_t(NV) * 16u) {
                std::memcpy(dyn4.data(), in.heldPose.data(), in.heldPose.size());
                src = hsp::report::kSourceKept;
                if (shapeOk) {
                    keptVsShape = 0.0f;
                    const float* fp = static_cast<const float*>(dyn.dynamicData);
                    for (std::size_t v = 0; v < NV; ++v)
                        for (int k = 0; k < 3; ++k) keptVsShape = std::max(keptVsShape, std::fabs(fp[v * 4 + k] - dyn4[v * 4 + k]));
                }
            } else if (shapeOk) {
                std::memcpy(dyn4.data(), dyn.dynamicData, std::size_t(NV) * 16u);
            }
        }
        if (src != hsp::report::kSourceKept && idle) {
            in.mats = mats;
            hs::WriteGuard wg;
            const bool useWg = Cfg().collisionsOn;
            if (useWg) wg = {&in.mats, &g_world.colliders, &g_world.planes, Cfg().p.colliderMargin, Cfg().p.headMargin};
            in.sim.write(dyn4.data(), useWg ? &wg : nullptr, nullptr, ViewFor(in), nullptr);
            if (in.ext && dyn4.size() >= (std::size_t(in.sim.vertexCount()) + L.extra) * 4)
                hsp::ext::WriteDrape(*in.ext, in.sim, dyn4.data());
            src = hsp::report::kSourceRewrite;
        }
        hsp::report::Shape m;
        m.name = in.name;
        m.kind = hsp::report::kMainStrand;
        m.units = L.strands;
        m.points = L.points;
        m.visible = (!in.shape->GetAppCulled() && !in.shape->GetFlags().any(RE::NiAVObject::Flag::kHidden)) ? 1u : 0u;
        m.source = src;
        m.hair = hairIdx;
        m.world.resize(std::size_t(NV) * 3);
        m.unit.resize(L.strands);
        const auto& skin = in.sim.pointSkin();
        for (std::uint32_t v = 0; v < NV; ++v) {
            hs::M34 mt = hs::M34::zero();
            float ws = 0.0f;
            if (v / 2 < skin.size()) {
                const hs::PointSkin& sk = skin[v / 2];
                for (int k = 0; k < 4; ++k)
                    if (sk.w[k] > 0.0f && sk.bone[k] < nb) { mt.addScaled(mats[sk.bone[k]], sk.w[k]); ws += sk.w[k]; }
            }
            if (ws < 1e-4f) mt = mats[headIdx];
            const hs::V3 w = mt.point({dyn4[v * 4], dyn4[v * 4 + 1], dyn4[v * 4 + 2]});
            m.world[std::size_t(v) * 3] = w.x; m.world[std::size_t(v) * 3 + 1] = w.y; m.world[std::size_t(v) * 3 + 2] = w.z;
        }
        {
            const std::uint32_t step = std::max<std::uint32_t>(1, NV / 2 / 48);
            for (std::uint32_t p = 0; p < NV / 2 && probeHair.size() < 48; p += step) {
                const float* a = &m.world[std::size_t(p) * 6];
                const hs::V3 c{(a[0] + a[3]) * 0.5f, (a[1] + a[4]) * 0.5f, (a[2] + a[5]) * 0.5f};
                if (hs::finite(c)) probeHair.push_back(c);
            }
        }
        const std::size_t first = shapes.size();
        shapes.push_back(std::move(m));

        if (haveExtra) {
            auto* si = in.shape->GetGeometryRuntimeData().skinInstance.get();
            auto* sp = si ? si->skinPartition.get() : nullptr;
            if (sp && sp->partitions.data()) {
                const auto& ks = in.sim.keptSkin();
                std::vector<hs::V3> world(L.extra);
                for (std::uint32_t i = 0; i < L.extra; ++i) {
                    hs::M34 mt = hs::M34::zero();
                    float ws = 0;
                    if (i < ks.size()) for (int k = 0; k < 4; ++k) {
                        const auto& sk = ks[i];
                        if (sk.w[k] > 0 && sk.bone[k] < nb) {
                            mt.addScaled(mats[sk.bone[k]], sk.w[k]);
                            ws += sk.w[k];
                        }
                    }
                    const float* xyz = dyn4.data() + std::size_t(NV + i) * 4;
                    world[i] = (ws > 1e-4f ? mt : mats[headIdx]).point({xyz[0], xyz[1], xyz[2]});
                }
                hsp::report::Shape card[2];
                for (std::uint32_t p = 0; p < sp->numPartitions; ++p) {
                    const auto& part = sp->partitions[p];
                    if (!part.triList) continue;
                    for (std::uint32_t j = 0; j < part.triangles; ++j) {
                        const auto* tv = part.triList + j * 3u;
                        if (tv[0] < NV || tv[1] < NV || tv[2] < NV || tv[0] >= NV + L.extra ||
                            tv[1] >= NV + L.extra || tv[2] >= NV + L.extra ||
                            tv[0] == tv[1] || tv[0] == tv[2] || tv[1] == tv[2]) continue;
                        const std::uint32_t firstCap = NV + L.extra - L.cap;
                        auto& r = card[tv[0] >= firstCap && tv[1] >= firstCap && tv[2] >= firstCap ? 1 : 0];
                        auto& unit = r.unit.emplace_back();
                        for (int k = 0; k < 3; ++k) unit.guide[k] = tv[k];
                        for (int k : {0, 1, 2, 1}) {
                            const auto& pt = world[tv[k] - NV];
                            r.world.insert(r.world.end(), {pt.x, pt.y, pt.z});
                        }
                    }
                }
                for (std::uint32_t i = 0; i < 2; ++i) if (!card[i].unit.empty()) {
                    auto& r = card[i];
                    r.name = in.name + (i ? " scalp" : " accessories");
                    r.hair = hairIdx;
                    r.part = i;
                    r.kind = hsp::report::kCard;
                    r.units = std::uint32_t(r.unit.size());
                    r.points = 2;
                    r.visible = shapes[first].visible;
                    r.source = src;
                    shapes.push_back(std::move(r));
                }
            }
        }
        std::uint32_t extParts = 0, layerShapes = 0;
        if (in.ext) {
            if (idle) {
                const std::size_t before = shapes.size();
                hsp::ext::ReportParts(*in.ext, shapes);
                extParts = std::uint32_t(shapes.size() - before);
            } else {
                notes.push_back("hair '" + in.name + "': the solver was still busy after 300 ms: the added hair (hair length) is not in the report");
            }
        }
        if (in.layers) {
            const std::size_t before = shapes.size();
            hsp::layers::ReportShapes(*in.layers, shapes);
            layerShapes = std::uint32_t(shapes.size() - before);
        }
        for (std::size_t k = first; k < shapes.size(); ++k) shapes[k].hair = hairIdx;
        if (!hairsJson.empty()) hairsJson += ",";
        hairsJson += std::format(
            "\n    {{\"index\": {}, \"shape\": \"{}\", \"model\": \"{}\", \"layoutTag\": \"{}\", \"strands\": {}, \"points\": {}, "
            "\"cardStrands\": {}, \"keptCardVertices\": {}, \"mainSource\": {}, \"keptVsShapeMax\": {}, \"addedHairParts\": {}, "
            "\"addedHairLengthNow\": {}, \"layerShapes\": {}, \"layersFile\": \"{}\"}}",
            hairIdx, JsonEsc(in.name), JsonEsc(in.model), JsonEsc(in.layoutTag), L.strands, L.points, L.cardStrands, L.extra,
            src, JsonF(keptVsShape), extParts, JsonF(in.ext ? hsp::ext::LengthNow(*in.ext) : 0.0f), layerShapes,
            JsonEsc(in.layers ? in.layers->file : std::string()));
        ++hairIdx;
    }
    if (shapes.empty()) {
        spdlog::info("hair report ({}): the player has no strand hair attached: not saved{}", source,
                     notes.empty() ? std::string() : " (" + notes.front() + ")");
        RE::SendHUDMessage::ShowHUDMessage("Hair report: no strand hair attached");
        return;
    }

    std::vector<float> camr(44, 0.0f);
    float fovH = 0.0f, fovV = 0.0f;
    std::uint32_t screenW = 0, screenH = 0;
    {
        const auto ss = RE::BSGraphics::Renderer::GetScreenSize();
        screenW = ss.width;
        screenH = ss.height;
    }
    auto* cam = RE::Main::WorldRootCamera();
    if (cam) {
        const auto& w = cam->world;
        camr[0] = w.translate.x; camr[1] = w.translate.y; camr[2] = w.translate.z;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) camr[3 + r * 3 + c] = w.rotate.entry[r][c];
        camr[12] = w.scale;
        const auto& rd = cam->GetRuntimeData();
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) camr[13 + r * 4 + c] = rd.worldToCam[r][c];
        const auto& rd2 = cam->GetRuntimeData2();
        const auto& f = rd2.viewFrustum;
        camr[29] = f.fLeft; camr[30] = f.fRight; camr[31] = f.fTop; camr[32] = f.fBottom; camr[33] = f.fNear; camr[34] = f.fFar;
        camr[35] = f.bOrtho ? 1.0f : 0.0f;
        static_assert(sizeof(rd2.port) == 16);
        std::memcpy(&camr[36], &rd2.port, 16);
        if (!f.bOrtho) {
            fovH = (std::atan(f.fRight) - std::atan(f.fLeft)) * 57.29578f;
            fovV = (std::atan(f.fTop) - std::atan(f.fBottom)) * 57.29578f;
        }
    }
    camr[40] = float(screenW);
    camr[41] = float(screenH);
    camr[42] = fovH;
    camr[43] = fovV;

    std::vector<float> prob;
    hs::V3 headPos{};
    bool haveHead = false;
    if (auto* root = player->Get3D(false))
        if (auto* hn = root->GetObjectByName(RE::BSFixedString("NPC Head [Head]"))) {
            headPos = {hn->world.translate.x, hn->world.translate.y, hn->world.translate.z};
            haveHead = true;
        }
    if (cam) {
        std::vector<hs::V3> pts;
        if (haveHead) {
            pts.push_back(headPos);
            pts.push_back(headPos + hs::V3{0, 0, 10});
            pts.push_back(headPos + hs::V3{10, 0, 0});
            pts.push_back(headPos + hs::V3{0, 10, 0});
        }
        pts.insert(pts.end(), probeHair.begin(), probeHair.end());
        for (const hs::V3& p : pts) {
            float sx = 0, sy = 0, sz = 0;
            const bool ok = cam->WorldPtToScreenPt3(RE::NiPoint3{p.x, p.y, p.z}, sx, sy, sz, 1e-5f);
            for (float v : {p.x, p.y, p.z, sx, sy, sz, ok ? 1.0f : 0.0f, 0.0f}) prob.push_back(v);
        }
    }
    std::vector<float> head;
    std::string headWhat;
    const bool headOk = hsp::helmet::ReportHeadTris(player, head, headWhat);

    std::string partsJson;
    if (auto* npc = player->GetActorBase())
        if (auto* hp = npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair)) {
            std::vector<RE::BGSHeadPart*> parts{hp};
            for (auto* x : hp->extraParts) if (x) parts.push_back(x);
            for (auto* p : parts) {
                if (!partsJson.empty()) partsJson += ", ";
                partsJson += std::format("{{\"editorId\": \"{}\", \"model\": \"{}\"}}", JsonEsc(p->formEditorID.c_str() ? p->formEditorID.c_str() : ""),
                                         JsonEsc(p->GetModel() ? p->GetModel() : ""));
            }
        }
    auto* ui = RE::UI::GetSingleton();
    const bool raceMenu = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    auto* pcam = RE::PlayerCamera::GetSingleton();
    const bool firstPerson = pcam && pcam->IsInFirstPerson();
    const std::time_t tt = std::time(nullptr);
    std::tm lt{};
    localtime_s(&lt, &tt);
    const std::string stamp = std::format("{:04}{:02}{:02}_{:02}{:02}{:02}", lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min, lt.tm_sec);
    std::string notesJson;
    for (const auto& n : notes) notesJson += (notesJson.empty() ? "\"" : ", \"") + JsonEsc(n) + "\"";
    const std::string info = std::format(
        "{{\n  \"format\": {}, \"plugin\": \"HairStrands {}\", \"time\": \"{:04}-{:02}-{:02} {:02}:{:02}:{:02}\", \"source\": \"{}\",\n"
        "  \"keys\": \"{}\",\n"
        "  \"raceMenu\": {}, \"firstPerson\": {}, \"workerIdle\": {}, \"frame\": {},\n"
        "  \"screen\": [{}, {}], \"fovHorizontalDeg\": {}, \"fovVerticalDeg\": {}, \"camera\": {},\n"
        "  \"length\": {}, \"variation\": {}, \"taper\": {}, \"wetness\": {},\n"
        "  \"headParts\": [{}],\n  \"head\": {{\"ok\": {}, \"shape\": \"{}\", \"triangles\": {}}},\n"
        "  \"hairs\": [{}\n  ],\n  \"notes\": [{}]\n}}\n",
        hsp::report::kFormatVersion, kVersion, lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min, lt.tm_sec, source,
        JsonEsc(hsp::report::KeyStats()), raceMenu, firstPerson, idle, g_frame, screenW, screenH, JsonF(fovH), JsonF(fovV),
        cam != nullptr, JsonF(hsp::length::For(0x14, hsp::length::Kind::kLength)),
        JsonF(hsp::length::For(0x14, hsp::length::Kind::kVariation)), JsonF(hsp::length::For(0x14, hsp::length::Kind::kTaper)),
        JsonF(g_world.wetness), partsJson, headOk, JsonEsc(headWhat), head.size() / 9, hairsJson, notesJson);

    std::vector<std::uint8_t> bin;
    bin.insert(bin.end(), {'H', 'S', 'R', 'P'});
    const std::uint32_t ver = hsp::report::kFormatVersion;
    bin.insert(bin.end(), reinterpret_cast<const std::uint8_t*>(&ver), reinterpret_cast<const std::uint8_t*>(&ver) + 4);
    hsp::report::Chunk(bin, "INFO", info.data(), info.size());
    hsp::report::Chunk(bin, "CAMR", camr.data(), camr.size() * 4);
    hsp::report::Chunk(bin, "PROB", prob.data(), prob.size() * 4);
    if (headOk) hsp::report::Chunk(bin, "HEAD", head.data(), head.size() * 4);
    std::size_t verts = 0;
    for (const auto& s : shapes) verts += hsp::report::PutShape(bin, s);
    hsp::report::Chunk(bin, "END ", nullptr, 0);

    const auto dir = hsp::report::Dir();
    if (dir.empty()) { spdlog::warn("hair report ({}): no Documents folder: not saved", source); return; }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto file = dir / ("report_" + stamp + ".bin");
    bool ok = false;
    {
        std::ofstream f(file, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
        ok = bool(f);
    }
    const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        spdlog::warn("hair report ({}): could not write {}", source, file.filename().string());
        RE::SendHUDMessage::ShowHUDMessage("Hair report: could not write the file");
        return;
    }
    spdlog::info("hair report: saved {} ({} shapes, {} vertices; {} KB, {:.1f} ms; {}; RaceMenu {}; head {}; camera {}; {}){}",
                 file.filename().string(), shapes.size(), verts, bin.size() / 1024, ms, source, raceMenu ? "open" : "closed",
                 headOk ? std::to_string(head.size() / 9) + " triangles" : "not read (" + headWhat + ")", cam ? "yes" : "NOT FOUND",
                 hsp::report::KeyStats(), notes.empty() ? std::string() : "; " + notes.front());
    const std::string msg = "Hair report saved: " + file.filename().string();
    RE::SendHUDMessage::ShowHUDMessage(msg.c_str());
}

SKSEPluginInfo(
    .Version = { 0, 14, 11, 8 },
    .Name = "HairStrands",
    .Author = "Saruzoru",
    .StructCompatibility = SKSE::StructCompatibility::Independent,
    .RuntimeCompatibility = SKSE::VersionIndependence::AddressLibrary
)

extern "C" __declspec(dllexport) bool SKSEPlugin_Load(const SKSE::LoadInterface* a_skse) {
    if (!a_skse) return false;
    SKSE::Init(a_skse);
    InitLog();

    spdlog::info("HairStrands {} loading (Skyrim {} [{}])", kVersion, a_skse->RuntimeVersion().string(), REL::Module::IsVR() ? "VR" : REL::Module::IsAE() ? "AE" : "SE");
    hsp::LoadConfig(Cfg());
    if (Cfg().debugLog) { spdlog::set_level(spdlog::level::debug); spdlog::flush_on(spdlog::level::debug); }
    else { spdlog::flush_on(spdlog::level::warn); spdlog::flush_every(std::chrono::seconds(1)); }
    spdlog::info("motion: freedom tip {:.2f} gamma {:.2f} fill x{:.2f}, stiffness {:.1f}, damping {:.1f}, inertia {:.2f}, bend {:.2f}, variation {:.2f}{}",
                 Cfg().p.freedomTip, Cfg().p.freedomGamma, Cfg().p.fillFreedomScale, Cfg().p.stiffness, Cfg().p.damping,
                 Cfg().p.inertia, Cfg().p.bend, Cfg().p.variation, Cfg().enabled ? "" : " (DISABLED in the INI)");

    hsp::length::SetDefault(Cfg().hairLengthDefault);
    hsp::length::SetDefault(hsp::length::Kind::kVariation, Cfg().hairLengthVariationDefault);
    hsp::length::SetDefault(hsp::length::Kind::kTaper, Cfg().hairLengthTaperDefault);
    hsp::length::SetDefault(hsp::length::Kind::kCurl, Cfg().hairCurlDefault);
    hsp::length::SetDefault(hsp::length::Kind::kGrease, Cfg().hairGreaseDefault);
    hsp::length::InstallSerialization();
    SKSE::AllocTrampoline(64);
    hsp::render::SetTestLines(Cfg().testLines);
    hsp::render::SetMotionVectors({Cfg().hairMotionVectors, Cfg().hairMVDebug});
    PushCoatSettings();
    hsp::render::SetFrameCallback(FrameTick);
    hsp::render::SetHookGate(RenderHookHere);
    REL::Relocation<std::uintptr_t> vtbl{ RE::VTABLE_PlayerCharacter[0] };
    g_origUpdate = reinterpret_cast<UpdateFn>(vtbl.write_vfunc(REL::Relocate(0xAD, 0xAD, 0xAF), HookedUpdate));
    spdlog::info("installed: PlayerCharacter::Update (vtable slot {:#x})", REL::Relocate(0xAD, 0xAD, 0xAF));
    if (auto* msg = SKSE::GetMessagingInterface()) msg->RegisterListener(OnMessage);
    return true;
}
