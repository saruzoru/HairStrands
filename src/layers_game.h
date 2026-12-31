// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "layers.h"
#include "tan_cadence.h"
#include "draw_ahead.h"
#include "tan_handoff.h"

#include <d3d11.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace hsp::report { struct Shape; }

namespace hsp::layers {
struct ShapeSlot;

struct LayerBuf {
    std::vector<ShapeSlot*> users;
    ID3D11Buffer* game = nullptr;
    ID3D11Buffer* target = nullptr;
    ID3D11Buffer* orig = nullptr;
    bool swapped = false;
    std::vector<RE::BSGraphics::TriShape*> owners;
    std::vector<std::uint8_t> data;
    std::uint32_t stride = 0, count = 0, uvOff = 0, nbtOff = 0;
    bool nbtOk = false;
    std::vector<std::uint8_t> rest8;

    std::shared_ptr<hs::tanq::Queue> q;
    std::atomic<hs::tanq::Queue*> qp{nullptr};
    LayerBuf() = default;
    LayerBuf(const LayerBuf&) = delete;
    LayerBuf& operator=(const LayerBuf&) = delete;
    ~LayerBuf() { if (q) hs::tanq::Close(*q); }
};

enum class D3D { kNone, kNow, kQueue };
D3D CurrentD3D();

struct ShapeSlot {
    ShapeSlot() = default;
    ShapeSlot(const ShapeSlot&) = delete;
    ShapeSlot& operator=(const ShapeSlot&) = delete;
    ~ShapeSlot();
    RE::NiPointer<RE::BSDynamicTriShape> shape;
    std::uint32_t index = 0, verts = 0, children = 0;
    std::vector<float> restDyn;
    std::vector<float> out;
    hs::PoseTrack track;
    bool evaluated = false;
    bool culled = true;

    bool bufTried = false;
    std::uint32_t bufTries = 0, bufNext = 0;
    std::shared_ptr<LayerBuf> buf;

    std::atomic<bool> bufReady{false};
    std::shared_ptr<hs::tanq::Readback> rbReq;
    hs::TangentRest tanRest;
    hs::TangentCadence tanCadence;
    std::vector<std::uint8_t> dirty;
    std::uint32_t turn = 0;
    bool tanReady = false;
    bool tanOn = false;
    bool tanWriting = false;
    bool tanSharedLogged = false;
    double tanKB = 0;

    std::uintptr_t mvKey = 0;
    std::uint32_t mvRetry = 0;
};

struct Set {
    std::string name, model, file;
    RE::FormID actorID = 0;
    bool player = false;
    bool paced = false, cut = false, paceParallel = false;
    double poseTime = 0.0, poseWant = 0.0;
    RE::NiPointer<RE::NiNode> cloneRoot;
    RE::NiPointer<RE::NiAVObject> headBone;
    RE::NiPointer<RE::NiNode> parent;
    RE::NiPointer<RE::BSDynamicTriShape> layer0;
    RE::NiTransform skinToBone{};
    std::uint32_t headIdx = 0;

    std::vector<RE::NiPointer<RE::NiAVObject>> bones;
    std::vector<RE::NiTransform> s2b;
    std::vector<hs::PointSkin> skin;
    bool synced = false;
    std::vector<hs::layers::Tail> tails;
    const void* matSeen = nullptr;
    std::shared_ptr<const hs::layers::Binding> binding;
    hs::layers::Evaluator ev;
    std::vector<std::unique_ptr<ShapeSlot>> shapes;

    bool wantNow = false;
    bool lengthOn = false;
    float wetSeen = 0.0f;
    float fadeNow = 0.0f;
    float widen = 1.0f, jobWiden = 1.0f;
    float showRamp = 0.0f;
    std::uint8_t hideFrames = 0;
    std::chrono::steady_clock::time_point showLast{};
    float distNow = 0.0f;
    float peakWidth = 0.0f;
    float distLimit = 0.0f, distLimitMin = 1e9f;
    std::uint32_t headgearFrame = 0;
    bool headgear = false;

    bool preview = false;
    bool jobWant = false;
    hs::layers::EvalParams jobP;
    bool resultReady = false;
    std::vector<hs::V3> centres, guides;

    std::vector<hs::M34> runMats;
    hs::M34 runBone{};
    hs::layers::EvalParams runP;
    std::shared_ptr<const hs::HeadSDF> runSdf;
    std::vector<hs::V3> drawn;
    bool drawnFresh = false;
    bool resultExact = false;
    hs::layers::FollowScratch follow;
    std::uint64_t densityEval = 0, densityVisible = 0, densityShapes = 0, densityVerts = 0;

    double msCentres = 0, msGuides = 0, msEval = 0, msMain = 0;
    double msFollow = 0;
    std::uint32_t followRuns = 0, guardStrands = 0, guardChildren = 0;
    float followMax = 0.0f;
    std::uint32_t runs = 0, presents = 0, frames = 0, shownFrames = 0, clamped = 0, nonFinite = 0;
    std::uint32_t serial = 0;
    float fadeMin = 1.0f, distMin = 1e9f;
    std::chrono::steady_clock::time_point logAt{};

    std::uint32_t earVersion = ~0u;
    hs::StrandSim::EarStats earStats{};
};

struct AttachIn {
    RE::Actor* actor = nullptr;
    RE::BSDynamicTriShape* layer0 = nullptr;
    std::string model, tag, name;
    hs::Layout layout;
    RE::NiAVObject* headNode = nullptr;
    std::uint32_t headIdx = 0;
    const std::vector<hs::PointSkin>* pointSkin = nullptr;
    bool player = false;
};
enum class AttachResult { kAttached, kNoFiles, kRefused, kFailed };

std::unique_ptr<Set> TryAttach(const AttachIn& in, AttachResult& res, std::string& why);

void Detach(std::unique_ptr<Set> s, const std::string& why, bool safePoint);

bool Alive(const Set& s);

bool Maintain(Set& s, RE::Actor* actor, const hs::StrandSim& sim);

void Prepare(Set& s, D3D d3d);

void Run(Set& s, const hs::StrandSim& sim, const std::vector<hs::M34>& mats, const hs::Params& p, bool fromDrawn = false);

hs::V3* DrawnCentres(Set& s, const hs::Layout& L);

void Present(Set& s, D3D d3d, const std::vector<hs::M34>* mats = nullptr, const hs::StrandSim* sim = nullptr);
void Pace(Set& s, bool paced, double time, double want, bool cut, bool parallel);
void Place(Set& s, double want);

void SubmitMotion(Set& s, bool workerBusy);

void ReportShapes(const Set& s, std::vector<hsp::report::Shape>& out);

void FlushDeferred();

bool EarSync(Set& s, const hs::StrandSim& sim);

void SetSafePoint(bool safe);

}
