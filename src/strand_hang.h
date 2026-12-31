// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "layers.h"
#include "strand_sim.h"
#include "shoulder_pose.h"
#include "torso_shell.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hs {
std::shared_ptr<const PartnerHair> CapturePartnerHair(const StrandSim& sim, const M34& solvedHead,
    const M34& head, std::shared_ptr<const PartnerHair> next = {});

struct HangParams {
    float length = 0.0f;
    float lengthEase = 1.5f;
    float endZ = -43.0f;
    float ragged = 1.5f;

    float variation = 0.0f;

    float taper = 0.0f;

    float joinStart = 0.18f;
    float joinEnd = 0.36f;
    float width = 0.25f;
    int guides = 96;
    int points = 8;
    int iterations = 2;
    float weight = 1.0f;
    float inertia = 0.6f;
    float turnInertia = 0.85f;

    float damping = 3.0f;
    float wind = 1.0f;
    float stiffness = 0.10f;
    float maxBend = 60.0f;
    float friction = 0.35f;
    float cohesion = 0.30f;
    float layerGap = 0.45f;
    float spread = 0.15f;
    float strandWave = 0.25f;
    float stretch = 0.03f;
    float maxSpeed = 900.0f;
    float wick = 6.0f, wickTime = 8.0f;
    bool sleep = true;
    float lodNear = 400.0f, lodFar = 900.0f;
    float colliderMargin = 0.3f;
    bool parallel = true;

    bool shell = true;
    float shellMargin = 0.2f;
    float shellRibbon = 0.1f;
    float shellEase = 0.5f;

    bool helmet = true;

    bool faceGuard = true;

    bool lively = false;
    float fastDrag = 0.025f;
    float whip = 15.0f;
    float topSpeed = 350.0f;
    float steady = 0.5f;
    float calm = 1.9f;
    float calmSpeed = 15.0f;
    float restFriction = 0.35f;
    float slideSpeed = 40.0f;
    float toFro = 60.0f;

    float waves = 1.0f;
    float lockSeparation = 1.0f;
    float layeredEnds = 1.0f;
    float flyaways = 1.0f;
};

inline void makeLively(HangParams& p) {
    p.lively = true;
    p.damping *= 1.1f / 3.0f;
    p.restFriction = p.friction;
    p.friction *= 0.15f / 0.35f;
    p.cohesion *= 0.5f;
    p.turnInertia = p.turnInertia < 0.85f ? p.turnInertia / 0.85f : 1.0f;
}

struct HangPose {
    M34 head{};
    M34 torso{};
    bool hasTorso = false;
    M34 shapeBone{};

    bool view = false;
    V3 cam{};
    float focalPx = 0.0f, faceCamera = 0.0f, minPixelWidth = 0.0f;
    float cameraDist = 0.0f;
    float widthScale = 1.0f;

    const TorsoShell* shell = nullptr;

    const TorsoShell::Overlay* cape = nullptr;

    const GearBox* gear = nullptr;
    uint32_t gearCount = 0;
    M34 shellBones[TorsoShell::kBones];
    shoulder::Follow shoulders{};
    Capsule sleeves[4]{};
};

struct HangMarks {
    uint8_t mode = 0;
    uint32_t strands = 0;
    const uint8_t* bits = nullptr;
};

struct HangEval {
    bool supported = false;
    bool tied = false;
    bool tailBundle = false;
    uint32_t hanging = 0, kept = 0, stubs = 0, nothing = 0, candidates = 0, partsNeeded = 0;
    std::vector<uint8_t> growState;
    std::vector<uint8_t> hangs;
    std::vector<int8_t> exitAt;
    std::vector<int8_t> joinAt;
};

struct HangInit {
    const StrandSim* sim = nullptr;
    M34 skinToHead{};
    const float* uv = nullptr;
    const uint16_t* strandCard = nullptr;
    uint32_t strands = 640, points = 16;
    uint32_t seed = 0;
    const HangMarks* marks = nullptr;

    uint32_t part = 0, parts = 1;
    static constexpr const char* kPartNotNeeded = "this part is not needed";
};

struct HangStats {
    float partnerPush = 0.0f;
    bool highTie = false;
    bool rigidTie = false;
    bool tailBundle = false;
    uint32_t chains = 0, ribbons = 0;
    uint32_t shown = 0;
    uint32_t asleep = 0;
    uint32_t nonFinite = 0;
    float fallShare = 0.0f;
    float maxLength = 0.0f;
    float maxPush = 0.0f;
    float msStep = 0.0f, msWrite = 0.0f;

    uint32_t shellId = 0, shellLookups = 0;
    float shellEase = 0.0f, shellNs = 0.0f, shellDeep = 0.0f;

    uint32_t capeTris = 0, capeHeld = 0, capeBehind = 0;
    float capeDeep = 0.0f;
    uint32_t gearBoxes = 0;

    uint32_t parts = 1, candidates = 0;

    uint32_t helmUnder = 0, helmHeld = 0, helmThrough = 0;

    float segMax = 0.0f, segLong = 0.0f, chainSegMax = 0.0f;
    uint32_t segCut = 0, chainCut = 0, easeStarts = 0;

    uint32_t marked = 0, markedCarry = 0, markedCovered = 0, markedOut = 0;

    uint32_t stoodIn = 0;

    uint32_t faceKept = 0, markedFace = 0;

    uint32_t stubs = 0, faceLed = 0, joinOut = 0, faceMoved = 0, faceCovered = 0, hiddenCovered = 0;
    uint32_t nothing = 0;

    uint32_t hanging = 0, kept = 0, joinMoved = 0;
    bool tied = false;
};

class Hang {
public:
    Hang();
    ~Hang();
    Hang(const Hang&) = delete;
    Hang& operator=(const Hang&) = delete;

    static bool hairSupported(const StrandSim& sim, const M34& skinToHead, float* share = nullptr, const HangMarks* marks = nullptr);

    static bool evaluate(const HangInit& in, const HangParams& p, HangEval& out);

    bool init(const HangInit& in, const HangParams& p, std::string& why);

    uint32_t strands() const;
    uint32_t points() const;
    uint32_t vertexCount() const { return strands() * points() * 2; }

    void buildUV(std::vector<float>& uvOut) const;
    uint32_t uvVersion() const;

    void step(const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp, const HangParams& p,
              const FrameInput& in, const HangPose& pose);

    void write(const HangPose& pose, const layers::ShapeOut& out, const RibbonHand* hand = nullptr);

    void setFork(std::shared_ptr<const ForkTable> fork);

    void follow(const Hang& main, const SplitPart& part);

    void drawnLines(const HangPose& pose, const uint8_t* fork, V3* centre, uint8_t* drawn) const;

    uint32_t chainsOf(uint32_t k, uint32_t* four) const;
    V3 chainEnd(uint32_t c) const;
    bool chainAsleep(uint32_t c) const;
    float partFree(uint32_t c) const;

    void followTorso(const HangPose& solved, const M34& shapeNow, const M34& torsoNow, float* dyn4, const V3* centre = nullptr,
                     V3* move = nullptr) const;

    HangPose drawnPose(const HangPose& now) const;
    const TorsoShell* shellInUse() const noexcept;

    float lengthNow() const;
    float flyawayScale() const;
    float waveScale() const;
    bool anythingShown() const;
    bool bounds(V3& lo, V3& hi) const;
    void reset();
    struct WarmState {
        uint32_t G = 0, N = 0;
        float lengthNow = 0.0f, variationNow = 0.0f;
        M34 headPrev{}, torsoPrev{};
        std::vector<V3> x, xp, drawnNodes;
        std::vector<float> wet;
        bool drawHistory = false;
    };
    bool saveWarmState(WarmState& out) const;
    bool restoreWarmState(const WarmState& in);
    const HangStats& stats() const;

    V3 ribbonPoint(uint32_t k, uint32_t j) const;
    const uint8_t* ribbonContact(uint32_t k) const;
    V3 chainNode(uint32_t c, uint32_t j) const;
    float fallWeight(uint32_t mainStrand) const;

    enum GrowState : uint8_t { kGrows = 0, kGrowNotDrawn = 1, kGrowStub = 2, kGrowNothing = 3, kGrowNoJoin = 4, kGrowKept = 5 };
    uint8_t growState(uint32_t mainStrand) const;

    int32_t cutOf(uint32_t k) const;

    int32_t startOf(uint32_t k) const;
    bool ribbonDrawn(uint32_t k) const;
    int32_t parentOf(uint32_t k) const;

    int32_t coverCutOf(uint32_t mainStrand) const;

    struct RibbonRest {
        const float* arc = nullptr;
        const float* half = nullptr;
        uint32_t own = 0;
        float joinArc = 0.0f, joinU = 1.0f, free = 0.0f;
    };
    bool ribbonRest(uint32_t k, RibbonRest& out) const;

    float ribbonShare(uint32_t k) const;

private:

    void stepAt(const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp, const HangParams& p,
                const FrameInput& in, const HangPose& pose);
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}
