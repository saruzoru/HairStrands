// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <memory>
#include <utility>
#include <vector>
#include "wet_rules.h"

namespace hs {
class HeadSDF;
class HelmetShell;

struct V3 {
    float x = 0, y = 0, z = 0;
    V3() = default;
    constexpr V3(float a, float b, float c) : x(a), y(b), z(c) {}
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(float s) const { return {x * s, y * s, z * s}; }
    V3& operator+=(const V3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    V3& operator-=(const V3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    V3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};
inline float dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len(const V3& a) { return std::sqrt(dot(a, a)); }
inline bool finite(const V3& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

struct M34 {
    float m[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    static M34 zero() { M34 r; for (auto& row : r.m) for (float& v : row) v = 0; return r; }
    V3 point(const V3& p) const {
        return {m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
                m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
    }
    void addScaled(const M34& o, float w) {
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) m[r][c] += o.m[r][c] * w;
    }
    M34 operator*(const M34& b) const {
        M34 r = zero();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                float s = (j == 3) ? m[i][3] : 0.0f;
                for (int k = 0; k < 3; ++k) s += m[i][k] * b.m[k][j];
                r.m[i][j] = s;
            }
        }
        return r;
    }
};

struct M3 {
    float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    V3 mul(const V3& v) const {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }
};
bool invertLinear(const M34& a, M3& out);

constexpr float kBodyFeelAcc = 2500.0f;

constexpr float kBodyFeelStep = 1.0f / 30.0f;

constexpr float kBodyFeelHold = 0.12f;
constexpr float kBodyFeelCatch = 0.04f;

constexpr float kBodyFeelLong = 0.075f;

constexpr float kBodyFeelTime = 0.05f;

constexpr float kTravelSmooth = 0.025f;
struct TravelSmooth {
    V3 take(const V3& travel, float dt, float tau = kTravelSmooth);
    void reset() { *this = TravelSmooth{}; }
    V3 v1{}, v2{};
    bool primed = false;
};
struct BodyFeel {
    V3 take(const V3& travel, float dt, const V3* ahead = nullptr);
    void reset() { *this = BodyFeel{}; }
    V3 vel{};
    V3 pend{};
    float held = 0.0f;
    V3 velStart{};
    float limStart = 0;
    V3 vpPrev{};
    V3 left{}, rel{};
    bool primed = false;
};

struct Params {
    static constexpr float kMenuWind = 4.05f;
    static constexpr float kMenuMoveWind = 0.7f;
    float freedomTip = 1.2f;
    float freedomGamma = 1.5f;
    float fillFreedomScale = 0.5f;
    float stiffness = 180.0f;
    float damping = 9.0f;
    bool motionPreview = true;
    float inertia = 0.06f;

    float limitSoftness = 4.0f;
    float bend = 0.35f;
    float variation = 0.35f;
    float headMargin = 0.15f;

    float cardFollow = 1.0f;
    float keepWaves = 0.0f;
    float weight = 0.0f;

    float windResponse = 1.2f;

    float windTravel = 0.6f;
    float windDrag = 0.75f;
    float windCurl = 1.0f;
    float windOwn = 0.2f;

    [[nodiscard]] float windShake() const { return std::clamp((windOwn - 0.2f) / 0.8f, 0.0f, 1.0f); }
    float windTurbulence = 0.5f;
    float gustSpeed = 0.8f;
    float messiness = 0.25f;
    float messSpeed = 0.12f;
    float messStillAir = 0.0f;

    float moveWind = 0.3f;
    float maxAirSpeed = 400.0f;

    float colliderMargin = 0.3f;

    float buoyancy = 1.0f;
    float waterFreedom = 4.0f;
    float waterDrag = 4.0f;

    float wetHeavier = 1.0f;
    float wetCalmer = 0.7f;
    float wetClump = 0.8f;
    float wetTighten = 0.5f;
    float wetThin = 0.4f;
    float wetSag = 1.0f;

    float wetStick = 0.9f;
    float wetStickRange = 4.0f;
    float wetCurl = 0.8f;
    float wetMess = 0.8f;
    float wetCollapse = 1.0f;

    float wetHang = 0.7f;
    float wetFlatten = 0.75f;
    float wetScalpGap = 0.6f;
    float wetTwist = 0.6f;
    float wetLockClump = 0.25f;

    float flyaway = 0.1f;
    float flyawayFreedom = 1.5f;

    float impulseScale = 1.0f;

    float clumping = 0.5f;

    float lockClumping = 0.4f;
    float lockVariation = 0.6f;
    float lockSpeed = 0.12f;

    bool guides = true;
    float guideBend = 30.0f;
    float guideStiffness = 40.0f;
    float guideDamping = 8.0f;
    float guideInertia = 0.5f;
    float guideShape = 0.0f;
    float guideWeight = 1.0f;
    float guideWind = 1.0f;

    float fadeStart = 250.0f;
    float fadeEnd = 900.0f;
    float fadeAmount = 0.8f;

    bool holdRepeatedPoses = true;
    float accSmoothing = 0.03f;
    float teleportDistance = 60.0f;
    float maxDt = 1.0f / 30.0f;
    float minDt = 1.0f / 240.0f;

    float fixedStep = 1.0f / 60.0f;
    int helmetSmooth = 2;
    bool parallel = true;

    uint32_t strandStride = 1;
    uint32_t guideBudget = 0;
    uint32_t maxPhysicsHz = 0;

    bool headSDF = true;

    bool earRule = true;

    float earOverHide = 1.5f;
    float turnSwing = 1.f;
};

struct Layout {
    uint32_t strands = 0;
    uint32_t points = 0;
    uint32_t cardStrands = 0;
    uint32_t extra = 0;

    int32_t headMob = -1;

    uint32_t cap = 0;
    uint32_t tie = 0;
    uint32_t tip = 0;
    uint32_t fringe = 0;
};
bool parseLayout(const std::string& s, Layout& out, std::string& err);

struct PointSkin {
    uint16_t bone[4] = {0, 0, 0, 0};
    float w[4] = {0, 0, 0, 0};
};

enum ColFlag : uint8_t {
    kColOwnHead  = 1 << 0,
    kColHand     = 1 << 1,
    kColExternal = 1 << 2,
};

struct Capsule {
    V3 a, b;
    float r = 0;
    uint8_t flags = 0;
    uint8_t part = 0;
    uint32_t owner = 0;
};

struct BedSurface {
    static constexpr int half = 56, side = 2 * half + 1;
    static constexpr float missing = -1e30f;
    V3 centre{};
    float z[side * side];
    BedSurface() { fill(missing); }
    void fill(float height) { std::fill_n(z, side * side, height); }
    void triangle(V3 a, V3 b, V3 c);
    float height(V3 x) const;
    bool drape(V3* points, size_t count, float clearance) const;
};

struct Plane {
    V3 p;
    V3 n;
    float radius = 35.0f;
    std::shared_ptr<const BedSurface> bed;
};

inline std::shared_ptr<const BedSurface> bedOf(const std::vector<Plane>* planes) {
    if (planes) for (const auto& pl : *planes) if (pl.bed) return pl.bed;
    return {};
}

struct WriteGuard {
    const std::vector<M34>* mats = nullptr;
    const std::vector<Capsule>* cols = nullptr;
    const std::vector<Plane>* planes = nullptr;
    float colliderMargin = 0.3f;
    float headMargin = 0.15f;
};

struct HangPose;
struct PartnerHair;

inline float weatherShare(float windSpeed) {
    const float w = std::isfinite(windSpeed) ? std::clamp(windSpeed, 0.0f, 2.0f) : 0.0f;
    return w < 1.0f ? std::pow(w, 0.4f) : w;
}

struct FrameInput {
    V3 wind{};
    const std::vector<Capsule>* colliders = nullptr;
    const std::vector<Plane>* planes = nullptr;
    float waterZ = -1e30f;
    float wetness = 0.0f;

    float curl = 0.0f;
    float grease = 0.0f;
    float cameraDist = 0.0f;
    bool tailBundle = false;
    const HangPose* tiePose = nullptr;
    std::shared_ptr<const PartnerHair> partnerHair;
    bool inScene = false;
    bool lateBones = false;
};

struct TangentCadence;
struct TangentOut {
    uint8_t* bytes = nullptr;
    size_t stride = 8;
    uint8_t* dirty = nullptr;

    bool ownSide = false;
    TangentCadence* cadence = nullptr;
};

struct ViewInput {
    const std::vector<M34>* mats = nullptr;
    V3 cam{};
    float focalPx = 0.0f;
    float faceCamera = 0.0f;
    float minPixelWidth = 0.0f;
};

struct TableNumber {
    TableNumber() : number(++made()) {}
    TableNumber(const TableNumber&) = delete;
    TableNumber& operator=(const TableNumber&) = delete;
    const uint32_t number;
private:
    static std::atomic<uint32_t>& made() { static std::atomic<uint32_t> n{0}; return n; }
};
struct ForkWidths : TableNumber {
    std::vector<float> of;
};
struct ForkTable : TableNumber {
    std::vector<uint8_t> row;
    std::shared_ptr<const ForkWidths> widths;

    const float* factors(size_t n, size_t p) const { return widths && widths->of.size() == n * p ? widths->of.data() : nullptr; }
};

struct RibbonTurn {
    V3 side{};
    float sure = 1.0f;
    float widen = 1.0f;
    float share = 0.0f;
    uint32_t row = 255;
    float close = 0.0f;
};
static_assert(sizeof(RibbonTurn) == 32);

struct RibbonHand {
    V3* own = nullptr;
    V3* side = nullptr;
    V3* centre = nullptr;
    V3* line = nullptr;
    V3* curl = nullptr;
    RibbonTurn* turn = nullptr;
};

void viewRibbon(size_t P, const V3* cen, V3* half, const M34* M, const M3* inv, const bool* okM, size_t mStride,
                const V3& cam, float faceK, float minHalfK, V3* eyeOut = nullptr, RibbonTurn* to = nullptr,
                const RibbonTurn* from = nullptr);

struct TangentRest {
    std::vector<uint8_t> orig;
    std::vector<float> origW;
    std::vector<uint8_t> pack;
    std::vector<float> packW;
    std::vector<uint8_t> sign;
    std::vector<V3> restT, restB;
    uint32_t degen = 0, posHand = 0;
    uint32_t strands = 0, points = 0;
};

bool buildTangentRest(const std::vector<V3>& restVerts, uint32_t strands, uint32_t points, const uint8_t* rest8,
                      const float* restW, size_t verts, TangentRest& out, std::string& err);

void packStrandTangents(const TangentRest& tr, size_t s, const V3* cen, const V3* half, bool snap, const TangentOut& tan,
                        float* dyn4, const V3* sideHalf = nullptr, const V3* eyeDir = nullptr);

void takeDirty(std::vector<uint8_t>& dirty, uint32_t phase, uint32_t of, std::vector<uint8_t>& now);

void dirtyRuns(const uint8_t* dirty, uint32_t n, uint32_t maxRuns, std::vector<std::pair<uint32_t, uint32_t>>& out);

struct Stats {
    float resting = 0.0f;
    float keepSolvedPose = 0.0f;
    float maxTipOffset = 0;
    float airSpeed = 0;
    float underwater = 0;
    float drawScale = 1;
    uint32_t wisps = 0;
    uint32_t locks = 0;
    uint32_t guides = 0;
    uint32_t motionPairs = 0;
    uint32_t pinned = 0;
    float guidePeak = 0;
    uint32_t repeatedPoses = 0;
    float atBound = 0;
    uint32_t resets = 0;
    uint32_t targetClamped = 0;
    uint32_t nonFinite = 0;

    float msSetup = 0, msBones = 0, msGuides = 0, msStrands = 0, msStep = 0;

    float maxPush[4] = {0, 0, 0, 0};
    float maxPushHeadSdf = 0;
    float maxPushShell = 0;
    uint32_t shellMoved = 0;
    float msShell = 0;
    uint32_t followers = 0;
};

enum PushClass : uint8_t { kPushBody = 0, kPushHand = 1, kPushPartner = 2, kPushPlane = 3 };
const char* pushClassName(int c);

struct StretchStats {
    float maxRatio = 0;
    uint32_t over15 = 0;
    uint32_t segments = 0;

    float maxAbs = 0;
    uint32_t overAbs = 0;
};

struct SdfFrame {
    M34 toSdf;
    M3 nrm;
    float scale = 1.0f;
    V3 lo{}, hi{};
};

struct ShellFrame {
    M34 toHead, fromHead;
};

struct SdfProbePoint {
    uint32_t s = 0, j = 0;
    V3 x0, x1;
    V3 t, tb;
    float dx0 = 1e30f, dx1 = 1e30f, dt = 1e30f, dtb = 1e30f;
    float need = 0;
    float push = 0;
    float pushSdf = 0;
    uint32_t flags = 0;
};

struct StepPlan {
    enum Mode : uint8_t { kNone = 0, kFrame = 1, kFixed = 2 };
    Mode mode = kNone;

    int k = 0;
    float h = 0.0f;
    float f = 1.0f;
    float dt = 0.0f;
    float span = 0.0f;
};

struct SplitPart {
    const uint8_t* fork = nullptr;
    uint32_t stride = 1;
    const float* kScale = nullptr;
    const float* iScale = nullptr;
    const uint32_t* freq = nullptr;
    const float* phase = nullptr;
    const V3* spread = nullptr;
};

class StrandSim {
public:
    bool needsStart() const { return needReset_; }

    bool init(const Layout& layout, const std::vector<V3>& restVerts, const std::vector<PointSkin>& skin,
              uint32_t headBone, std::string& err);

    void step(const std::vector<M34>& boneMats, float dt, const Params& p, const FrameInput& in = {});

    const StepPlan& stepPlan() const { return plan_; }
    const std::vector<Capsule>* stepColliders() const { return stepCols_; }
    void reset() { needReset_ = true; rateValid_ = false; }
    bool rateBlend() const { return rateValid_; }

    void addImpulse(const V3& velocity) { pendingKick_ += velocity; }

    void write(float* dyn4, const WriteGuard* guard = nullptr, const TangentOut* tan = nullptr,
               const ViewInput* view = nullptr, V3* centresOut = nullptr, float* copyOut = nullptr,
               const RibbonHand* hand = nullptr) const;

    bool setTangentRest(const uint8_t* rest8, const float* restW, size_t verts, std::string& err);
    void clearTangentRest();
    bool hasTangentRest() const { return !tr_.sign.empty(); }

    void writeTangentRest(float* dyn4, const TangentOut* tan) const;
    const std::vector<uint8_t>& tangentOriginal() const { return tr_.orig; }
    const std::vector<float>& tangentOriginalW() const { return tr_.origW; }
    const std::vector<uint8_t>& tangentRestPacked() const { return tr_.pack; }
    const std::vector<float>& tangentRestPackedW() const { return tr_.packW; }
    uint32_t tangentRestDegenerate() const { return tr_.degen; }
    uint32_t tangentPositiveHanded() const { return tr_.posHand; }
    void setTangentSnap(bool on) { tSnap_ = on; }

    float wispSpread() const;

    float lockSpread() const;

    bool setCards(const std::vector<uint16_t>& strandCard, uint32_t cards, std::string& err);

    void setBoneMobility(const std::vector<float>& mobility, const std::vector<float>& bend);
    static constexpr uint8_t kCoveredCrown = 1u;
    static constexpr uint8_t kHoodBrow = 2u;

    void setHelmetFit(const std::vector<V3>& deltaSkin, const std::vector<float>& tuck,
                      const std::vector<uint8_t>& hide, const V3& originSkin,
                      const std::vector<uint32_t>& braidTufts = {}, std::vector<uint8_t> coveredCrown = {});

    void setKeptHelmetFit(const std::vector<V3>& deltaSkin, const std::vector<float>& tuck,
                          const std::vector<uint8_t>& hide);
    void clearHelmetFit();
    bool helmetActive() const { return helmetActive_; }
    bool hasHelmetFit() const { return helmetWanted_; }

    uint32_t helmetRevision() const { return helmetRevision_; }
    float helmetSpread(uint32_t strand, uint32_t point) const {
        if (!helmetWanted_) return 1.0f;
        const size_t i = size_t(strand) * layout_.points + point;
        return point < layout_.points && i < helmetSpread_.size() ? float(helmetSpread_[i]) * (1.0f / 255.0f) : 0.0f;
    }

    void setHeadSDF(std::shared_ptr<const HeadSDF> sdf, const M34& sdfToHeadSkin);
    void clearHeadSDF();

    void setHelmetShell(std::shared_ptr<const HelmetShell> shell, const M34& shellToHeadSkin);
    void clearHelmetShell();
    bool hasHelmetShell() const { return shell_ != nullptr; }

    std::shared_ptr<const HelmetShell> helmetShellPtr() const { return shell_; }

    const std::vector<uint8_t>& shellSides() const { return shellSide_; }

    uint32_t openRefit() const { return openRefit_; }
    uint32_t exitRefit() const { return exitRefit_; }
    bool hasHeadSDF() const { return sdf_ != nullptr; }

    uint32_t headFixStrands() const { return headFixStrands_; }
    uint32_t headFixPoints() const { return headFixPoints_; }
    float headFixMax() const { return headFixMax_; }
    float headFixMs() const { return headFixMs_; }

    struct EarStats {
        bool on = false;
        uint32_t gated = 0;
        uint32_t held = 0;
        uint32_t strands = 0;
        uint32_t points = 0;
        uint32_t whole = 0;
        float ms = 0.0f;
        uint32_t gatedFit = 0;
        uint32_t tapered = 0;
        float coverage[2]{0.0f, 0.0f};
        uint8_t curtain = 0;
        float overAll[2]{0.0f, 0.0f};
    };
    const EarStats& earStats() const { return earStats_; }
    uint32_t headFixVersion() const { return headFixVersion_; }

    void fittedRest(std::vector<V3>& centres, std::vector<uint8_t>& drawn) const;

    EarStats earHideCurves(const std::vector<V3>& centres, size_t P, const std::vector<uint8_t>& drawn,
                           const std::vector<V3>* others, std::vector<uint8_t>& hide) const;
    const HeadSDF* headSDF() const { return sdf_.get(); }
    std::shared_ptr<const HeadSDF> headSDFPtr() const { return sdf_; }
    bool hideDeep() const { return hideDeep_; }
    uint32_t headBoneIndex() const { return headBone_; }

    void armSdfProbe(uint32_t every) { probeEvery_ = every ? every : 1; probeReady_ = false; probe_.clear(); }
    bool sdfProbeReady() const { return probeReady_; }
    const std::vector<SdfProbePoint>& sdfProbe() const { return probe_; }
    void clearSdfProbe() { probeEvery_ = 0; probeReady_ = false; probe_.clear(); }
    bool sdfLastFrame(SdfFrame& f, M34& W) const {
        if (!sdf_ || !sdfPrevOk_ || sdfLastN_ < 1) return false;
        f = sdfSub_[sdfLastN_ - 1];
        W = sdfWPrev_;
        return true;
    }
    const M34& sdfToSkin() const { return sdfToSkin_; }
    uint32_t headBone() const { return headBone_; }

    bool bounds(V3& lo, V3& hi) const;

    StretchStats drawnStretch(const float* dyn4, const std::vector<M34>& mats, uint32_t first = 0, uint32_t stride = 1) const;
    const std::vector<V3>& restCenters() const { return restC_; }
    const std::vector<M34>& solvedMatrices() const { return lastMats_; }
    const std::vector<V3>& restVerts() const { return rest_; }
    float strandMobility(uint32_t s) const { return s < mob_.size() ? mob_[s] : 1.0f; }

    float strandPatch(uint32_t s) const { return s < patch_.size() ? patch_[s] : 1.0f; }
    wet::Lock wetLock(size_t s) const {
        if (s >= curlWisp_.size() || curlWisp_[s] < 0) return {};
        const size_t w = size_t(curlWisp_[s]);
        if (w >= curlPh_.size() || w >= messW_.size()) return {};
        const float edge = s < edgeRank_.size() ? edgeRank_[s] : 0.f;
        return {curlPh_[w] * (1.f / 6.2831853f), .5f + .5f * messW_[w].z,
                wet::Lock::ease((edge - .953f) * 24.f)};
    }

    struct Ringlet {
        float phase = 0.f, spin = 1.f, turns = 0.f, radius = 0.f, pitch = 1.f;
        float angle(float u) const { return phase + spin * 6.2831853f * turns * u; }
        float envelope(float u) const {
            return wet::Lock::ease((u - .095f) / .47f) * (.72f + .28f * u);
        }
    };
    struct WetJoin {
        V3 toWisp{}, curlA{}, curlB{}, mess{};
        float rootDist = 0.0f, curlLen = 7.0f, curlPh = 0.0f, curlRMax = 1e30f;
        Ringlet ring{};
        bool ok = false;
    };
    V3 dryWispOffset(uint32_t s, uint32_t j) const {
        if (s >= layout_.strands || j >= layout_.points) return {};
        const size_t i = size_t(s) * layout_.points + j;
        return i < dWisp_.size() ? dWisp_[i] : V3{};
    }
    WetJoin wetJoin(uint32_t s, uint32_t j) const {
        WetJoin w;
        const size_t P = layout_.points, i = size_t(s) * P + j;
        if (j >= P || s >= curlWisp_.size() || curlWisp_[s] < 0 || i >= dWisp_.size() || i >= curlA_.size() || i >= curlB_.size() || i >= rootDist_.size()) return w;
        const size_t k = size_t(curlWisp_[s]);
        if (k >= curlPh_.size() || k >= curlLen_.size() || k >= messW_.size()) return w;
        if (s < wisp_.size() && wisp_[s] >= 0) w.toWisp = dWispWet_.size() == dWisp_.size() ? dWispWet_[i] : dWisp_[i];
        w.curlA = curlA_[i];
        w.curlB = curlB_[i];
        const V3 m = messW_[k];
        const float ma = m.x * w.curlA.x + m.y * w.curlA.y + m.z * w.curlA.z, mb = m.x * w.curlB.x + m.y * w.curlB.y + m.z * w.curlB.z;
        w.mess = V3{w.curlA.x * ma + w.curlB.x * mb, w.curlA.y * ma + w.curlB.y * mb, w.curlA.z * ma + w.curlB.z * mb};
        w.rootDist = rootDist_[i];
        w.curlLen = curlLen_[k];
        w.curlPh = curlPh_[k];
        if (k < ringlets_.size()) w.ring = ringlets_[k];
        if (k < curlRMax_.size()) w.curlRMax = curlRMax_[k];
        w.ok = true;
        return w;
    }

    float drawnAhead() const { return aheadK_; }
    static constexpr float drawnAheadMost() { return kAheadCap; }
    float drawnScale(uint32_t s) const { return strandScale(s); }
    const TangentRest& tangentRest() const { return tr_; }
    bool tangentSnap() const { return tSnap_; }

    bool drawsWaves() const { return (wetCurl_ > 0.001f || wetMess_ > 0.001f) && !curlA_.empty(); }
    V3 drawnWave(uint32_t s, uint32_t j) const {
        const size_t P = layout_.points, i = size_t(s) * P + j;
        const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
        if (!drawsWaves() || (s < submerged_.size() && submerged_[s]) || !(freeK > 0.01f) || s >= curlWisp_.size() || curlWisp_[s] < 0) return {};
        return curlWave(s, i, float(j) / float(P - 1), wetLock(s), freeK) * freeK;
    }
    const std::vector<PointSkin>& pointSkin() const { return skin_; }
    float wetness() const { return wet_; }
    float lookWetness() const { return look_; }
    uint32_t guideCount() const { return uint32_t(guideStart_.empty() ? 0 : guideStart_.size() - 1); }
    V3 guideDeviation(uint32_t g, uint32_t j) const { const size_t i = size_t(g) * layout_.points + j; return i < gD_.size() ? gD_[i] : V3{}; }

    void writeRest(float* dyn4, bool includeExtra = false) const;
    const Stats& stats() const { return stats_; }
    uint32_t vertexCount() const { return layout_.strands * layout_.points * 2; }
    const Layout& layout() const { return layout_; }

    V3 worldPoint(uint32_t strand, uint32_t point) const { const size_t i = idx(strand, point); return t_[i] + o_[i]; }
    V3 target(uint32_t strand, uint32_t point) const { return t_[idx(strand, point)]; }

    V3 boneTarget(uint32_t strand, uint32_t point) const { const size_t i = idx(strand, point); return i < tBone_.size() ? tBone_[i] : V3{}; }
    V3 offset(uint32_t strand, uint32_t point) const { return o_[idx(strand, point)]; }
    float freedom(uint32_t strand, uint32_t point, const Params& p) const;
    float looseness(uint32_t strand, const Params& p) const;

    void setReveal(float r) { reveal_ = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r); }
    float reveal() const { return reveal_; }
    bool strandRevealed(size_t s) const {
        if (reveal_ >= 0.999f) return true;
        uint32_t h = uint32_t(s) * 2654435761u;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        return float(h & 0xFFFFu) * (1.0f / 65536.0f) < reveal_;
    }

    void setTailTrim(std::shared_ptr<const std::vector<uint8_t>> cut) { std::atomic_store(&tailTrim_, std::move(cut)); }

    void setFork(std::shared_ptr<const ForkTable> fork) { std::atomic_store(&fork_, std::move(fork)); }

    void follow(const StrandSim& main, const SplitPart& part);
    void wayFrom(const StrandSim& main, uint32_t strand, uint32_t fork, V3* now, V3* last) const;

    void writeRestRevealed(float* dyn) const;

    size_t shortFillRows(uint32_t strand, size_t rows) const;
    float crownWeight(size_t strand, size_t row) const {
        if (strand >= crownFade_.size() || crownFade_[strand] <= 0.0f || row >= layout_.points) return 0.0f;
        const size_t i = strand * layout_.points + row;
        return i < crownMask_.size() ? float(crownMask_[i]) * (headFixK_ / 255.0f) * crownFade_[strand] : 0.0f;
    }
    float crownWidth(size_t strand, size_t row) const {
        return 0.30f * crownWeight(strand, row);
    }

    bool pointDrawn(uint32_t strand, uint32_t point, bool earRule = true, bool reveal = true) const;

    bool pointWorn(uint32_t strand, uint32_t point) const;

    bool strandReversed(uint32_t strand) const { return strand < reversed_.size() && reversed_[strand] != 0; }

    uint8_t braidMember(uint32_t strand) const { return strand < arc_.members.size() ? arc_.members[strand] : uint8_t(0); }
    bool pointFragHidden(uint32_t strand, uint32_t point) const {
        const size_t i = size_t(strand) * layout_.points + point;
        return i < fragHide_.size() && fragHide_[i] != 0;
    }

    void drawnCentresWorld(uint32_t strand, uint32_t j0, uint32_t j1, V3* out) const;

    const std::vector<uint8_t>& fineFrom() const { return fineFrom_; }
    const std::vector<uint8_t>& reversedStrands() const { return reversed_; }
    bool drawnAsCurve(uint32_t strand) const { return strand < slideOn_.size() && slideOn_[strand] != 0; }

    bool wetRootFwd(size_t s, M3& fwd) const;

    static constexpr float kShakeRate[4] = {1.0f, 1.9f, 1.3f, 0.9f};
    static constexpr float kGustRate[4] = {0.6f, 1.0f, 0.8f, 0.5f};
    V3 lastKick(uint32_t* serial = nullptr) const { if (serial) *serial = kickSerial_; return lastKick_; }

private:
    size_t idx(uint32_t s, uint32_t j) const { return size_t(s) * layout_.points + j; }
    struct Ctx {
        float resting = 0.0f;
        float ripple = 0.0f;
        float contactKeep = .80f;
        V3 weatherAxis{};
        float weatherSpeed = 0;
        float hanging = 0.0f;
        float wetCalm = 0.f, wetBond = 0.f;
        float travelShare = 0.0f;
        float motion = 0.0f;
        float swing = 0.0f;
        float headScale = 1.0f;
        float historyScale = 1.0f;
        V3 air{};
        V3 gravAcc{};
        V3 floatAcc{};
        V3 kick{};
        struct Col {
            Capsule cap;
            V3 mid;
            float reach2;
            V3 lo, hi;
            V3 stepA{}, stepB{};
            bool shoulder = false;
        };
        const std::vector<Col>* cols = nullptr;
        const std::vector<Plane>* planes = nullptr;
        float waterZ = -1e30f;
        float weight = 0, mess = 0, windResp = 0, var = 0, damping = 0;
        V3 guideGrav{};
        V3 guideWetSag{};
        V3 wetSag{};
        float tiltS = 0.0f;
        float supine = 0.0f;
        float tiltGravW = 0.0f;
        float turb = 0;
        float airStep = 1, drag = 0;
        float bend = 0;
        float reach = 1;
        float wet = 0;
        float look = 0;
        float damp = 1, accBlend = 1, waterDamp = 0, wavesF = 0;
        const SdfFrame* sdf = nullptr;
        const ShellFrame* shell = nullptr;
        float sdfMargin = 0.3f;
    };
    void strandFrame(size_t s, const std::vector<M34>& mats, int n, float h, bool reset, const Params& p, const Ctx& c);

    void followFrame(size_t s, int n, bool reset, float ease, const Params& p, const Ctx& c);
    void buildLeads(uint32_t stride);
    void budgetLeads(uint32_t budget);
    struct PairGuide { uint32_t second = 0; float blend = 0; float scale = 1; };
    std::vector<PairGuide> pairGuide_;
    uint32_t lastBudget_ = 0;
    void stepGuides(int n, float h, bool reset, const Params& p, const Ctx& c);
    void gripGuides(const std::vector<V3>& Gnew, float dt);
    void computeMobility(const std::vector<float>& mobB, const std::vector<float>& bendB);
    void rebuildGuideHelmetTuck();
    void easeHelmet(float dt);

    uint64_t shellPass(size_t s, V3* X, size_t P, const ShellFrame& f, float& maxMove, uint32_t& moved);

    struct Own {
        SplitPart part;
        std::vector<uint8_t> was;
        std::vector<uint8_t> fresh;
        std::vector<uint8_t> lock;
        std::vector<uint8_t> run;
        std::vector<size_t> open;
        std::vector<size_t> first, after;
        bool more = false;
    };
    std::shared_ptr<Own> own_;
    uint64_t version_ = 0;
    uint64_t calls_ = 0;
    void changed();
    const SplitPart* ownOf(size_t s) const { return own_ && own_->part.kScale && own_->part.fork[s] != 255 ? &own_->part : nullptr; }
    void ownWaves(size_t s, double seconds, const Params& p, float* seven) const;
    void ownSpread(const std::vector<M34>& mats, bool reset, bool parallel);
    const std::vector<size_t>& ownStrands(bool leads);
    void ownUnderWater(const Params& p, const Ctx& c, bool leads);

    Layout layout_{};
    uint32_t headBone_ = 0;
    std::vector<V3> rest_;
    std::vector<V3> restC_;
    std::vector<float> bendCos_;
    std::vector<float> rootDist_;
    std::vector<PointSkin> skin_;
    V3 headCentreSkin_{};
    std::vector<float> kScale_, iScale_;
    struct Noise { float f[6]; float ph[6]; V3 lean; };
    std::vector<Noise> noise_;
    double time_ = 0;
    double messClock_ = 0;
    float messRate_ = 1.0f;

    std::vector<V3> t_, tPrev_, tPrev2_;
    std::vector<V3> o_, oPrev_;
    std::vector<V3> accF_;
    std::vector<M3> inv_;
    std::vector<float> tip_;
    std::vector<uint8_t> bad_;
    std::vector<size_t> order_;
    V3 headCentre_{}, headCentrePrev_{};
    float windReach_ = 1.0f;
    float quietTime_ = 0.0f;
    std::vector<V3> restAt_;
    V3 headVel_{};

    BodyFeel feel_;
    TravelSmooth travelSmoothZ_;
    TravelSmooth travelSmooth_;
    V3 feelRigid_{};
    V3 pendingKick_{};
    V3 lastKick_{};
    uint32_t kickSerial_ = 0;
    std::vector<uint32_t> wetCount_;
    std::vector<uint32_t> tgtClamp_;
    std::vector<Ctx::Col> cols_;
    std::shared_ptr<const BedSurface> bed_;
    void rawCentresWorld(uint32_t s, uint32_t j0, uint32_t j1, V3* out) const;
    std::vector<Plane> planes_;

    std::vector<float> handAllow_;
    std::vector<float> bodyAllow_;
    std::vector<V3> sLo_, sHi_;
    std::vector<float> pushMax_;
    std::vector<float> sdfPushMax_;
    std::vector<int32_t> wisp_;
    std::vector<uint32_t> wispSeed_;
    std::vector<uint32_t> wispCount_;
    std::vector<V3> wispMean_;
    std::vector<int32_t> lock_;
    std::vector<uint32_t> lockSeed_;
    std::vector<uint32_t> lockCount_;
    std::vector<V3> lockMean_;
    std::vector<float> lockCoh_;

    std::vector<float> mob_, bendS_;
    std::vector<float> mobB_, bendB_;
    std::vector<V3> tBone_;
    std::vector<V3> boneBias_;
    bool usedLateBones_ = false;
    float turnSwing_ = 0.f;

    std::vector<uint32_t> guideStart_, guideMembers_;
    struct MotionPair { uint32_t a, b; };
    std::vector<MotionPair> motionPairs_;
    bool motionPairsReady_ = false;
    void pairNeighbors();
    void shareSideVelocity(const Params& p, float dt);

    struct StrandGuide {
        int16_t root = -1, adjacent = -1;
        uint8_t first = 0, count = 0;
        bool fringe = false;
        size_t segment(size_t j) const { return size_t(j - first < count ? adjacent : root); }
    };
    std::vector<StrandGuide> strandGuide_;
    std::vector<float> gMob_, gBend_;
    std::vector<V3> gT_, gTPrev_, gTPrev2_, gAcc_;
    std::vector<V3> gD_, gDPrev_;
    std::vector<V3> gX_;
    std::vector<V3> gSegB_, gSegS_;
    std::vector<V3> gTFrom_;
    std::vector<float> gRestDown_;
    std::vector<float> gHangState_;
    std::vector<float> gGrip_;
    std::vector<float> gWant_;
    std::vector<float> gBack_;
    V3 headFront_{};
    std::vector<V3> gCarry_;
    std::vector<Capsule> bodyNow_, bodyWas_;
    std::vector<V3> gDrape_;
    std::shared_ptr<const std::vector<uint8_t>> tieCuts_;
    float strandScale(size_t s) const {
        if (arc_.shortBraid && arc_.members[s] == 2) return 0.0f;
        return tieCuts_ && s < tieCuts_->size() && (*tieCuts_)[s] < layout_.points ? drawScale_ * (arc_.active ? 0.035f : 0.18f) : drawScale_;
    }
    float drawScale_ = 1.0f;

    std::vector<float> waveVals_;
    std::vector<V3> airF_;
    std::vector<float> rBase_;
    float rMax_ = 0.0f;
    float rKey_[5] = {-1, -1, -1, -1, -1};
    std::vector<float> edgeRank_;
    std::vector<V3> dWisp_;
    std::vector<V3> curlA_, curlB_;
    std::vector<V3> messW_;
    std::vector<float> curlPh_, curlLen_;
    std::vector<Ringlet> ringlets_;
    std::vector<float> curlRMax_;
    std::vector<int32_t> curlWisp_;
    uint32_t mobVersion_ = 0, rMobVersion_ = ~0u;

    std::vector<int32_t> lead_;
    std::vector<size_t> leadOrder_, followOrder_;
    uint32_t leadStride_ = 0, leadMobVersion_ = ~0u;
    bool stepped_ = false;
    float followEase_ = 0.0f;
    bool parallelWrite_ = true;
    std::vector<float> patch_;
    std::vector<uint8_t> submerged_;
    std::vector<float> waterK_;
    float wet_ = 0, wetThin_ = 0;
    float look_ = 0;
    float wetCollapse_ = 0;
    float wetCurl_ = 0, wetMess_ = 0;
    float wetTwist_ = 0, wetLockC_ = 0;
    float wetGrip_ = 0, waterCurl_ = 0;
    float curlStyle_ = 0.f;
    wet::CurlLoad curlLoad_{};
    bool styled(size_t s) const {
        return curlStyle_ > .001f && !(s < reversed_.size() && reversed_[s]) &&
               !(tieCuts_ && s < tieCuts_->size() && (*tieCuts_)[s] < layout_.points);
    }
    float curlSpace(size_t i) const {
        if (!helmetWanted_) return 1.f;
        return i < helmetSpread_.size() ? float(helmetSpread_[i]) * (1.f / 255.f) : 0.f;
    }
    bool looseWet(size_t s) const {
        return wet_ > 0.f && !(s < reversed_.size() && reversed_[s]) &&
               !(tieCuts_ && s < tieCuts_->size() && (*tieCuts_)[s] < layout_.points);
    }
    V3 curlWave(size_t s, size_t i, float u, const wet::Lock& lock, float freeK) const;
    V3 wetOffset(size_t s, size_t i, float u, const wet::Lock& lock, float wk, float freeK,
                 bool collapse, bool wetLines) const;
    std::vector<V3> wetFull_;
    std::vector<V3> wetEff_;
    std::vector<float> rootR_;
    std::vector<V3> dLock_;
    std::vector<V3> dWispWet_, dLockWet_;
    std::vector<float> wkS_;
    float wetKey_[3] = {-1, -1, -1};
    uint32_t wetMobVersion_ = ~0u;
    const HeadSDF* wetSdfFor_ = nullptr;
    uint32_t wetHeadFixVersion_ = ~0u;
    float wetScalpGap_ = 0.6f;
    void buildWetShape(const Params& p);

    void stepFrame(const std::vector<M34>& boneMats, float dt, const Params& p, const FrameInput& in);
    StepPlan plan_;
    const std::vector<Capsule>* stepCols_ = nullptr;
    uint8_t fixStepCols_ = 0;
    V3 feelAhead_{};
    bool feelAheadOn_ = false;
    std::vector<M34> fixFromMats_, fixMats_;
    std::vector<Capsule> fixFromCols_, fixCols_;
    float fixLag_ = 0.0f;
    float fixElapsed_ = 0.0f;
    float fixAvgDt_ = 0.0f;
    float fixDevDt_ = 0.0f;
    static constexpr int kFixDtRing = 64;
    float fixDts_[kFixDtRing] = {};
    int fixDtN_ = 0, fixDtI_ = 0;
    int fixLevel_ = -1;
    float fixUpWait_ = 0.0f;
    float fixH_ = 0.0f;
    int fixStale_ = 0;
    bool fixHave_ = false;
    std::vector<V3> rateHistory_, rateLo_, rateHi_;
    V3 rateHead_{};
    bool rateValid_ = false;
    float aheadK_ = 0.0f;

    static constexpr float kAheadCap = 0.25f;
    V3 drawOffset(size_t i) const {
        if (!(aheadK_ > 0.0f)) return o_[i];
        V3 d = (o_[i] - oPrev_[i]) * aheadK_;
        const float l = len(d);
        if (l > kAheadCap) d = d * (kAheadCap / l);
        return o_[i] + d;
    }
    std::vector<M34> lastMats_;
    float lastSubDt_ = 0.0f;
    float pendingDt_ = 0;
    int staleRun_ = 0;
    bool helmetActive_ = false;
    bool helmetWanted_ = false;
    uint32_t helmetRevision_ = 0;
    std::vector<uint8_t> helmetSpread_;
    std::vector<uint8_t> helmetCrown_;
    void fitHelmetSpread(bool shellReady);
    V3 helmetOriginSkin_{};
    std::vector<V3> helmetDelta_;
    std::vector<float> helmetTuck_;
    std::vector<uint8_t> helmetHide_;

    std::vector<uint8_t> deepHide_;
    std::vector<uint8_t> rootHide_;
    bool hideDeep_ = false;
    std::vector<V3> capSeat_;
    std::vector<V3> keptRest_;
    std::vector<uint32_t> keptIdx_;
    std::vector<float> keptW_;

    std::vector<uint16_t> keptTip_;
    uint16_t keptTipWidth_ = 0;
    V3 keptTipRoot_{};
    void findKeptTip();
    bool tipCovered(const std::vector<uint8_t>& cut) const;
    bool keptFollow_ = false;
    bool releaseKept_ = false;
    bool hasCapSkin_ = false;
    std::vector<PointSkin> keptSkin_;
    std::vector<float> keptMob_;
    std::vector<V3> keptHelmetDelta_;
    std::vector<float> keptHelmetTuck_;
    std::vector<uint8_t> keptHelmetHide_;
    std::vector<V3> keptHelmetDeltaFrom_, keptHelmetDeltaTo_;
    std::vector<float> keptHelmetTuckFrom_, keptHelmetTuckTo_;
    std::vector<uint8_t> keptShellSide_;
    uint8_t keptRestore_ = 0;
    void computeKeptMobility();
    void updateKeptShellSides();
    std::vector<float> gHelmetTuck_;
    std::vector<V3> helmetDeltaFrom_, helmetDeltaTo_;
    std::vector<float> helmetTuckFrom_, helmetTuckTo_;
    float helmetEase_ = 1.0f;

    TangentRest tr_;
    bool tSnap_ = true;
    bool needReset_ = true;

    std::shared_ptr<const HeadSDF> sdf_;
    M34 sdfToSkin_{};
    M34 skinToSdf_{};
    bool skinToSdfOk_ = false;
    float lastSdfMargin_ = 0.3f;

    std::vector<V3> headFix_;
    std::vector<uint8_t> crownMask_;
    std::vector<float> crownFade_;
    const HeadSDF* headFixFor_ = nullptr;
    float headFixK_ = 1.0f;
    uint32_t headFixStrands_ = 0, headFixPoints_ = 0;
    float headFixMax_ = 0.0f;
    float headFixMs_ = 0.0f;

    std::vector<uint8_t> earHide_;

    std::vector<uint8_t> fragHide_;
    std::vector<uint8_t> reversed_;
    struct FillSupport {
        int32_t point = -1;
        float t = 0;
        bool offScalp = false;
        uint8_t peg = 0;
    };
    std::vector<FillSupport> fillSupport_;
    std::vector<int32_t> fillAnchor_;
    V3 fillShift(size_t strand) const;
    bool roundDrawn(size_t strand, V3* world, V3* move) const;

    void roundStep(const Params& p, const Ctx& c, float dt, bool reset, const ShellFrame* shell);
    bool curveDrawn(size_t strand, const V3* world, V3* move, bool rounded, const Params& p, const Ctx& c, float ease, const ShellFrame* shell, const std::vector<uint8_t>* cutAt);
    std::vector<float> slide_;
    std::vector<float> slideTo_;
    uint32_t slideTurn_ = 0;
    std::vector<uint8_t> fineFrom_;
    std::vector<uint8_t> slideOn_;
    std::vector<V3> bendW_;
    std::vector<uint8_t> bendOn_;
    std::shared_ptr<const std::vector<uint8_t>> tailTrim_;
    std::shared_ptr<const ForkTable> fork_;
    float reveal_ = 1.0f;
    bool earRuleFor_ = true;
    float earOverFor_ = 1.5f;
    float earOverAll_[2]{0.0f, 0.0f};
    uint32_t headFixVersion_ = 0;
    EarStats earStats_{};
    void buildHeadFix(bool earRule, float earOverHide);
public:
    void setHideDeep(bool on) { if (hideDeep_ != on) changed(); hideDeep_ = on; }

    void setKeptCards(const std::vector<V3>& rest, const std::vector<PointSkin>& skin = {});
    const std::vector<PointSkin>& keptSkin() const { return keptSkin_; }
    V3 capOffset(size_t k) const {
        const size_t first = keptRest_.size() - capSeat_.size();
        return k >= first && k < keptRest_.size() ? capSeat_[k-first] * headFixK_ : V3{};
    }
    const std::vector<V3>& keptRest() const { return keptRest_; }
    bool keptFollow() const { return keptFollow_; }
    bool writesKeptCards() const {
        return !keptRest_.empty() && keptRest_.size() == layout_.extra &&
               (keptFollow_ || hasCapSkin_ || releaseKept_ || (helmetActive_ && keptHelmetDelta_.size() == keptRest_.size()) || keptRestore_ > 0);
    }
    size_t keptRigid() const { size_t n = 0; for (float m : keptMob_) n += m < 0.05f; return n; }
    const std::vector<float>& keptMobility() const { return keptMob_; }
    void setKeptFollow(bool on) {
        if (keptFollow_ && !on && !keptRest_.empty()) releaseKept_ = true;
        if (keptFollow_ != on) changed();
        keptFollow_ = on;
    }

    void committedKept() { releaseKept_ = false; }
    bool pendingKept() const { return releaseKept_; }
    uint32_t heldKeptCount() const {
        if (!writesKeptCards()) return 0;
        return keptFollow_ || helmetActive_ || keptRestore_ ? layout_.extra : layout_.cap;
    }
    static constexpr int kKeptK = 16;
    size_t keptBound() const { size_t n = 0; for (size_t k = 0; k * kKeptK < keptW_.size(); ++k) n += keptW_[k * kKeptK] > 0.0f; return n; }
    size_t deepHiddenPoints() const { size_t n = 0; for (uint8_t v : deepHide_) n += v; return n; }
    const std::vector<uint8_t>& earHidden() const { return earHide_; }
    const std::vector<uint8_t>& deepHidden() const { return deepHide_; }
    const std::vector<V3>& headFixOffsets() const { return headFix_; }
private:
    V3 headFixAt(size_t i) const {
        if (headFix_.size() <= i) return V3{};
        const float k = helmetActive_ && helmetTuck_.size() > i ? headFixK_ * (1.0f - helmetTuck_[i]) : headFixK_;
        return headFix_[i] * k;
    }
    M34 sdfWPrev_{};
    bool sdfPrevOk_ = false;
    SdfFrame sdfSub_[8];
    int sdfLastN_ = 0;

    std::shared_ptr<const HelmetShell> shell_;
    M34 shellToSkin_{}, skinToShell_{};
    M34 shellWPrev_{};
    bool shellPrevOk_ = false;
    ShellFrame shellSub_[8];
    std::vector<uint8_t> shellTgt_;
    std::vector<uint8_t> shellSide_;

    std::vector<V3> shakeAt_, shakeBy_;
    std::vector<uint8_t> shakeN_;
    std::vector<float> shellPushMax_;
    std::vector<uint32_t> shellMovedN_;
    std::vector<float> shellUs_;
    uint32_t openRefit_ = 0, exitRefit_ = 0;
    void refitAlongStrands(const std::vector<uint8_t>& refit);
    uint32_t probeEvery_ = 0;
    bool probeReady_ = false;
    std::vector<SdfProbePoint> probe_;
    Stats stats_{};

    struct TieArc {
        V3 root, axis, end, side, angle, rate, lift;
        size_t wovenVerts = 0;
        float span = 0, length = 0, theta = 0, sn = 0, cs = 1, support = 0;
        bool woven = false, active = false, shortBraid = false, highBand = false, afterHelmet = false;
        std::vector<uint8_t> members;
        V3 offset(V3 p) const;
    } arc_;
    std::vector<uint8_t> headRows_;

    bool followsTie(size_t s) const {
        return arc_.woven ? arc_.members[s] != 0 : (*tieCuts_)[s] < layout_.points;
    }
    void bindTieArc();
    void stepTieArc(const M34& head, V3 air, const FrameInput& in, float dt, bool reset);
};

}
