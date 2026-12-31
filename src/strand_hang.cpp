// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "strand_hang.h"
#include "trace.h"

#include "head_sdf.h"
#include "helmet_shell.h"
#include "pose_lerp.h"
#include "wet_rules.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <execution>
#include <limits>
#include <numeric>
#include <emmintrin.h>
#include <unordered_map>

namespace hs {
namespace {
constexpr float kGravity = 686.0f;
constexpr uint32_t kMaxNodes = 16;
constexpr uint32_t kMaxQ = 64;
constexpr uint32_t kMaxOver = 4;
constexpr uint32_t kMaxCtl = kMaxOver + kMaxNodes;
constexpr size_t kMaxCols = 128;
constexpr size_t kChainCols = 64;
static_assert(kChainCols <= std::numeric_limits<uint64_t>::digits && kChainCols <= kMaxCols);
constexpr float kChainRatio = 1.12f;
constexpr int kLivelyRounds = 2;
constexpr float kDrawRatio = 1.04f;

constexpr float kJoinSteps[4] = {0.40f, 0.55f, 0.75f, 0.90f};
inline float drawStep(uint32_t i) { return std::pow(kDrawRatio, float(i)) * (i < 4 ? kJoinSteps[i] : 1.0f); }

constexpr float kRoundLo = 0.9613f, kRoundHi = 0.8572f, kRoundMove = 0.5f;
constexpr int kRoundPasses = 6;

constexpr float kWornUp = 1e9f, kWornFull = 3.0f, kWornNone = 5.0f, kWornAgain = 1.0f;
constexpr float kWornJoin = 0.7f;
constexpr float kMinLength = 1.0f;
constexpr float kFloat = 0.15f;

constexpr float kMoveAir = 0.3f;
constexpr float kGustTravel = 0.24f;
constexpr float kOwnGust = 0.25f;
constexpr float kAirResponse = 1.2f;
constexpr float kFrontY = 2.0f;
constexpr float kBackLean = 0.5f;

constexpr float kSlopeLo = 0.70f, kSlopeHi = 0.90f;
constexpr float kSlopeFrom = 6.0f, kSlopeFull = 12.0f, kSlopeSide = 2.0f, kSlopeWide = 5.0f, kSlopePush = 1.0f;
constexpr float kWaterHold = 0.6f;
constexpr float kTurnArc = 16.0f;

constexpr float kTurnDrag = 0.5f;

constexpr float kDirTime = 0.15f;
constexpr float kQuietBand = 0.05f;
constexpr uint16_t kQuietSteps = 30;

constexpr float kStillBody = 12.0f, kStillHead = 40.0f, kStillJump = 15.0f, kStillMove = 1.2f;
constexpr float kStillShort = 0.15f, kStillFrom = 0.3f, kStillLong = 0.9f;
constexpr float kStillHair = 2.0f;

constexpr float kPressTime = 0.3f;
constexpr float kPressSpeed = 24.0f;
constexpr int kStillTurn = 8, kStillLet = 3, kStillHeld = 24, kStillMost = 80;
constexpr float kQuietStrand = 0.35f;

constexpr float kPartCalm = 0.012f;
constexpr float kPartWind = 0.06f;
constexpr float kPartHome = 4.0f;
constexpr float kPartFastest = 20.0f;
constexpr float kPartSettles = 0.15f;
constexpr float kQuietTouch = 0.25f;

constexpr float kFadeIn = 0.05f;
constexpr float kUvHi = 0.70f, kUvLo = 0.25f, kUvJitter = 0.12f;

constexpr float kUvNoTurn = 9.0f, kUvNoTurnShare = 0.35f;

constexpr float kEarZ = 1.0f, kChinZ = -6.5f, kFaceY = 5.0f, kFaceX = 4.5f;
constexpr float kAngMax = 50.0f, kDropMin = 5.0f, kDropRatio = 0.5f;
constexpr float kSupportShare = 0.15f;
constexpr float kStubLength = 3.0f;

constexpr float kScalpGap = 2.0f;
constexpr float kBelowR = 3.0f;
constexpr float kFreeHang = 4.0f, kFreeSteep = 0.7f;
constexpr float kFreeDrop = 0.25f;
constexpr float kWaySpeed = 2.5f, kWayShare = 1.0f, kWayEase = 0.15f, kWayMost = 3.0f;
constexpr float kTanKeep = 0.8f, kTanBlend = 2.0f;
constexpr float kJoinDown = 0.5f;
constexpr float kTiedShare = 0.4f;
constexpr float kTiedFrontY = 1.0f;
constexpr uint32_t kSupportStrands = 150;

constexpr float kEaseSpeed = 36.0f;
constexpr float kEaseRibbon = 54.0f;
constexpr float kWetWavePts = hs::wet::kCurlPtsPerTurn;

constexpr float kWetWaveAmp = 0.075f;

constexpr float kWetClumpRate = 2.5f;
constexpr float kWetLeanMax = 3.0f;

constexpr float kEaseMin = 0.5f;

constexpr float kEaseTail = 0.5f;

constexpr float kEaseOver = 3.0f;
constexpr float kShellSpeed = 24.0f;
constexpr float kShellRootSlope = 0.7f;
constexpr float kGearUnder = 0.5f;
constexpr float kGearStill = 0.08f;
constexpr float kGearJump = 4.0f;
constexpr float kGearCover = 16.0f;
constexpr float kGearRibbon = 3.0f;
constexpr float kGearNeck = 10.0f;
constexpr float kGearSlope = 1.5f;
constexpr float kGearTurn = 0.15f;

constexpr float kHelmReach = 3.0f;
constexpr float kHelmWrong = 0.4f;
constexpr float kHelmFloor = 2.0f;
constexpr float kHelmUnder = 0.5f;

constexpr float kRimRoundArc = 10.0f, kRimRoundAbove = 4.0f, kRimSkin = 0.15f;
constexpr int kRimRoundIter = 3;
constexpr float kPadStillSpeed = 60.0f;
constexpr float kHelmSpeed = 60.0f;

constexpr float kChainHard = 2.0f;
constexpr float kRibbonHard = 3.0f;
constexpr float kHardSlack = 0.5f;
constexpr int kChordSweeps = 3;
constexpr float kChordBelow = 18.0f;
constexpr float kChordAbove = 5.0f;
constexpr float kOverHard = 12.0f;

inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 lin(const M34& m, const V3& v) {
    return {m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z, m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
            m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z};
}
inline V3 trans(const M34& m) { return {m.m[0][3], m.m[1][3], m.m[2][3]}; }
inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
inline float smooth01(float x) { x = clamp01(x); return x * x * (3.0f - 2.0f * x); }

inline float wornMove(float depth, const V3& normal, const V3& taken) {
    const float start = depth + std::max(0.0f, dot(taken, normal));
    if (start <= kWornFull) return depth;
    if (start >= kWornNone) return 0.0f;
    return std::max(0.0f, depth - start * smooth01((start - kWornFull) / (kWornNone - kWornFull)));
}
inline V3 unitOr(const V3& v, const V3& fallback) {
    const float l2 = dot(v, v);
    return (l2 > 1e-12f && l2 < 1e30f) ? v * (1.0f / std::sqrt(l2)) : fallback;
}

struct DrySweep {
    V3 side{};
    float arch = 0.f, skew = 0.f, wave = 0.f;
    float joinZ = 0.f, phase = 0.f, layer = 0.f, hem = 0.f;
    float lockPhase = 0.f, lockTurn = 0.f, lockDepth = 0.f, lockHem = 0.f;

    void measure(const V3* p, size_t last, float arc) {
        if (last < 2 || !(arc > 1.f) || !std::isfinite(arc)) return;
        const V3 axis = p[0] * .67f + p[last] * .33f;
        side = unitOr(V3{-axis.y - 1.4f, axis.x, 0.f}, V3{1.f, 0.f, 0.f});
        const V3 normal{side.y, -side.x, 0.f};

        const float sector = std::atan2(axis.x, -axis.y - 1.4f);
        joinZ = p[0].z;
        phase = .90f * std::sin(2.f * sector - .43f) + .46f * std::sin(5.f * sector + .82f);
        layer = .5f + .5f * std::cos(7.f * sector + .21f * axis.z);
        const float towardsFace = smooth01((axis.y + 6.f) / 8.f);
        const float edge = .5f + .5f * std::sin(9.f * sector + .17f * axis.z - .70f);
        hem = .43f * towardsFace + .57f * edge * edge;
        V3 bend[3];
        size_t j = 1;
        float start = 0.f;
        for (int i = 0; i < 3; ++i) {
            const float t = .25f * float(i + 1), s = t * arc;
            float span = len(p[j] - p[j - 1]);
            while (j < last && start + span < s) {
                start += span;
                ++j;
                span = len(p[j] - p[j - 1]);
            }
            const V3 sample = p[j - 1] + (p[j] - p[j - 1]) * clamp01((s - start) / std::max(span, 1.e-5f));
            bend[i] = sample - (p[0] + (p[last] - p[0]) * t);
        }
        const V3 bow = (bend[0] + bend[1] * 2.f + bend[2]) * (1.f / 3.5f);
        const V3 turn = bend[2] - bend[0];
        const float limit = std::min(1.15f, arc * .095f);
        arch = std::clamp(dot(bow, side) * .86f, -limit, limit);
        skew = std::clamp(dot(turn, side) * .85f, -.75f * limit, .75f * limit);
        const float amount = std::abs(arch) * .8f + std::abs(skew) + .32f * std::abs(dot(turn, normal));
        wave = smooth01(amount / (.48f + .036f * arc));
    }
};

struct DryStyle {
    float waves = 1.f, separation = 1.f, ends = 1.f, flyaways = 1.f;
    bool advance(const HangParams& p, float dt, bool snap) {
        bool changed = false;
        const float step = snap || dt <= 0.f ? 1.5f : 9.f * dt;
        auto move = [&](float& value, float target) {
            target = std::isfinite(target) ? std::clamp(target, 0.f, 1.5f) : 1.f;
            if (value == target) return;
            changed = true;
            const float delta = target - value;
            value = std::abs(delta) <= step ? target : value + std::copysign(step, delta);
        };
        move(waves, p.waves);
        move(separation, p.lockSeparation);
        move(ends, p.layeredEnds);
        move(flyaways, p.flyaways);
        return changed;
    }
};
inline V3 vmin(const V3& a, const V3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 vmax(const V3& a, const V3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline bool finiteM(const M34& m) {
    for (const auto& row : m.m) for (float v : row) if (!std::isfinite(v)) return false;
    return true;
}
bool invertAffine(const M34& m, M34& out) {
    M3 inv;
    if (!invertLinear(m, inv)) return false;
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) out.m[r][c] = inv.m[r][c];
    const V3 t = inv.mul(trans(m)) * -1.0f;
    out.m[0][3] = t.x; out.m[1][3] = t.y; out.m[2][3] = t.z;
    return finiteM(out);
}
inline float linScale(const M34& m) {
    const V3 c0{m.m[0][0], m.m[1][0], m.m[2][0]}, c1{m.m[0][1], m.m[1][1], m.m[2][1]}, c2{m.m[0][2], m.m[1][2], m.m[2][2]};
    const float det = std::fabs(dot(c0, cross(c1, c2)));
    return det > 1e-12f ? std::cbrt(det) : 1.0f;
}
uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline float rnd01(uint32_t seed, uint32_t a, uint32_t b) {
    return float(mix64((uint64_t(seed) << 40) ^ (uint64_t(a) << 8) ^ uint64_t(b)) >> 40) * (1.0f / 16777216.0f);
}

struct Measure {
    bool drawn = false;
    uint32_t first = 0, last = 0;
    float len0 = 0.0f;
    float lenAll = 0.0f;
    V3 root{}, tip{};
    float margin = -100.0f;
};

inline float faceMargin(const V3& q) {
    return std::max(std::max((kFaceY - q.y) / 1.5f, (kChinZ - q.z) / 3.0f), (std::fabs(q.x) - kFaceX) / 1.5f);
}

inline bool joinOverFace(const V3& b) { return smooth01(faceMargin(b) + 0.5f) < 0.25f; }

void measureStrand(const V3* rc, const V3* rv, size_t P, const M34& toHead, Measure& m, V3* headPts = nullptr,
                   const StrandSim* sim = nullptr, uint32_t strandIdx = 0) {
    m = Measure{};
    const bool rev = sim && sim->strandReversed(strandIdx);
    V3 C[64];
    float cum[64];
    bool any = false;
    for (size_t u = 0; u < P; ++u) {
        const size_t j = rev ? (P - 1 - u) : u;
        C[u] = toHead.point(rc[j]);
        if (headPts) headPts[u] = C[u];
        cum[u] = u ? cum[u - 1] + len(C[u] - C[u - 1]) : 0.0f;
        const V3 w = rv[2 * j + 1] - rv[2 * j];
        const bool fragHid = sim && sim->pointFragHidden(strandIdx, uint32_t(j));
        if (!fragHid && dot(w, w) > 1e-12f) {
            if (!any) m.first = uint32_t(u);
            m.last = uint32_t(u);
            any = true;
        }
    }
    m.lenAll = cum[P - 1];
    if (!any || !finite(C[0]) || !finite(C[m.last]) || !std::isfinite(m.lenAll)) return;
    m.drawn = true;
    m.len0 = cum[m.last];
    m.root = C[0];
    m.tip = C[m.last];
    const int span = int(m.last) - int(m.first);
    const int i0 = std::clamp(int(m.last) - std::max(1, int(std::lround(float(span) / 3.0f))), 0, int(P) - 1);
    const V3 ed = unitOr(m.tip - C[i0], V3{0, 0, 0});
    const float ang = std::acos(std::clamp(-ed.z, -1.0f, 1.0f)) * 57.29578f;
    const float drop = m.root.z - m.tip.z;
    const float mAng = (kAngMax - ang) / 10.0f;
    const float mDrop = std::min((drop - kDropMin) / 3.0f, (drop / std::max(m.len0, 1e-6f) - kDropRatio) / 0.15f);
    const float mEar = (kEarZ - m.tip.z) / 3.0f;
    const float mFace = faceMargin(m.tip);
    m.margin = std::min(std::min(mEar, mDrop), std::min(mAng, mFace));
}
inline float fallOf(const Measure& m) { return m.drawn ? smooth01(m.margin + 0.5f) : 0.0f; }

void hangShape(const std::vector<V3>& H, size_t S, size_t P, const std::vector<int>& first, const std::vector<int>& last,
               std::vector<int>& exitAt, std::vector<uint8_t>& hangs) {
    exitAt.assign(S, -1);
    hangs.assign(S, 0);

    struct Key { int a, b, c; bool operator==(const Key& o) const { return a == o.a && b == o.b && c == o.c; } };
    struct KH { size_t operator()(const Key& k) const { return size_t(uint32_t(k.a) * 73856093u ^ uint32_t(k.b) * 19349663u ^ uint32_t(k.c) * 83492791u); } };
    std::unordered_map<Key, std::vector<V3>, KH> grid;
    std::unordered_map<Key, std::vector<V3>, KH> cols;
    auto cell = [](float v, float c) { return int(std::floor(v / c)); };
    for (size_t s = 0; s < S; ++s) {
        if (last[s] < 0) continue;
        const V3 r = H[s * P + size_t(first[s])];
        if (!finite(r)) continue;

        const V3 tip = H[s * P + size_t(last[s])];
        if (r.z < 0.0f && finite(tip) && tip.z - r.z > 2.0f) continue;
        grid[{cell(r.x, kScalpGap), cell(r.y, kScalpGap), cell(r.z, kScalpGap)}].push_back(r);
        cols[{cell(r.x, kBelowR), cell(r.y, kBelowR), 0}].push_back(r);
    }
    auto onScalp = [&](const V3& p) {
        const int a = cell(p.x, kScalpGap), b = cell(p.y, kScalpGap), c = cell(p.z, kScalpGap);
        for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) {
            const auto it = grid.find({a + i, b + j, c + k});
            if (it == grid.end()) continue;
            for (const V3& r : it->second) { const V3 e = r - p; if (dot(e, e) <= kScalpGap * kScalpGap) return true; }
        }
        return false;
    };
    auto underScalp = [&](const V3& p) {
        const int a = cell(p.x, kBelowR), b = cell(p.y, kBelowR);
        for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) {
            const auto it = cols.find({a + i, b + j, 0});
            if (it == cols.end()) continue;
            for (const V3& r : it->second) {
                const float dx = r.x - p.x, dy = r.y - p.y;
                if (dx * dx + dy * dy <= kBelowR * kBelowR && r.z <= p.z) return false;
            }
        }
        return true;
    };
    for (size_t s = 0; s < S; ++s) {
        if (last[s] < 0 || last[s] <= first[s]) continue;
        const V3* q = &H[s * P];
        int e = last[s] + 1;
        while (e > first[s] && finite(q[e - 1]) && !onScalp(q[e - 1])) --e;
        if (e > last[s]) continue;
        exitAt[s] = std::max(e, first[s] + 1);
        const int j0 = exitAt[s] - 1;
        float fl = 0.0f;
        for (int j = j0 + 1; j <= last[s]; ++j) fl += len(q[j] - q[j - 1]);
        const float drop = q[j0].z - q[last[s]].z;
        const bool steep = fl >= kFreeHang && drop >= kFreeSteep * fl;

        hangs[s] = uint8_t(steep || (drop >= kFreeDrop * fl && underScalp(q[last[s]])));
    }
}

inline void applyMark(Measure& m, const HangMarks* k, size_t s, size_t S) {
    if (!k || !m.drawn) return;
    unsigned v = 0;
    if (k->mode == 1) v = 1;
    else if (k->mode == 2) v = 2;
    else if (k->bits && k->strands == S) v = (k->bits[s >> 2] >> ((s & 3) * 2)) & 3u;
    if (v == 1 || v == 3) m.margin = 10.0f;
    else if (v == 2) m.margin = -100.0f;
}

inline unsigned markAt(const HangMarks* k, size_t s, size_t S) {
    if (!k) return 0;
    if (k->mode == 1) return 1;
    if (k->mode == 2) return 2;
    return (k->bits && k->strands == S) ? (k->bits[s >> 2] >> ((s & 3) * 2)) & 3u : 0u;
}

inline bool enoughFalls(float share, uint32_t nFall, const HangMarks* k, size_t S) {
    if (k && k->mode == 2) return false;
    bool adds = k && k->mode == 1;
    if (k && k->mode == 0 && k->bits && k->strands == S)
        for (uint32_t s = 0; s < k->strands && !adds; ++s) {
            const unsigned v = (k->bits[s >> 2] >> ((s & 3) * 2)) & 3u;
            adds = (v == 1 || v == 3);
        }
    if (adds) return nFall >= 12;
    return share >= kSupportShare && nFall >= kSupportStrands;
}

void splineWeights(float t0, float t1, float t2, float t3, float t, float w[4]) {
    auto den = [](float a) { return std::fabs(a) > 1e-6f ? a : 1e-6f; };
    const float a10 = (t1 - t) / den(t1 - t0), a11 = (t - t0) / den(t1 - t0);
    const float a21 = (t2 - t) / den(t2 - t1), a22 = (t - t1) / den(t2 - t1);
    const float a32 = (t3 - t) / den(t3 - t2), a33 = (t - t2) / den(t3 - t2);
    const float b1a = (t2 - t) / den(t2 - t0), b1b = (t - t0) / den(t2 - t0);
    const float b2a = (t3 - t) / den(t3 - t1), b2b = (t - t1) / den(t3 - t1);

    const float B1[4] = {b1a * a10, b1a * a11 + b1b * a21, b1b * a22, 0.0f};
    const float B2[4] = {0.0f, b2a * a21, b2a * a22 + b2b * a32, b2b * a33};
    for (int k = 0; k < 4; ++k) w[k] = a21 * B1[k] + a22 * B2[k];
}

float foldUv(float tB, float hi, float lo, int n, float q) {
    const float q1 = hi - tB;
    if (q <= q1) return tB + q;
    q -= q1;
    const float span = hi - lo;
    if (n > 0 && span > 1e-4f && q < float(n) * span) {
        const int pass = std::min(int(q / span), n - 1);
        const float w = q - float(pass) * span;
        return (pass & 1) ? lo + w : hi - w;
    }
    return std::min(1.0f, hi + (q - float(n) * span));
}

struct Col {
    Capsule cap;
    V3 ab;
    float invL2 = 0.0f;
    V3 mid;
    float reach = 0.0f;
    V3 lo, hi;
    float R = 0.0f;
    float grow = 0.0f;
    bool moving = false;
    void finish() {
        ab = cap.b - cap.a;
        const float l2 = dot(ab, ab);
        invL2 = l2 > 1e-10f ? 1.0f / l2 : 0.0f;
        mid = (cap.a + cap.b) * 0.5f;
        reach = std::sqrt(l2) * 0.5f + grow;
        lo = vmin(cap.a, cap.b) - V3{grow, grow, grow};
        hi = vmax(cap.a, cap.b) + V3{grow, grow, grow};
    }
};

inline bool ownBody(const Col& col) { return !(col.cap.flags & (kColOwnHead | kColHand | kColExternal)); }

inline bool pushOut(V3& x, const Col& col, float R, float& depth, V3& n) {
    const float t = std::clamp(dot(x - col.cap.a, col.ab) * col.invL2, 0.0f, 1.0f);
    const V3 c = col.cap.a + col.ab * t;
    const V3 d = x - c;
    const float d2 = dot(d, d);
    if (d2 >= R * R) return false;
    const float dl = std::sqrt(d2);
    n = dl > 1e-5f ? d * (1.0f / dl) : V3{0.0f, -1.0f, 0.0f};
    depth = R - dl;
    x = c + n * R;
    return true;
}
inline bool pushOutSide(V3& x, const Col& col, float R, const V3& prev, float& depth, V3& n) {
    const float t = std::clamp(dot(x - col.cap.a, col.ab) * col.invL2, 0.0f, 1.0f);
    const V3 c = col.cap.a + col.ab * t;
    const V3 d = x - c;
    const float d2 = dot(d, d);
    if (d2 >= R * R) return false;
    const float dl = std::sqrt(d2);
    n = dl > 1e-5f ? d * (1.0f / dl) : V3{0.0f, -1.0f, 0.0f};
    if (dl < 0.40f * R) {
        const V3 dp = prev - c;
        const float dpl = len(dp);
        if (dpl > 1e-4f) {
            const float w = 1.0f - dl / (0.40f * R);
            const V3 bl = n * (1.0f - w) + dp * (w / dpl);
            const float bll = len(bl);
            if (bll > 1e-5f) n = bl * (1.0f / bll);
        }
    }
    depth = R - dl;
    x = c + n * R;
    return true;
}

struct Box {
    V3 c;
    V3 ax[3];
    float h[3] = {0.0f, 0.0f, 0.0f};
    float k[3] = {0.0f, 0.0f, 0.0f};
    float rho = 0.0f;
    int thin = 0;
    int w = -1;
    float ws = 1.0f;
    float os = 0.0f;
    float rad2 = 0.0f;
    V3 lo, hi;
    void finish(float grow) {
        thin = h[0] <= h[1] ? (h[0] <= h[2] ? 0 : 2) : (h[1] <= h[2] ? 1 : 2);
        rho = h[thin];
        for (int a = 0; a < 3; ++a) k[a] = h[a] - rho;
        os = w == thin ? ws : 0.0f;
        const float r = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]) + grow + 1.0f;
        rad2 = r * r;
        V3 e{grow, grow, grow};
        for (int a = 0; a < 3; ++a) e += V3{std::fabs(ax[a].x), std::fabs(ax[a].y), std::fabs(ax[a].z)} * h[a];
        lo = c - e;
        hi = c + e;
    }
};

void makeBox(Box& b, const GearBox& g, bool hasAxis, const V3& A, const V3& D, int keepW, float keepS, float grow) {
    b.c = g.c;
    b.ax[0] = unitOr(g.ax[0], V3{1.0f, 0.0f, 0.0f});
    b.ax[1] = unitOr(g.ax[1], V3{0.0f, 1.0f, 0.0f});
    b.ax[2] = unitOr(g.ax[2], V3{0.0f, 0.0f, 1.0f});
    b.h[0] = std::max(std::fabs(g.half.x), 0.01f);
    b.h[1] = std::max(std::fabs(g.half.y), 0.01f);
    b.h[2] = std::max(std::fabs(g.half.z), 0.01f);
    b.w = -1;
    b.ws = 1.0f;
    if (hasAxis) {
        const V3 rel = g.c - A;
        const V3 toBody = (A + D * dot(rel, D)) - g.c;
        const float dist = len(toBody);
        if (dist > 1e-3f) {
            float s[3];
            int best = 0;
            for (int a = 0; a < 3; ++a) {
                s[a] = dot(b.ax[a], toBody) / dist;
                if (std::fabs(s[a]) > std::fabs(s[best])) best = a;
            }
            if (keepW >= 0 && keepW < 3 && s[keepW] * keepS < 0.0f && std::fabs(s[keepW]) > std::fabs(s[best]) - kGearTurn) best = keepW;
            b.w = best;
            b.ws = s[best] > 0.0f ? -1.0f : 1.0f;
        }
    }
    b.finish(grow);
}

inline float boxPush(const Box& b, V3& p, float need, float slack, V3& n, uint8_t& face) {
    const V3 q = p - b.c;
    if (dot(q, q) >= b.rad2) { face = 0; return 0.0f; }
    const float lim = b.rho + need;
    float l[3], e[3];
    for (int j = 0; j < 3; ++j) {
        const int i = j == 0 ? b.thin : (j <= b.thin ? j - 1 : j);
        l[i] = dot(q, b.ax[i]);
        e[i] = std::max(std::fabs(l[i]) - b.k[i], 0.0f);
        if (e[i] >= lim + 1.0f) { face = 0; return 0.0f; }
    }
    const float o2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    if (o2 >= lim * lim) {
        if (o2 >= (lim + 1.0f) * (lim + 1.0f)) face = 0;
        return 0.0f;
    }
    const int t = b.thin;
    const float lat2 = o2 - e[t] * e[t];
    const float tw = b.os * l[t];
    const bool rim = lat2 > 1e-8f;
    if (b.os == 0.0f) face = 0;
    else if (face == 0) face = tw >= (rim ? 0.0f : -kGearUnder * b.rho) ? 1 : 2;
    else if (face == 2 && tw > 0.0f) face = 1;
    float mv;
    V3 nv;
    if (rim && face == 1 && tw < 0.0f) {
        const float il = 1.0f / std::sqrt(lat2);
        nv = V3{};
        for (int i = 0; i < 3; ++i) if (i != t) nv += b.ax[i] * (l[i] < 0.0f ? -e[i] * il : e[i] * il);
        mv = std::sqrt(std::max(lim * lim - tw * tw, 0.0f)) - lat2 * il;
    } else if (rim || b.os == 0.0f) {
        if (o2 > 1e-10f) {
            const float kk = 1.0f / std::sqrt(o2);
            nv = b.ax[0] * (l[0] < 0.0f ? -e[0] * kk : e[0] * kk) + b.ax[1] * (l[1] < 0.0f ? -e[1] * kk : e[1] * kk) + b.ax[2] * (l[2] < 0.0f ? -e[2] * kk : e[2] * kk);
            mv = lim - o2 * kk;
        } else {
            nv = b.ax[t];
            mv = lim;
        }
    } else {
        const float sd = face == 1 ? 1.0f : -1.0f;
        nv = b.ax[t] * (b.os * sd);
        mv = lim - sd * tw;
    }
    if (!(mv > slack)) return 0.0f;
    p += nv * (mv - slack);
    n = nv;
    return mv - slack;
}

inline float boxIn(const Box& b, const V3& p, float need) {
    const V3 q = p - b.c;
    if (dot(q, q) >= b.rad2) return 0.0f;
    const float e[3] = {std::max(std::fabs(dot(q, b.ax[0])) - b.k[0], 0.0f), std::max(std::fabs(dot(q, b.ax[1])) - b.k[1], 0.0f),
                        std::max(std::fabs(dot(q, b.ax[2])) - b.k[2], 0.0f)};
    return std::max(0.0f, b.rho + need - std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]));
}

inline float headSlack(const V3& p, const V3& c, const V3& up) {
    const float h = dot(p - c, up) + kGearNeck;
    return h > 0.0f ? h * kGearSlope : 0.0f;
}

inline float gearPush(const Box& b, V3& p, float need, float slack, const V3& hc, const V3& up, V3& n, uint8_t& face) {
    const float soft = headSlack(p, hc, up);
    const V3 x0 = p;
    const float dep = boxPush(b, p, need, slack, n, face);
    if (!(soft > 0.0f) || !(dep > 0.0f)) return dep;
    p = x0;
    const float over = dep - soft;
    if (!(over > 0.0f)) return 0.0f;
    const V3 dv = n + up * kGearSlope;
    const float den = 1.0f + kGearSlope * kGearSlope + 2.0f * kGearSlope * dot(n, up);
    if (!(den > 0.05f)) return 0.0f;
    const float dl = len(dv);
    p += dv * (over / den);
    n = dv * (1.0f / dl);
    return over * dl / den;
}

inline float gearSlack(float in, float arc) { return std::max(0.0f, in - kShellRootSlope * arc); }

constexpr float kGuardY = 1.5f, kGuardLo = -10.0f, kGuardLoFade = -14.0f, kGuardZ = 7.5f, kGuardTop = 9.25f, kGuardX = 5.2f;
constexpr float kGuardSlope = 1.0f, kGuardTravel = 2.5f;

constexpr float kGuardEase = 0.5f, kGuardBlend = 1.2f;

constexpr float kLoneGap = 0.6f, kLoneLength = 2.0f, kGuardTravelLone = 3.6f;
constexpr uint32_t kLoneMates = 3;
constexpr float kGuardWind0 = 20.0f, kGuardWind1 = 80.0f;
struct GuardRoot {
    float x0 = 0.0f;
    float shift = 0.0f;
    bool ramp = false;
};
inline float guardReq(const V3& h, float shift = 0.0f) {
    const float z = h.z + shift;
    if (!(h.y > kGuardY) || !(h.z > kGuardLoFade) || !(z < kGuardTop)) return 0.0f;
    const float top = clamp01((kGuardTop - z) / (kGuardTop - kGuardZ));
    const float bot = smooth01((h.z - kGuardLoFade) / (kGuardLo - kGuardLoFade));
    return kGuardX * top * bot;
}
inline GuardRoot guardRoot(const V3& r, float side) {
    GuardRoot g;
    const float xs = r.x * side;
    g.x0 = xs;
    if (!(guardReq(r) > xs)) return g;
    if (xs >= 0.0f && r.z >= kGuardZ) g.shift = std::max(0.0f, kGuardTop - (kGuardTop - kGuardZ) * xs / kGuardX - r.z);
    else g.ramp = true;
    return g;
}

inline bool guardJoinOk(const V3& b) { return b.z >= kGuardZ || guardReq(b) - std::fabs(b.x) <= kGuardTravel; }

inline float guardWindWeight(float airHeadX, float side) {
    const float inWind = -airHeadX * side;
    if (!(inWind > kGuardWind0)) return 1.0f;
    return 1.0f - smooth01((inWind - kGuardWind0) / (kGuardWind1 - kGuardWind0));
}

inline bool guardPush(V3& h, const GuardRoot& g, float arc, float side, float weight, float xLive, bool helmet, bool soft = false) {
    if (!(weight > 1e-4f)) return false;

    float req = helmet && h.z <= kGuardLo ? 0.0f : guardReq(h, g.shift) * weight;
    if (g.ramp) {
        const float xBase = (xLive >= 0.0f) ? std::min(g.x0, xLive) : g.x0;
        const float a = std::max(arc, 0.0f);
        if (soft) {
            const float own = xBase + kGuardSlope * a * a / (a + kGuardEase);
            const float k = std::max(kGuardBlend - std::fabs(req - own), 0.0f);
            req = std::min(req, own) - k * k * (0.25f / kGuardBlend);
        } else {
            req = std::min(req, xBase + kGuardSlope * a);
        }
    } else if (weight < 0.999f && xLive >= 0.0f) {
        req = std::min(req, xLive + kGuardSlope * std::max(arc, 0.0f));
    }
    if (!(req > 0.0f)) return false;

    if (!helmet) {
        req *= 1.0f - smooth01((h.y - 10.0f) * 0.20f);
        if (!(std::fabs(h.x) < req)) return false;
        if (h.x * side < -0.5f) side = -side;
    }
    if (!(h.x * side < req)) return false;
    h.x = side * req;
    return true;
}

struct Helm {
    const HelmetShell* sh = nullptr;
    M34 in, out;
    V3 lo, hi;
    V3 c;
    float r2 = 0.0f;
    float inv = 1.0f;
};

inline bool helmNear(const Helm& h, const V3& xs) {
    return (xs.x >= h.lo.x) & (xs.x <= h.hi.x) & (xs.y >= h.lo.y) & (xs.y <= h.hi.y) & (xs.z >= h.lo.z) & (xs.z <= h.hi.z);
}

inline bool helmAsk(const Helm& h, const V3& xs, HelmetShell::Q& q) {
    if (!helmNear(h, xs)) return false;
    if (!h.sh->query(xs, q)) return false;
    return xs.z >= h.sh->origin().z || q.flr >= kHelmFloor;
}

inline bool helmBox(const Helm& h, const V3& xs) {
    if (!helmNear(h, xs)) return false;
    if (xs.z >= h.sh->origin().z) return true;
    if (xs.z + kHelmUnder < h.sh->zBottom()) return false;
    HelmetShell::Q q;
    return (helmAsk(h, xs, q) && !q.open) || (helmAsk(h, V3{xs.x, xs.y, xs.z + kHelmUnder}, q) && !q.open);
}

inline uint8_t helmSide(const Helm& h, const V3& xs, uint8_t prev, uint8_t own, const V3* ps, HelmetShell::Q& q) {
    if (!helmAsk(h, xs, q)) return 0;
    if (prev) {
        if (prev == 1 ? !(q.r > q.lim) : !(q.r < q.out)) return prev;
        if (ps) {
            HelmetShell::Q m;
            if (helmAsk(h, (*ps + xs) * 0.5f, m)) return prev;
        } else {
            return prev;
        }
    } else if (own) {
        return own;
    }
    return h.sh->entersUnder(q) ? 1 : 2;
}

inline float helmKeep(const HelmetShell::Q& q, V3& xs, uint8_t side, float need) {
    float want;
    if (side == 1) {
        if (!(q.r > q.lim)) return 0.0f;
        want = q.lim;
    } else {
        want = q.out + need;
        if (!(q.r < want)) return 0.0f;
    }
    const float mv = std::fabs(want - q.r);
    xs = q.r > 1e-4f ? q.ro + (xs - q.ro) * (want / q.r) : q.ro + V3{0.0f, -want, 0.0f};
    return mv;
}

inline float helmEdge(const Helm& h, const V3& ps, V3& xs, uint8_t t, float allow = 0.0f) {
    V3 ms = (ps + xs) * 0.5f;
    const V3 m0 = ms;
    HelmetShell::Q q;
    if (!helmAsk(h, ms, q)) return 0.0f;
    if (t == 1) q.lim += allow;
    else q.out -= allow;
    if (!(helmKeep(q, ms, t, 0.0f) > 0.0f)) return 0.0f;
    const V3 dv = (ms - m0) * 2.0f;
    xs += dv;
    return len(dv);
}

inline float helmEdgeRim(const Helm& h, const V3& ps, V3& xs) {
    V3 ms = (ps + xs) * 0.5f;
    const V3 m0 = ms;
    HelmetShell::Q q;
    if (!helmAsk(h, ms, q)) return 0.0f;
    q.lim = std::max(q.lim, std::min(q.lim + h.sh->clearance(), q.out - h.sh->outClear()) - kRimSkin);
    if (!(helmKeep(q, ms, 1, 0.0f) > 0.0f)) return 0.0f;
    const V3 dv = (ms - m0) * 2.0f;
    xs += dv;
    return len(dv);
}

inline uint8_t helmSideNode(const Helm& h, const V3& xs, uint8_t up, uint8_t own, HelmetShell::Q& q) {
    if (!helmAsk(h, xs, q)) return 0;
    if (own) return own;
    return ((up == 1 && q.r <= q.out + 0.5f) || h.sh->entersUnder(q)) ? 1 : 2;
}

inline float helmWrong(const HelmetShell::Q& q, uint8_t side) { return side == 1 ? std::max(0.0f, q.r - q.lim) : std::max(0.0f, q.out - q.r); }

struct CapeLift {
    struct Bin {
        float b = 0, h = 0, db = 0, dh = 0, w = 0;
        void add(const Bin& a, float s) {
            b += a.b * s; h += a.h * s;
            db += a.db * s; dh += a.dh * s; w += a.w * s;
        }
    };
    static constexpr int W = 15, N = 18;
    Bin bins[W * N]{};
    V3 origin{}, right{}, back{}, up{};
    bool active = false;

    void build(const TorsoShell::Overlay& cape, const TorsoShell::Pose& pose, V3 neck) {
        const auto& now = cape.points();
        const auto& prev = cape.previousPoints();
        origin = neck;
        right = pose.x[4];
        back = pose.y[4] * -1.f;
        up = unitOr(cross(back, right), V3{0, 0, 1});
        std::fill_n(bins, W * N, Bin{});
        int count = 0;
        for (size_t i = 0; i < now.size(); ++i) {
            const V3 a = now[i] - origin;
            const float b = dot(a, back), h = dot(a, up);
            if (!(b > 12.f && b < 86.f && h > -70.f && h < 55.f)) continue;
            const float r = std::sqrt(b*b + h*h);
            const float u = 7.f + dot(a, right) * 0.25f, v = r * 0.2f;
            if (!(u >= 0 && u < W-1 && v >= 2 && v < N-1)) continue;
            const int x = int(u), y = int(v);
            const float dx = u - x, dy = v - y;
            V3 dp = i < prev.size() ? now[i] - prev[i] : V3{};
            if (!(dot(dp,dp) < 24.f*24.f)) dp = {};
            const Bin cur{b, h, dot(dp, back), dot(dp, up), 1.f};
            Bin* f = &bins[y*W + x];
            f[0].add(cur, (1-dx)*(1-dy)); f[1].add(cur, dx*(1-dy));
            f[W].add(cur, (1-dx)*dy); f[W+1].add(cur, dx*dy);
            if (b > 19.f && h > -0.85f*b) ++count;
        }
        active = count >= 5;
    }

    void support(V3& p, V3& old, const V3& carry, float t, float dt, float share, float margin) const {
        const V3 a = p - origin;
        const float b = dot(a, back);
        if (!(b > 7.f && b < 82.f)) return;
        const float h = dot(a, up);
        const float r = std::sqrt(b*b + h*h);
        const float u = 7.f + dot(a, right)*0.25f, v = r*0.2f;
        if (!(u >= 0 && u < W-1 && v > 2.3f && v < N-1)) return;
        const int x = int(u), y = int(v);
        const float dx = u-x, dy = v-y;
        const Bin* f = &bins[y*W + x];
        Bin c;
        c.add(f[0], (1-dx)*(1-dy)); c.add(f[1], dx*(1-dy));
        c.add(f[W], (1-dx)*dy); c.add(f[W+1], dx*dy);
        if (c.w < 0.12f) return;
        const float cb = c.b - (1.f-t)*c.db, ch = c.h - (1.f-t)*c.dh;
        if (cb < 13.f*c.w || ch < -0.85f*cb) return;
        const float gap = margin + (b*ch - h*cb) / std::sqrt(cb*cb + ch*ch);
        if (gap <= 0) return;
        const float w = smooth01((b-7.f)/7.f) * smooth01((c.w-.12f)*2.f) *
                        smooth01((ch / cb + 0.85f) * 1.65f);
        const V3 n = (up*b - back*std::min(h,0.f)) * (1.f / r);
        const float dist = std::min(gap, 215.f*dt) * w;
        p += n * dist;
        old += n * dist;
        const float rel = dot(p - old - carry, n);
        const float rise = (b*c.dh - h*c.db) * share / (r*c.w);
        const float take = std::clamp(rise*0.48f - rel, 0.f, 90.f*dt);
        old -= n * (take*w);
    }
};

}

inline V3 stillMove(const V3& by, V3& was, uint8_t& n, bool jumps, float most) {
    const float bb = dot(by, by), ww = dot(was, was), bw = dot(by, was);
    was = by;
    if (!(bb < 400.0f)) { n = 0; return by; }
    constexpr float m2 = 0.008f * 0.008f;
    int k = int(n);
    if (jumps) k += 3 * kStillTurn;
    else if (bb > m2 && ww > m2 && bw < 0.0f && bw * bw > 0.25f * bb * ww) k += kStillTurn;
    else k -= kStillLet;
    n = uint8_t(std::clamp(k, 0, kStillMost));
    if (!n) return by;
    float a = 1.0f / (1.0f + 0.25f * float(n));
    if ((jumps || n > kStillHeld) && a * a * bb > most * most) a = most / std::sqrt(bb);
    return by * a;
}

struct PartnerHair {
    static constexpr int W = 16, H = 30;
    struct Cell { float mass = 0.0f, radius = 0.0f; };
    Cell vox[W * W * H];
    M34 from, to;
    std::shared_ptr<const PartnerHair> next;

    static V3 radial(const V3& p) {
        return {p.x, p.y - 1.84f, std::max(p.z - 4.96f, 0.0f)};
    }
    template<class F> static void visit(const V3& p, F f) {
        const V3 u = p * 0.5f + V3{7.5f, 6.58f, 21.0f};
        if (!(u.x >= 0 && u.x < W - 1 && u.y >= 0 && u.y < W - 1 && u.z >= 0 && u.z < H - 1)) return;
        const int x = int(u.x), y = int(u.y), z = int(u.z);
        const float a = u.x - float(x), b = u.y - float(y), c = u.z - float(z);
        for (int k = 0; k < 2; ++k) {
            const float wz = k ? c : 1.0f - c;
            for (int j = 0; j < 2; ++j) {
                const float wyz = wz * (j ? b : 1.0f - b);
                const int i = ((z + k) * W + y + j) * W + x;
                f(i, wyz * (1.0f - a));
                f(i + 1, wyz * a);
            }
        }
    }
    V3 push(const V3& p) const {
        float w = 0.0f, r = 0.0f;
        visit(p, [&](int i, float a) {
            w += vox[i].mass * a;
            r += vox[i].radius * a;
        });
        if (!(w > 0.12f)) return {};
        const V3 n = radial(p);
        const float d = len(n);
        if (!(d > 1.0f)) return {};
        const float gap = r / w + 1.04f - d;
        if (!(gap > 0.0f)) return {};
        const float strength = smooth01((w - 0.12f) * 0.72f);
        return n * (std::min(gap, 1.65f) * strength / d);
    }
};

std::shared_ptr<const PartnerHair> CapturePartnerHair(const StrandSim& sim, const M34& solvedHead, const M34& head,
                                                      std::shared_ptr<const PartnerHair> next) {
    V3 lo, hi;
    M34 inverse;
    const Layout& L = sim.layout();
    const uint32_t S = L.strands, P = L.points;
    if (!S || P < 2 || P > 64 || !sim.bounds(lo, hi) || !finiteM(solvedHead) || !finiteM(head) ||
        !invertAffine(solvedHead, inverse) || len(trans(solvedHead) - trans(head)) > 24.0f ||
        !(linScale(head) > 0.05f && linScale(head) < 5.0f)) return next;
    auto field = std::make_shared<PartnerHair>();
    field->from = solvedHead;
    field->to = head;
    const uint32_t count = std::min(S, 384u);
    uint32_t added = 0;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t s = uint32_t((uint64_t(k) * S + S / 2) / count);
        V3 row[64];
        sim.drawnCentresWorld(s, 0, P - 1, row);
        for (uint32_t j = 0; j < P; ++j) {
            if (!sim.pointDrawn(s, j) || !finite(row[j])) continue;
            const V3 p = inverse.point(row[j]);
            const float radius = len(PartnerHair::radial(p));
            if (!(radius > 1.0f && radius < 22.0f)) continue;
            PartnerHair::visit(p, [&](int i, float a) {
                field->vox[i].mass += a;
                field->vox[i].radius += a * radius;
            });
            ++added;
        }
    }
    if (!added) return next;
    field->next = std::move(next);
    return field;
}

struct PartnerFrame {
    std::shared_ptr<const PartnerHair> first;
    M34 toHead[2], toWorld[2];
    int count = 0;
    void at(const std::shared_ptr<const PartnerHair>& fields, float t) {
        first = fields;
        count = 0;
        for (auto* f = first.get(); f && count < 2; f = f->next.get()) {
            toWorld[count] = lerpPose(f->from, f->to, t);
            if (!invertAffine(toWorld[count], toHead[count])) break;
            ++count;
        }
    }
    V3 push(const V3& p) const {
        const auto* f = first.get();
        V3 d;
        int hits = 0;
        for (int i = 0; i < count; ++i, f = f->next.get()) {
            const V3 v = f->push(toHead[i].point(p));
            if (!(dot(v, v) > 0.0f)) continue;
            d += lin(toWorld[i], v);
            ++hits;
        }
        const float l2 = dot(d, d);
        if (!(l2 > 0.0f)) return {};
        return d * std::min(hits > 1 ? 0.5f : 1.0f, 1.65f / std::sqrt(l2));
    }
};

struct Hang::Impl {
    std::shared_ptr<const ForkTable> fork;

    uint64_t version = 0, calls = 0;
    void changed() {
        static std::atomic<uint64_t> last{0};
        version = ++last;
    }
    struct Split {
        std::vector<uint8_t> open;
        std::vector<uint8_t> node;
        std::vector<V3> off;
    };
    std::shared_ptr<Split> split;
    struct Rib {
        int32_t parent = -1;
        uint8_t ja = 0, jb = 0, nO = 0;
        uint8_t rev = 0;
        uint8_t must = 0;
        uint8_t face = 0;
        bool losesStart = false;
        GuardRoot gRoot;
        uint16_t cover = 0;
        float wide = 1.0f;
        uint16_t stand = 0;
        uint32_t c0 = 0, c1 = 0;
        float w0 = 1.0f, w1 = 0.0f;
        float part0 = 1e30f, partK = 0.0f;
        float rank = 0.0f;
        float rS = 0.0f;
        float rV = 0.0f;
        float lenBase = 0.0f;
        DrySweep sweep{};
        float outerWisp = 0.f, dryWisp = 0.f, dryLayer = 0.f, dryMix = 0.f;
        uint8_t endPoint = 0;
        float lenOver = 0.0f;
        float Lp = 1.0f;
        float tipZ = 0.0f, fall = 0.0f;
        float halfA = 0.0f;
        float patch = 1.0f;
        wet::Lock lock{};
        V3 wetSide{};
        float wetSkew = 0.f, wetCrown = 0.f, wetHem = 0.f, wetPhase = 0.f;

        bool wetOk = false;
        V3 toWisp{}, cA{}, cB{}, mess{};
        float cPh = 0.0f, cLen = 7.0f;
        StrandSim::Ringlet ring{};
        float cRJ = 1e30f;
        float uJ = 1.0f, uJ14 = 1.0f;
        uint32_t wc0 = 0, wc1 = 0;
        float ww1 = 0.0f, wPart0 = 1e30f, wPartK = 0.0f;
        float lay = 0.0f;
        float wPh = 0.0f, wF = 1.0f;
        float crown[kMaxOver]{};
        float over[kMaxOver] = {0, 0, 0, 0};
        V3 side0{}, own{};
        float L = 0.0f, Ltot = 0.0f;

        float uvDir[2] = {0, 0};
        float uvDens = 0.0f;
        float uvBox[4] = {0, 0, 1, 1};
        float uvHi = kUvHi, uvLo = kUvLo;
    };
    float fanRelease = 0.0f;
    struct Chain {
        float fan = 0.0f;
        V3 root{}, rootPrev{}, dir{0, 0, -1};
        float L = 0.0f, clear = 0.0f, rGroup = 0.0f;
        float rV = 0.0f;
        float wavePh[4] = {0, 0, 0, 0}, waveF[4] = {1, 1, 1, 1};
        bool strandAsleep = false;
        uint16_t beside = 0;
        bool part = false;
        float strandPh[4] = {0, 0, 0, 0};
        uint32_t nb[3] = {0, 0, 0};
        float nbD[3] = {0, 0, 0};
        uint8_t nNb = 0, layer = 0;
        uint16_t quiet = 0;
        bool asleep = false;
        V3 sleepRoot{};
        uint32_t m0 = 0, m1 = 0;
        uint32_t bodyMask = 0;
        uint8_t sleeveMask = 0;
        bool shClose = false;
        float maxPush = 0.0f;
        float handTime = 0.0f;
        float press = 0.0f;
        float partnerPush = 0.0f;
        bool capped = false;
        bool touched = false;
        bool ease = false;

        bool helmWas = false;
        uint8_t rootSide = 0;
        float wetMean = 0.0f;
        float clump = 0.0f;

        float gSide = 1.0f;
        GuardRoot gRoot;
        bool gFront = false;
        bool sideSwap = false;
        bool backFlow = false;
        bool inverted = false;
        uint32_t bad = 0;
    };
    struct Ctx {
        bool lively = false;
        float fastDrag = 0.055f, whip = 0.0f, steady = 0.0f, fricRest = 0.0f, slideStep = 0.0f, toFroStep = 0.0f, calmStep = 0.0f, calmKeep = 1.0f;
        float h = 1.0f / 60.0f;
        int iters = 2;
        float dampDry = 1.0f, dampRise = 1.0f, verticalShare = 0.0f, waterDamp = 1.0f;
        V3 air{}, side{}, tieSide{}, tipMean{};
        float fanStrength = 0.0f, looseAir = 0.0f, flutter = 0.0f;
        float wl = 0.0f, windK = 0.0f, turb = 0.0f, wetCalmer = 0.0f, wetSag = 0.0f;
        float wetBrake = 0.f, wetBond = 0.f;
        float weatherShare = 0.0f, weatherGain = 1.0f;
        V3 airDir{};
        float pressure[kMaxNodes]{}, gustLag[kMaxNodes]{}, trail[4]{};
        float ownGust = kOwnGust, shake = 0.0f, shakeAmp = 0.0f, quickHz[4]{};
        float gustHz[4] = {0, 0, 0, 0}, gw[4] = {0, 0, 0, 0};
        float wick = 6.0f, wickTime = 8.0f;
        V3 kick{};
        float descent = 0.0f, flow = 0.0f, gravZ = 0.0f, floatZ = 0.0f, waterZ = -1e30f;
        float beta[kMaxNodes] = {}, beta0 = 0.0f;
        float cosMax = -1.0f, sinMax = 0.0f;
        float fric = 0.0f, wetStick = 0.0f, cohK = 0.0f, stretch = 0.03f, maxStep = 15.0f;
        const Col* cols = nullptr;
        PartnerFrame partner;
        size_t nCols = 0, nSleeves = 0;
        const std::vector<Plane>* planes = nullptr;
        float margin = 0.3f;
        float share = 0.0f, invN = 1.0f, lag = 0.0f;
        M34 dHead{}, dTorso{};
        bool carry = false;

        V3 tHead{}, tTorso{};
        float shareTurn = 0.0f;

        V3 rigidHead{}, rigidTorso{};

        V3 given(const V3& x, float arc, float deep, V3& rest, V3& turnRest) const {
            const float om = smooth01(arc / 12.0f);
            const V3 dh = dHead.point(x) - x, dt = dTorso.point(x) - x;
            const V3 full = (dh + (dt - dh) * om) * invN;
            const V3 slide = (tHead + (tTorso - tHead) * om) * invN;
            const V3 rigid = (rigidHead + (rigidTorso - rigidHead) * om) * invN;
            const float wk = 1.0f - kWaterHold * deep;
            const float sT = shareTurn + (share - shareTurn) * (1.0f - smooth01(arc / kTurnArc));
            const V3 feltSlide = slide - rigid;

            const float shareZ = verticalShare;
            const V3 mv = (rigid + V3{feltSlide.x * share, feltSlide.y * share, feltSlide.z * shareZ} + (full - slide) * sT) * wk;
            rest = full - mv;
            turnRest = (full - slide) * (1.0f - sT * wk);
            return mv;
        }
        float rootA = 1.0f;
        V3 axisP{}, axisD{0, 0, -1};
        V3 fwd{0, 1, 0};
        V3 chestP{}, across{}, chestUp{};
        float slopePush = kSlopePush;

        void offSlope(const V3& was, V3& x, const V3& n, float dep) const {
            const V3 r = was - chestP;
            const float a = dot(r, across), side = a < 0.0f ? -1.0f : 1.0f;
            const float s = dot(n, across) * side, up = dot(n, chestUp);
            const float in = std::min((dot(r, chestUp) - kSlopeFrom) / (kSlopeFull - kSlopeFrom),
                                      (a * side - kSlopeSide) / (kSlopeWide - kSlopeSide));
            if (!(s > 0.0f && s < kSlopeHi && up > 0.0f && in > 0.0f && dep < 2.0f * slopePush)) return;
            const float w = (1.0f - smooth01((s - kSlopeLo) / (kSlopeHi - kSlopeLo))) * std::min(1.0f, 4.0f * up) *
                            std::min(1.0f, in) * std::min(1.0f, 2.0f - dep / slopePush);
            x = was + (n - across * (side * s * w)) * (dep / (1.0f - s * s * w));
        }
        const TorsoShell* shell = nullptr;
        const TorsoShell::Frame* shFrame = nullptr;
        const HeadSDF* headSdf = nullptr;
        M34 worldToSdf{}, sdfToWorld{};
        float sdfScale = 1.0f;
        const Box* gear = nullptr;
        uint32_t nGear = 0;
        V3 headC, headUp;
        float shNeed = 0.0f;
        float easeStep = 0.0f;
        float shLeft = 0.0f;
        const Helm* helm = nullptr;
        bool guard = false;
        float guardAirX = 0.0f;
        M34 gIn{}, gOut{};
        float helmStep = 0.0f;
        float helmBack = 0.0f;

        V3 helmAt(const V3& x) const {
            return helm->in.point(helmBack > 0.0f ? x + (dHead.point(x) - x) * helmBack : x);
        }
    };

    bool ok = false, stepped = false, needDrape = true, built = false;
    uint32_t S = 0, P = 0, K = 0, Q = 0, N = 0, G = 0, seed = 0;
    M34 skinToHead{};
    float unit = 1.0f;
    bool hasUV = false;
    std::vector<float> fall;
    std::vector<uint8_t> grow;
    std::vector<Rib> rib;
    std::vector<float> uvC;
    std::vector<uint32_t> order;
    std::vector<uint32_t> byParent;

    std::vector<uint8_t> ctlK;
    std::vector<float> ctlT;
    std::vector<float> ctlF, ctlG;

    std::vector<uint8_t> ctlKw;
    std::vector<float> ctlTw;
    std::vector<float> ctlU;
    std::vector<float> tabWet;
    struct RingStep {
        V3 dry{};
        float winding = 0.f;
        float wetBend = 0.f, wetRoll = 0.f;
    };
    std::vector<RingStep> tabRing;
    struct SweepPoint {
        float across, lift, trim, taper;
        float cross, rise, stagger, narrow;
        float lockBend, lockOut, lockTrim, lockThin;
    };
    std::vector<SweepPoint> tabSweep;
    float cutBend = 0.f;
    float wetDs0 = 2.0f;
    std::vector<uint8_t> tabC;
    std::vector<float> tabW;
    std::vector<float> halfW;
    std::vector<float> arcQ;
    float gK[kMaxNodes] = {};
    float keyLen = -1.0f, keyEndZ = 0.0f, keyRagged = 0.0f, keyWidth = 0.0f, keySpread = 0.0f;
    float keyVar = -1.0f, keyTaper = -1.0f;
    uint32_t uvVer = 1;

    std::vector<V3> anc;
    std::vector<V3> inherited;
    float parentShare = 0.f;
    std::vector<V3> ancPrev;
    std::vector<uint8_t> rOK;
    std::vector<float> rWf;
    std::vector<float> rThin;
    std::vector<uint8_t> rShown;
    std::vector<int32_t> coverRib;
    std::vector<uint8_t> coverJa;

    std::vector<uint8_t> coverAlways;
    std::vector<int32_t> ownRib;
    std::vector<V3> went;
    std::vector<V3> x, xp, xs, nrm, cd;

    std::vector<V3> drawnNodes;
    bool drawHistory = false;
    float capeFlight = 0.0f;
    std::vector<V3> xq;
    std::vector<V3> stAt, stBy;
    std::vector<uint8_t> stN;
    enum : uint8_t { hitWorn = 1, hitMoving = 2, hitHand = 4 };
    std::vector<uint8_t> stHit;
    float stillT = 0.0f;
    std::vector<uint32_t> chainOrder;
    std::vector<float> wet, segL;
    std::vector<Chain> ch;
    std::vector<uint32_t> members;
    float lengthNow = 0.0f;
    float variationNow = 0.0f;
    M34 headPrev{}, torsoPrev{};
    V3 headVel{};

    BodyFeel feelH, feelT;
    TravelSmooth smH, smT;
    float feelSkip = 0.0f;
    double time = 0.0;
    float pendDt = 0.0f;
    float prevSubDt = 0.0f;
    int prevSteps = 1;
    int staleRun = 0;
    uint32_t frame = 0, kickSerial = 0;
    double colSig = 0.0;
    float waterPrev = -1e30f, wetPrev = 0.0f;
    HangParams pPrev{};
    bool pPrevSet = false;
    bool parallel = true;
    V3 bLo{}, bHi{};
    bool hasBounds = false;
    HangStats stats{};
    size_t nSleeves = 0;
    Col colsNow[kMaxCols];
    Col cols[kMaxCols];
    PartnerFrame evPartner;
    std::shared_ptr<const BedSurface> evBed;
    M34 evHead{};
    M34 evWayIn{};
    bool evWayOn = false;
    M34 evHeadIn{};
    bool evGuard = false;
    float evGuardAirX = 0.0f;
    float evAir = 0.0f, evWave = 0.0f;
    float evSweep = 0.f, evShape = 0.f;
    DryStyle dryStyle;
    float evFlyaways = 1.f;
    float evWaves = 1.f;
    V3 evDryOrigin{}, evDryAxis{};
    float evCollapse = 0.0f, evCurl = 0.0f, evMess = 0.0f, evCalmer = 0.0f;
    float evCurlIn = 0.0f, evGrease = 0.0f;
    float evWetGrip = 0.f, evWetThin = 0.f, evWetLock = 0.f;

    const TorsoShell* shell = nullptr;
    uint32_t shellId = 0;
    bool capeOn = false;
    uint32_t capeMove = 0;
    TorsoShell::Pose shPosePrev;
    bool shPrevOk = false;
    TorsoShell::Frame shFrame;
    float shEase = 1.0f;
    float capT = 0.0f, capOver = 0.0f;
    float shEaseT = 0.5f;
    std::vector<float> shHold;
    float shHoldMax = 0.0f;
    bool gearOnly = false;
    float evGearSlack = 0.0f;
    float evShNeed = 0.0f, evShSlack = 0.0f;
    V3 evHeadC, evHeadUp;
    bool evShRib = false;
    CapeLift lift;
    shoulder::Follow shoulders{};
    V3 neckOrigin{}, neckAxis{};
    float rimTravel[2]{}, rimWidth = 1.0f;
    mutable std::vector<uint8_t> rimLoad;
    float pushWorn(const TorsoShell::Frame& fr, V3& p, float need, float slack,
                   V3& n, uint8_t& hint, bool& close, bool* ledge = nullptr, float* height = nullptr, float up = 0.0f) const {
        if (!shoulders.on) return shell->push(fr, p, need, slack, n, hint, close, ledge, height, up);
        const V3 delta = shoulders.shift(p, need);
        V3 q = p - delta;
        const float depth = shell->push(fr, q, need, slack, n, hint, close, ledge, height, up);
        if (depth > 0.0f) p += n * depth;
        return depth;
    }
    float evEase = 0.0f;
    bool evEasing = false;
    M34 evCarry{};
    bool evReplay = false;
    float evHandDt = 0.0f;
    float evPress = 0.0f;
    float evPressDt = 0.0f;
    float evTop = 0.0f;
    mutable std::vector<float> rPress;
    mutable std::vector<V3> rBy;
    mutable std::vector<uint8_t> rTurn;
    mutable std::vector<V3> rLast;

    mutable std::vector<V3> rFree, rWay, rLate;
    mutable std::vector<uint8_t> rWayOk;
    mutable std::vector<uint8_t> rHasLast;
    M34 evBody{};
    float evHold = 0.0f;
    float evArm = 0.0f;
    Capsule colAt[kMaxCols]{};
    size_t armN = 0, colN = 0;
    mutable std::vector<V3> rPush;
    mutable std::vector<uint8_t> rPushed;

    mutable std::vector<float> rSeg, rSegU;
    mutable std::vector<uint8_t> rCut;
    std::vector<uint8_t> shHint;
    std::vector<uint8_t> nClose;

    Box boxNow[kMaxGearBoxes], boxPrev[kMaxGearBoxes];
    Box gear[kMaxGearBoxes];
    uint32_t nGear = 0, nGearPrev = 0;
    V3 gearHalf[kMaxGearBoxes];
    V3 gearAt[kMaxGearBoxes], gearRef[kMaxGearBoxes];
    V3 gearAx[kMaxGearBoxes][2];
    uint32_t gearSerial = 0;
    std::vector<uint8_t> gFace;

    std::shared_ptr<const HelmetShell> helm;
    Helm helmF;
    uint32_t helmSerial = 0;
    std::vector<uint8_t> hSide;
    std::vector<uint8_t> rSide;
    mutable std::vector<uint8_t> rHelm;

    bool fixHave = false;
    HangPose fixFrom;
    GearBox fixGearFrom[kMaxGearBoxes]{}, fixGearV[kMaxGearBoxes]{};
    uint32_t fixGearFromN = 0;
    bool fixedNow = false;
    V3 aheadH{}, aheadT{};
    bool aheadOn = false;
    bool solvedOn = false;
    M34 solvedHead{}, solvedTorso{}, solvedShape{};

    V3 outward(const V3& p, const Ctx& q) const {
        const V3 r = p - q.axisP;
        const V3 o = r - q.axisD * dot(r, q.axisD);
        return unitOr(o, V3{0.0f, -1.0f, 0.0f});
    }
    void rebuild(const HangParams& p);
    void wetChain(uint32_t c, const Ctx& q, float dt, float wetGlobal);
    void stepChain(uint32_t c, const Ctx& q, bool firstSub);
    void drape(Ctx q, float wetGlobal);

    bool evalRibbon(uint32_t r, V3* out, bool store = false, V3* curl = nullptr) const;
};

Hang::Hang() : d_(std::make_unique<Impl>()) {}
Hang::~Hang() = default;
const TorsoShell* Hang::shellInUse() const noexcept { return d_->shell; }

bool Hang::hairSupported(const StrandSim& sim, const M34& skinToHead, float* share, const HangMarks* marks) {
    if (share) *share = 0.0f;
    const Layout& L = sim.layout();
    const size_t S = L.strands, P = L.points;
    const auto& rc = sim.restCenters();
    const auto& rv = sim.restVerts();
    if (S == 0 || P < 4 || P > 64 || rc.size() < S * P || rv.size() < S * P * 2 || !finiteM(skinToHead)) return false;
    uint32_t nDrawn = 0, nFall = 0;
    Measure m;
    for (size_t s = 0; s < S; ++s) {
        measureStrand(&rc[s * P], &rv[s * P * 2], P, skinToHead, m, nullptr, &sim, uint32_t(s));
        applyMark(m, marks, s, S);
        if (!m.drawn) continue;
        ++nDrawn;
        if (m.margin >= 0.0f) ++nFall;
    }
    const float sh = nDrawn ? float(nFall) / float(nDrawn) : 0.0f;
    if (share) *share = sh;
    return enoughFalls(sh, nFall, marks, S);
}

namespace {
struct HangCand {
    uint32_t s; int jaMin, jaMax, jb; V3 b; float w; uint32_t cl; uint8_t must; uint8_t face; int sh;
    int jb0 = -1, jaMin0 = 0, jaMax0 = 0;
    V3 b0{};
};
struct HangNoRib { uint32_t s; int ja; V3 b; uint8_t kind, must; };
struct HangClassify {
    bool enough = false;
    int jb = 0, ja0 = 0;
    std::vector<Measure> meas;
    std::vector<float> fall;
    std::vector<uint8_t> grow;
    std::vector<uint8_t> hangs;
    std::vector<int> exitAt;
    std::vector<int8_t> finalJoinAt;
    std::vector<HangCand> cand;
    std::vector<HangNoRib> noRib;
    HangStats stats{};
};

void classifyForHang(const HangInit& in, const HangParams& p, bool stopIfUnsupported, HangClassify& out) {
    const StrandSim& sim = *in.sim;
    const Layout& L = sim.layout();
    const size_t S = L.strands, P = L.points;
    const auto& rc = sim.restCenters();
    const auto& rv = sim.restVerts();

    out.meas.assign(S, Measure{});
    auto& meas = out.meas;
    out.fall.assign(S, 0.0f);
    uint32_t nDrawn = 0, nFall = 0;
    for (size_t s = 0; s < S; ++s) {
        measureStrand(&rc[s * P], &rv[s * P * 2], P, in.skinToHead, meas[s], nullptr, &sim, uint32_t(s));
        applyMark(meas[s], in.marks, s, S);
        out.fall[s] = fallOf(meas[s]);
        nDrawn += meas[s].drawn;
        nFall += meas[s].drawn && meas[s].margin >= 0.0f;
    }
    out.stats.fallShare = nDrawn ? float(nFall) / float(nDrawn) : 0.0f;
    out.enough = enoughFalls(out.stats.fallShare, nFall, in.marks, S);
    if (stopIfUnsupported && !out.enough) return;

    const int jb = std::clamp(int(std::lround(p.joinEnd * float(P - 1))), 2, int(P) - 2);
    const int ja0 = std::clamp(int(std::lround(p.joinStart * float(P - 1))), 1, jb - 1);
    out.jb = jb;
    out.ja0 = ja0;
    auto physOf = [&](size_t s, int u) -> int { return sim.strandReversed(uint32_t(s)) ? (int(P) - 1 - u) : u; };
    auto widthAt = [&](size_t s, int u) -> float {
        const int j = physOf(s, u);
        if (sim.pointFragHidden(uint32_t(s), uint32_t(j))) return 0.0f;
        return len(rv[(s * P + size_t(j)) * 2 + 1] - rv[(s * P + size_t(j)) * 2]);
    };

    std::vector<int> joinAt, firstD(S, -1), lastD(S, -1);
    {
        std::vector<V3> Hh(S * P);
        for (size_t s = 0; s < S; ++s) {
            const bool rev = sim.strandReversed(uint32_t(s));
            for (size_t u = 0; u < P; ++u) {
                const size_t j = rev ? (P - 1 - u) : u;
                Hh[s * P + u] = in.skinToHead.point(rc[s * P + j]);
            }
        }
        for (size_t s = 0; s < S; ++s)
            if (meas[s].drawn) { firstD[s] = int(meas[s].first); lastD[s] = int(meas[s].last); }
        hangShape(Hh, S, P, firstD, lastD, out.exitAt, out.hangs);
        uint32_t nLong = 0, nHang = 0;
        for (size_t s = 0; s < S; ++s) {
            if (!meas[s].drawn || meas[s].len0 < kStubLength) { out.hangs[s] = 0; continue; }
            ++nLong;
            nHang += out.hangs[s];
        }
        out.stats.hanging = nHang;
        out.stats.tied = float(nHang) < kTiedShare * float(nLong);
        for (size_t s = 0; s < S; ++s)
            if (out.hangs[s] && out.stats.tied && !(Hh[s * P + size_t(out.exitAt[s])].y < kTiedFrontY)) out.hangs[s] = 0;

        const auto& pskin = sim.pointSkin();
        const uint32_t hb = sim.headBone();
        auto headW = [&](size_t s, int physJ) -> float {
            if (pskin.size() != S * P) return 1.0f;
            const PointSkin& sk = pskin[s * P + size_t(physJ)];
            float w = 0.0f;
            for (int k = 0; k < 4; ++k) if (sk.w[k] > 0.0f && sk.bone[k] == hb) w += sk.w[k];
            return w;
        };

        joinAt.assign(S, -1);
        for (size_t s = 0; s < S; ++s) {
            const bool forceGrow = markAt(in.marks, s, S) == 3;
            if ((!out.hangs[s] || out.exitAt[s] < 0) && !forceGrow) continue;
            if (!meas[s].drawn || lastD[s] <= firstD[s]) continue;
            int j = jb;
            bool found = false;
            for (; j < lastD[s]; ++j) {
                const V3 eIn = Hh[s * P + size_t(j)] - Hh[s * P + size_t(j) - 1];
                const V3 eOut = Hh[s * P + size_t(j) + 1] - Hh[s * P + size_t(j)];
                if (eIn.z <= -kJoinDown * len(eIn) && eOut.z <= -kJoinDown * len(eOut)) { found = true; break; }
            }
            joinAt[s] = (!out.hangs[s] && !found) ? jb : j;
            if (out.stats.tied && meas[s].len0 <= 8.0f && meas[s].root.y < -4.5f &&
                headW(s, physOf(s, lastD[s])) < 0.65f) {
                joinAt[s] = std::max(joinAt[s], std::max(firstD[s] + 1, lastD[s] - 1));
            }
        }
    }
    uint32_t nKept = 0, nJoinMoved = 0;
    out.cand.reserve(S);
    uint32_t nMarked = 0, nMarkedOut = 0, nFace = 0, nMarkedFace = 0, nStub = 0, nOut = 0, nFaceMoved = 0, nFaceCovered = 0;
    out.grow.assign(S, uint8_t(Hang::kGrowNotDrawn));
    out.finalJoinAt.assign(S, int8_t(-1));
    uint32_t nHidden = 0, nNothing = 0;
    for (size_t s = 0; s < S; ++s) {
        const Measure& m = meas[s];
        if (!m.drawn) {
            if (markAt(in.marks, s, S) != 2) {
                const V3 bh = in.skinToHead.point(rc[s * P + size_t(physOf(s, jb))]);
                if (finite(bh)) { out.noRib.push_back({uint32_t(s), ja0, bh, 1, 0}); ++nHidden; }
            }
            continue;
        }
        const unsigned mk = markAt(in.marks, s, S);
        const bool must = (mk == 1 || mk == 3);
        const bool forceGrow = (mk == 3);
        if (mk == 2) { out.grow[s] = Hang::kGrowNothing; ++nNothing; continue; }
        if (m.len0 < kStubLength) { out.grow[s] = Hang::kGrowStub; ++nStub; continue; }
        if (!out.hangs[s] && !forceGrow) { out.grow[s] = Hang::kGrowKept; ++nKept; continue; }
        nMarked += must;
        out.grow[s] = Hang::kGrowNoJoin;
        const int sh = joinAt[s] > 0 ? std::clamp(joinAt[s] - jb, 0, std::max(0, int(m.last) - jb)) : 0;
        nJoinMoved += sh > 0;
        const int jbM = jb + sh, ja0M = ja0 + sh;
        int jbS = jbM, jaMin = 0, jaMax = -1;
        bool ok = int(m.last) >= jbM;
        if (ok) {
            jaMin = std::max({int(m.first), ja0M - 1, 1, jbM - int(kMaxOver) + 1});
            jaMax = std::min(ja0M + 1, jbM - 1);
            ok = jaMin <= jaMax && widthAt(s, jbM) > 1e-6f && widthAt(s, jaMin) > 1e-6f && widthAt(s, jaMax) > 1e-6f;
        }
        if (!ok) {
            auto before = [&](int j) {
                for (int i = j - 1; i >= std::max(0, j - int(kMaxOver) + 1); --i)
                    if (widthAt(s, i) > 1e-6f) return i;
                return -1;
            };
            int a = -1, e = -1;
            for (int j = std::min(jbM, int(m.last)); j >= 1 && e < 0; --j)
                if (widthAt(s, j) > 1e-6f) { a = before(j); if (a >= 0) e = j; }
            for (int j = jbM + 1; j <= int(m.last) && e < 0; ++j)
                if (widthAt(s, j) > 1e-6f) { a = before(j); if (a >= 0) e = j; }
            if (e >= 0) { jbS = e; jaMin = jaMax = a; ok = true; }
        }
        if (!ok) {
            ++nOut;
            nMarkedOut += must;
            const V3 bo = in.skinToHead.point(rc[s * P + size_t(physOf(s, int(m.first)))]);
            if (finite(bo)) out.noRib.push_back({uint32_t(s), int(m.first) - 1, bo, 2, uint8_t(must)});
            continue;
        }
        V3 b = in.skinToHead.point(rc[s * P + size_t(physOf(s, jbS))]);
        if (!finite(b)) { ++nOut; nMarkedOut += must; continue; }
        const int jbWas = jbS, jaMinWas = jaMin, jaMaxWas = jaMax;
        const V3 bWas = b;
        if (!guardJoinOk(b)) {
            auto prevDrawn = [&](int j) {
                for (int i2 = j - 1; i2 >= std::max(0, j - int(kMaxOver) + 1); --i2)
                    if (widthAt(s, i2) > 1e-6f) return i2;
                return -1;
            };
            int e = -1, a = -1;
            V3 pe{};
            for (int pass = 0; pass < 2 && e < 0; ++pass)
                for (int j = jbS + 1; j <= int(m.last) && e < 0; ++j) {
                    if (!(widthAt(s, j) > 1e-6f)) continue;
                    const V3 pj = in.skinToHead.point(rc[s * P + size_t(physOf(s, j))]);
                    if (!finite(pj) || !guardJoinOk(pj) || !(std::fabs(pj.x) >= std::fabs(b.x))) continue;
                    if (pass == 0 && guardReq(pj) - std::fabs(pj.x) > 1.25f) continue;
                    const int i2 = prevDrawn(j);
                    if (i2 >= 0) { e = j; a = i2; pe = pj; }
                }
            for (int j = jbS - 1; j >= 1 && e < 0; --j) {
                if (!(widthAt(s, j) > 1e-6f)) continue;
                const V3 pj = in.skinToHead.point(rc[s * P + size_t(physOf(s, j))]);
                if (!finite(pj) || !guardJoinOk(pj)) continue;
                if (pj.y > kGuardY && pj.z >= kGuardZ && pj.z < kGuardTop && std::fabs(pj.x) < kGuardX - kGuardTravel) continue;
                const int i2 = prevDrawn(j);
                if (i2 >= 0) { e = j; a = i2; pe = pj; }
            }
            if (e < 0) {
                out.noRib.push_back({uint32_t(s), std::clamp(ja0M, jaMin, std::max(jaMin, jaMax)), b, 0, uint8_t(must)});
                ++nFaceCovered;
                out.grow[s] = Hang::kGrows;
                continue;
            }
            jbS = e;
            b = pe;
            jaMin = jaMax = a;
            ++nFaceMoved;
        }
        const bool face = guardReq(b) > std::fabs(b.x);
        nFace += face;
        nMarkedFace += face && must;
        out.grow[s] = Hang::kGrows;
        out.finalJoinAt[s] = int8_t(physOf(s, jbS));
        out.cand.push_back({uint32_t(s), jaMin, jaMax, jbS, b, 1.0f, 0, uint8_t(must), uint8_t(face), sh});
        if (jbS > jbWas) {
            HangCand& c = out.cand.back();
            c.jb0 = jbWas; c.jaMin0 = jaMinWas; c.jaMax0 = jaMaxWas; c.b0 = bWas;
        }
    }

    if (std::any_of(out.cand.begin(), out.cand.end(), [](const HangCand& c) { return c.jb0 >= 0; })) {
        auto over = [](const V3& h) { return h.y > kGuardY && h.z > kGuardLo && h.z < kGuardZ && std::fabs(h.x) < kGuardX - 0.5f; };
        struct Over { V3 p; uint32_t s; };
        std::vector<Over> drawn, near;
        std::vector<int> endAt(S, -1);
        for (size_t s = 0; s < S; ++s)
            if (meas[s].drawn && out.grow[s] != Hang::kGrows) endAt[s] = int(meas[s].last);
        for (const HangCand& c : out.cand) endAt[c.s] = c.jb;
        auto walk = [&](uint32_t s, int from, auto&& f) {
            for (int j = from; j < endAt[s]; ++j) {
                const V3 a = in.skinToHead.point(rc[s * P + size_t(physOf(s, j))]), b = in.skinToHead.point(rc[s * P + size_t(physOf(s, j + 1))]);
                if (!finite(a) || !finite(b)) continue;
                const int n = std::clamp(int(len(b - a) * (2.0f / kLoneGap)) + 1, 1, 32);
                for (int i = 0; i < n; ++i) {
                    const V3 p = a + (b - a) * ((float(i) + 0.5f) / float(n));
                    if (over(p)) f(p, len(b - a) / float(n));
                }
            }
        };
        for (uint32_t s = 0; s < uint32_t(S); ++s)
            if (endAt[s] > 0) walk(s, int(meas[s].first), [&](const V3& p, float) { drawn.push_back({p, s}); });
        std::erase_if(out.cand, [&](HangCand& c) {
            if (c.jb0 < 0) return false;
            float alone = 0.0f;
            const int from = std::max(c.jaMin0, int(meas[c.s].first));
            V3 lo{1e30f, 1e30f, 1e30f}, hi = lo * -1.0f;
            walk(c.s, from, [&](const V3& p, float) { lo = vmin(lo, p); hi = vmax(hi, p); });
            near.clear();
            for (const Over& o : drawn)
                if (o.s != c.s && o.p.x > lo.x - kLoneGap && o.p.x < hi.x + kLoneGap && o.p.y > lo.y - kLoneGap && o.p.y < hi.y + kLoneGap &&
                    o.p.z > lo.z - kLoneGap && o.p.z < hi.z + kLoneGap) near.push_back(o);
            walk(c.s, from, [&](const V3& p, float step) {
                uint32_t mates = 0, lastS = c.s;
                for (const Over& o : near) {
                    if (o.s == lastS) continue;
                    const V3 e = o.p - p;
                    if (dot(e, e) < kLoneGap * kLoneGap) { lastS = o.s; if (++mates >= kLoneMates) break; }
                }
                if (mates < kLoneMates) alone += step;
            });
            if (alone < kLoneLength) return false;
            --nFaceMoved;
            nFace -= c.face;
            nMarkedFace -= c.face && c.must;
            if (guardReq(c.b0) - std::fabs(c.b0.x) <= kGuardTravelLone) {
                c.jb = c.jb0; c.jaMin = c.jaMin0; c.jaMax = c.jaMax0; c.b = c.b0;
                c.face = 1;
                ++nFace;
                nMarkedFace += c.must;
                out.finalJoinAt[c.s] = int8_t(physOf(c.s, c.jb));
                return false;
            }
            out.noRib.push_back({c.s, std::clamp(ja0 + c.sh, c.jaMin0, std::max(c.jaMin0, c.jaMax0)), c.b0, 0, c.must});
            ++nFaceCovered;
            out.finalJoinAt[c.s] = -1;
            return true;
        });
    }

    if (out.cand.size() >= 8) {
        V3 centre{};
        for (const auto& c : out.cand) centre += c.b;
        centre *= 1.0f / float(out.cand.size());
        const bool rear = centre.y < -4.0f;
        const bool crown = centre.z > 10.5f && centre.y < 3.0f;
        if ((rear || crown) && std::fabs(centre.x) < 2.5f) {
            size_t near = 0;
            for (const auto& c : out.cand) {
                const V3 v = c.b - centre;
                near += std::fabs(v.x) < 3.35f && std::fabs(v.y) < 4.0f && std::fabs(v.z) < 5.0f;
            }
            out.stats.tailBundle = near * 100 >= out.cand.size() * 96;

            if (out.stats.tailBundle && sim.pointSkin().size() == S * P) {
                const auto& skins = sim.pointSkin();
                std::array<float, 256> support{};
                size_t mobile = 0, joined = 0;
                for (size_t s = 0; s < S; ++s) {
                    bool moves = false;
                    for (size_t j = 0; j < P && !moves; ++j) {
                        const auto& sk = skins[s * P + j];
                        float free = 0;
                        for (int a = 0; a < 4; ++a) if (sk.bone[a] != sim.headBone()) free += sk.w[a];
                        moves = free >= 0.25f;
                    }
                    mobile += moves;
                    joined += moves && out.finalJoinAt[s] >= 0;
                }
                for (const auto& c : out.cand) {
                    const auto& sk = skins[c.s * P + physOf(c.s, c.jb)];
                    for (int a = 0; a < 4; ++a)
                        if (sk.bone[a] != sim.headBone() && sk.bone[a] < support.size()) support[sk.bone[a]] += sk.w[a];
                }
                std::partial_sort(support.begin(), support.begin() + 4, support.end(), std::greater<float>());
                const float shared = support[0] + support[1] + support[2] + support[3];

                const bool terminal = rear && centre.z < 0.0f && joined >= 16 &&
                    support[0] + support[1] >= float(out.cand.size()) * 0.95f;
                out.stats.rigidTie = terminal ||
                    (joined >= 8 && joined * 2 >= mobile && shared >= float(out.cand.size()) * 0.25f);
            }
            out.stats.highTie = out.stats.tailBundle && crown && centre.y > -4.0f;

            if (out.stats.tailBundle && rear && out.stats.tied && sim.pointSkin().size() == S * P) {
                std::erase_if(out.cand, [&](const HangCand& c) {
                    if (c.must || c.b.z < centre.z + 5.0f || c.b.y < centre.y + 4.0f) return false;
                    const auto& sk = sim.pointSkin()[size_t(c.s) * P + physOf(c.s, c.jb)];
                    float head = 0.0f;
                    for (int i = 0; i < 4; ++i) if (sk.bone[i] == sim.headBone()) head += sk.w[i];
                    if (head < 0.95f) return false;
                    out.hangs[c.s] = 0;
                    out.grow[c.s] = Hang::kGrowKept;
                    out.finalJoinAt[c.s] = -1;
                    nJoinMoved -= c.sh > 0;
                    nFace -= c.face;
                    ++nKept;
                    return true;
                });
            }
        }
    }
    out.stats.marked = nMarked;
    out.stats.markedOut = nMarkedOut;
    out.stats.faceKept = 0;
    out.stats.faceLed = nFace;
    out.stats.markedFace = nMarkedFace;
    out.stats.stubs = nStub;
    out.stats.joinOut = nOut;
    out.stats.faceMoved = nFaceMoved;
    out.stats.faceCovered = nFaceCovered;
    out.stats.hiddenCovered = nHidden;
    out.stats.nothing = nNothing;
    out.stats.kept = nKept;
    out.stats.joinMoved = nJoinMoved;
}
}

bool Hang::evaluate(const HangInit& in, const HangParams& p, HangEval& out) {
    out = HangEval{};
    if (!in.sim) return false;
    const Layout& L = in.sim->layout();
    const size_t S = L.strands, P = L.points;
    const auto& rc = in.sim->restCenters();
    const auto& rv = in.sim->restVerts();
    if (S == 0 || P < 4 || P > 64 || rc.size() < S * P || rv.size() < S * P * 2 || !finiteM(in.skinToHead)) return false;
    HangClassify cl;
    classifyForHang(in, p, false, cl);
    out.tied = cl.stats.tied;
    out.tailBundle = cl.stats.tailBundle;
    out.hanging = cl.stats.hanging;
    out.kept = cl.stats.kept;
    out.stubs = cl.stats.stubs;
    out.nothing = cl.stats.nothing;
    out.candidates = uint32_t(cl.cand.size());
    out.growState = std::move(cl.grow);
    out.hangs = std::move(cl.hangs);
    out.exitAt.resize(S, int8_t(-1));
    for (size_t s = 0; s < S; ++s) {
        const int ex = cl.exitAt[s];
        out.exitAt[s] = ex >= 0 ? int8_t(in.sim->strandReversed(uint32_t(s)) ? (int(P) - 1 - ex) : ex) : int8_t(-1);
    }
    out.joinAt = std::move(cl.finalJoinAt);
    out.supported = cl.enough && cl.cand.size() >= 8;
    const uint32_t K = in.strands ? in.strands : 640u;
    if (out.supported) {
        out.partsNeeded = uint32_t(std::min<size_t>(std::clamp<uint32_t>(in.parts, 1u, 16u), (cl.cand.size() + K - 1) / K));
    } else {
        out.partsNeeded = 0;
        const uint8_t redState = (in.marks && in.marks->mode == 2) ? uint8_t(kGrowNothing) : uint8_t(kGrowKept);
        for (size_t s = 0; s < S; ++s) {
            if (out.growState[s] == kGrows || out.growState[s] == kGrowNoJoin) {
                out.growState[s] = redState;
                if (redState == kGrowNothing) ++out.nothing;
                else ++out.kept;
            }
        }
    }
    return true;
}

bool Hang::init(const HangInit& in, const HangParams& p, std::string& why) {
    d_ = std::make_unique<Impl>();
    Impl& d = *d_;
    if (!in.sim) { why = "no solver"; return false; }
    const StrandSim& sim = *in.sim;
    const Layout& L = sim.layout();
    const size_t S = L.strands, P = L.points;
    const auto& rc = sim.restCenters();
    const auto& rv = sim.restVerts();
    if (S == 0 || P < 4 || P > 64 || rc.size() < S * P || rv.size() < S * P * 2) { why = "the hair's strand layout does not fit"; return false; }
    if (in.strands == 0 || in.points < kMaxOver + 3 || in.points > kMaxQ) { why = "the extension layout does not fit"; return false; }
    if (!finiteM(in.skinToHead)) { why = "no head space"; return false; }
    d.S = uint32_t(S); d.P = uint32_t(P); d.K = in.strands; d.Q = in.points; d.seed = in.seed;
    d.N = uint32_t(std::clamp(p.points, 3, int(kMaxNodes)));
    d.skinToHead = in.skinToHead;
    d.unit = linScale(in.skinToHead);
    const uint32_t N = d.N, K = d.K, Q = d.Q;

    HangClassify cl;
    classifyForHang(in, p, true, cl);
    d.fall = std::move(cl.fall);
    d.stats = cl.stats;
    if (!cl.enough) { why = "nothing that falls"; return false; }
    const int jb = cl.jb, ja0 = cl.ja0;
    auto& meas = cl.meas;
    auto widthAt = [&](size_t s, int j) { return len(rv[(s * P + j) * 2 + 1] - rv[(s * P + j) * 2]); };
    d.grow = std::move(cl.grow);
    using Cand = HangCand;
    using NoRib = HangNoRib;
    auto& cand = cl.cand;
    auto& noRib = cl.noRib;
    if (cand.size() < 8) { why = "too few falling strands to hang from"; return false; }

    const uint32_t eff = uint32_t(std::min<size_t>(std::clamp<uint32_t>(in.parts, 1u, 16u), (cand.size() + K - 1) / K));
    d.stats.parts = eff;
    d.stats.candidates = uint32_t(cand.size());
    if (in.part >= eff) { why = HangInit::kPartNotNeeded; return false; }
    const bool multi = eff > 1;

    const uint32_t rs = (multi && in.part) ? uint32_t(mix64((uint64_t(in.seed) << 8) ^ uint64_t(in.part) ^ 0x9E3779B97F4A7C15ull) >> 32) : in.seed;
    d.seed = rs;

    const size_t nc = cand.size();
    size_t G0 = size_t(std::clamp(p.guides, 1, 512));
    G0 = std::min(G0, std::max<size_t>(1, nc / 3));
    std::vector<V3> cent(G0);
    {
        std::vector<float> best(nc, 1e30f);
        size_t pick = size_t(mix64(in.seed) % nc);
        for (size_t g = 0; g < G0; ++g) {
            cent[g] = cand[pick].b;
            float far = -1.0f;
            for (size_t i = 0; i < nc; ++i) {
                const V3 e = cand[i].b - cent[g];
                best[i] = std::min(best[i], dot(e, e));
                if (best[i] > far) { far = best[i]; pick = i; }
            }
        }
        std::vector<V3> sum(G0);
        std::vector<float> wsum(G0);
        for (int round = 0; round < 6; ++round) {
            std::fill(sum.begin(), sum.end(), V3{});
            std::fill(wsum.begin(), wsum.end(), 0.0f);
            for (size_t i = 0; i < nc; ++i) {
                float bd = 1e30f;
                uint32_t bg = 0;
                for (size_t g = 0; g < G0; ++g) {
                    const V3 e = cand[i].b - cent[g];
                    const float d2 = dot(e, e);
                    if (d2 < bd) { bd = d2; bg = uint32_t(g); }
                }
                cand[i].cl = bg;
                sum[bg] += cand[i].b * cand[i].w;
                wsum[bg] += cand[i].w;
            }
            for (size_t g = 0; g < G0; ++g) if (wsum[g] > 0.0f) cent[g] = sum[g] * (1.0f / wsum[g]);
        }
    }

    std::vector<uint32_t> ord(nc);
    std::iota(ord.begin(), ord.end(), 0u);
    std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return cand[a].cl < cand[b].cl; });
    double wTot = 0.0;
    for (const Cand& c : cand) wTot += c.w;
    d.rib.assign(K, Impl::Rib{});
    d.coverRib.assign(S, -1);
    d.coverJa.assign(S, 0);
    d.coverAlways.assign(S, 0);

    std::vector<std::pair<V3, uint32_t>> carriers;

    if (multi || nc > size_t(K)) {
        const size_t T = size_t(K) * eff;
        const float take = nc > T ? float(double(T) / double(nc)) : 1.0f;
        double acc = 0.0, next = nc > T ? double(rnd01(in.seed, 1, 0)) : 0.0;

        std::vector<uint32_t> tk;
        tk.reserve(std::min(nc, T));
        std::vector<int32_t> by(nc, -1);
        std::vector<uint32_t> passed;
        uint32_t curCl = 0xFFFFFFFFu;
        int32_t lastT = -1;
        for (size_t o = 0; o < nc; ++o) {
            const uint32_t i = ord[o];
            if (cand[i].cl != curCl) {
                for (const uint32_t pi : passed) by[pi] = lastT;
                passed.clear();
                curCl = cand[i].cl;
                lastT = -1;
            }
            acc += double(take);
            if (tk.size() >= T || !(acc > next)) { passed.push_back(i); continue; }
            next += 1.0;
            lastT = int32_t(tk.size());
            tk.push_back(i);
            for (const uint32_t pi : passed) by[pi] = lastT;
            passed.clear();
        }
        for (const uint32_t pi : passed) by[pi] = lastT;
        {
            std::vector<uint8_t> isTaken(nc, 0);
            for (const uint32_t i : tk) isTaken[i] = 1;
            for (size_t i = 0; i < nc; ++i) {
                if (isTaken[i] || by[i] >= 0 || tk.empty()) continue;
                float best = 1e30f;
                for (size_t t = 0; t < tk.size(); ++t) {
                    const V3 e = cand[tk[t]].b - cand[i].b;
                    const float d2 = dot(e, e);
                    if (d2 < best) { best = d2; by[i] = int32_t(t); }
                }
            }
        }
        carriers.reserve(tk.size());
        for (size_t t = 0; t < tk.size(); ++t) carriers.push_back({cand[tk[t]].b, uint32_t(t)});
        for (size_t t = in.part; t < tk.size(); t += eff) {
            const Cand& c = cand[tk[t]];
            const size_t k = t / eff;
            Impl::Rib& R = d.rib[k];
            R.parent = int32_t(c.s);
            const bool rev = sim.strandReversed(c.s);
            const int jit = int(rnd01(rs, 2, uint32_t(k)) * 3.0f) - 1;
            const int jaL = std::clamp(ja0 + c.sh + jit, c.jaMin, c.jaMax);
            const int jbL = c.jb;
            R.rev = rev ? 1 : 0;
            R.ja = uint8_t(rev ? (int(P) - 1 - jaL) : jaL);
            R.jb = uint8_t(rev ? (int(P) - 1 - jbL) : jbL);
            R.nO = uint8_t(jbL - jaL + 1);
            R.c0 = c.cl;
            R.must = c.must;
            R.face = c.face;
        }

        for (size_t i = 0; i < nc; ++i) {
            if (by[i] < 0 || size_t(by[i]) % eff != in.part) continue;
            const size_t k = size_t(by[i]) / eff;
            Impl::Rib& R = d.rib[k];
            d.coverRib[cand[i].s] = int32_t(k);
            const bool rev = sim.strandReversed(cand[i].s);
            const int jaL = std::clamp(ja0 + cand[i].sh, cand[i].jaMin, cand[i].jaMax);
            d.coverJa[cand[i].s] = uint8_t(rev ? (int(P) - 1 - jaL) : jaL);
            R.stand = uint16_t(std::min<uint32_t>(uint32_t(R.stand) + 1u, 65535u));
            R.cover = uint16_t(std::min<uint32_t>(uint32_t(R.cover) + cand[i].must, 65535u));
        }

        uint32_t nMine = 0;
        for (uint32_t k = 0; k < K; ++k) nMine += d.rib[k].parent >= 0;
        if (nMine < 8) { why = "too few falling strands to hang from"; return false; }
    } else {
        const double stepW = wTot / double(K);
        double acc = 0.0, at = stepW * double(rnd01(in.seed, 1, 0));
        size_t i = 0;
        uint32_t used = 0;
        for (uint32_t k = 0; k < K; ++k, at += stepW) {
            while (i + 1 < nc && acc + double(cand[ord[i]].w) <= at) { acc += double(cand[ord[i]].w); ++i; used = 0; }
            if (used >= 3) continue;
            const Cand& c = cand[ord[i]];
            Impl::Rib& R = d.rib[k];
            R.parent = int32_t(c.s);

            const bool rev = sim.strandReversed(c.s);
            const int jit = int(rnd01(in.seed, 2, c.s) * 3.0f) - 1;
            const int jaL = std::clamp(ja0 + c.sh + jit, c.jaMin, c.jaMax);
            const int jbL = c.jb;
            R.rev = rev ? 1 : 0;
            R.ja = uint8_t(rev ? (int(P) - 1 - jaL) : jaL);
            R.jb = uint8_t(rev ? (int(P) - 1 - jbL) : jbL);
            R.nO = uint8_t(jbL - jaL + 1);
            R.c0 = c.cl;
            R.must = c.must;
            R.face = c.face;
            carriers.push_back({c.b, k});
            ++used;
        }
    }

    for (const NoRib& nr : noRib) {
        float best = 1e30f;
        int64_t bt = -1;
        for (const auto& cr : carriers) {
            const V3 e = cr.first - nr.b;
            const float d2 = dot(e, e);
            if (d2 < best) { best = d2; bt = cr.second; }
        }
        if (bt < 0 || uint32_t(bt) % eff != in.part) continue;
        Impl::Rib& R = d.rib[uint32_t(bt) / eff];
        if (R.parent < 0) continue;
        d.coverRib[nr.s] = int32_t(uint32_t(bt) / eff);
        const bool rev = sim.strandReversed(nr.s);
        const int jaL = std::max(nr.ja, nr.kind == 2 ? 0 : 1);
        d.coverJa[nr.s] = uint8_t(rev ? (int(P) - 1 - jaL) : jaL);
        d.coverAlways[nr.s] = uint8_t(nr.kind == 1);
        if (nr.kind == 0) {
            R.stand = uint16_t(std::min<uint32_t>(uint32_t(R.stand) + 1u, 65535u));
            R.cover = uint16_t(std::min<uint32_t>(uint32_t(R.cover) + nr.must, 65535u));
        }
    }
    for (Impl::Rib& R : d.rib) R.wide = 1.0f + float(std::min<uint16_t>(std::max(R.cover, R.stand), 2));
    d.ownRib.assign(S, -1);
    for (uint32_t k = 0; k < K; ++k) {
        Impl::Rib& rib = d.rib[k];
        if (rib.parent < 0) continue;
        const auto parent = uint32_t(rib.parent);
        if (d.ownRib[parent] < 0) d.ownRib[parent] = int32_t(k);
        const size_t rows = rib.rev ? P - rib.ja : size_t(rib.ja) + 1;
        rib.losesStart = sim.shortFillRows(parent, rows) < rows;
    }
    {
        uint32_t nStood = 0;
        for (const int32_t c : d.coverRib) nStood += c >= 0;
        d.stats.stoodIn = nStood;
    }
    {
        std::vector<uint8_t> got(S, 0);
        uint32_t carry = 0, covered = 0;
        for (const Impl::Rib& R : d.rib) {
            if (R.parent < 0) continue;
            if (R.must && !got[size_t(R.parent)]) { got[size_t(R.parent)] = 1; ++carry; }
            covered += R.cover;
        }
        d.stats.markedCarry = carry;
        d.stats.markedCovered = covered;
    }

    std::vector<int32_t> remap(G0, -1);
    std::vector<V3> cpos;
    std::vector<uint32_t> ccount;
    for (uint32_t k = 0; k < K; ++k) {
        Impl::Rib& R = d.rib[k];
        if (R.parent < 0) continue;

        R.sweep.lockPhase = 6.2831853f * rnd01(in.seed, 37, R.c0);
        R.sweep.lockTurn = rnd01(in.seed, 38, R.c0);
        R.sweep.lockDepth = rnd01(in.seed, 39, R.c0);
        R.sweep.lockHem = rnd01(in.seed, 40, R.c0);
        if (remap[R.c0] < 0) { remap[R.c0] = int32_t(cpos.size()); cpos.push_back(V3{}); ccount.push_back(0); }
        R.c0 = uint32_t(remap[R.c0]);
        cpos[R.c0] += in.skinToHead.point(rc[size_t(R.parent) * P + R.jb]);
        ++ccount[R.c0];
    }
    const uint32_t G = uint32_t(cpos.size());
    if (G == 0) { why = "no parents"; return false; }
    for (uint32_t g = 0; g < G; ++g) cpos[g] *= 1.0f / float(ccount[g]);
    d.G = G;
    d.ch.assign(G, Impl::Chain{});

    {
        std::vector<uint32_t> start(G + 1, 0);
        for (const Impl::Rib& R : d.rib) if (R.parent >= 0) ++start[R.c0 + 1];
        for (uint32_t g = 0; g < G; ++g) start[g + 1] += start[g];
        d.members.assign(start[G], 0);
        std::vector<uint32_t> fill(start.begin(), start.end() - 1);
        for (uint32_t k = 0; k < K; ++k) if (d.rib[k].parent >= 0) d.members[fill[d.rib[k].c0]++] = k;
        for (uint32_t g = 0; g < G; ++g) { d.ch[g].m0 = start[g]; d.ch[g].m1 = start[g + 1]; }
    }

    {
        float hairFrontSide = 0.0f;
        {
            uint32_t nPos = 0, nNeg = 0, nSwPos = 0, nSwNeg = 0;
            for (const Cand& c : cand) {
                if (!(c.b.y > kGuardY)) continue;
                const float tx = meas[c.s].tip.x;
                const float dx = tx - meas[c.s].root.x;
                if (tx > 0.25f) ++nPos;
                else if (tx < -0.25f) ++nNeg;
                if (dx > 0.5f) ++nSwPos;
                else if (dx < -0.5f) ++nSwNeg;
            }
            const uint32_t nTot = nPos + nNeg, nSw = nSwPos + nSwNeg;
            if (nTot >= 30) {
                if (float(nPos) >= 0.85f * float(nTot) && (nSw == 0 || float(nSwPos) >= 0.70f * float(nSw))) hairFrontSide = 1.0f;
                else if (float(nNeg) >= 0.85f * float(nTot) && (nSw == 0 || float(nSwNeg) >= 0.70f * float(nSw))) hairFrontSide = -1.0f;
            }
        }

        float tieX = 0.0f;
        if (d.stats.tailBundle) {
            for (uint32_t g = 0; g < G; ++g) tieX += cpos[g].x;
            tieX /= float(G);
        }
        std::vector<std::pair<float, uint32_t>> rad(G);
        for (uint32_t g = 0; g < G; ++g) {
            Impl::Chain& C = d.ch[g];
            float bd[3] = {1e30f, 1e30f, 1e30f};
            for (uint32_t o = 0; o < G; ++o) {
                if (o == g) continue;
                const float dd = len(cpos[o] - cpos[g]);
                for (int a = 0; a < 3; ++a)
                    if (dd < bd[a]) {
                        for (int b = 2; b > a; --b) { bd[b] = bd[b - 1]; C.nb[b] = C.nb[b - 1]; }
                        bd[a] = dd;
                        C.nb[a] = o;
                        break;
                    }
            }
            C.nNb = uint8_t(std::min<uint32_t>(3, G - 1));
            for (int a = 0; a < 3; ++a) C.nbD[a] = bd[a];
            rad[g] = {std::hypot(cpos[g].x, cpos[g].y + 1.4f), g};
            C.rGroup = rnd01(rs, 3, g);
            C.rV = rnd01(in.seed, 21, g);
            V3 mRoot{}, mTip{};
            uint32_t nm = 0;
            for (uint32_t m = C.m0; m < C.m1; ++m) {
                const int32_t par = d.rib[d.members[m]].parent;
                if (par < 0) continue;
                mRoot += meas[size_t(par)].root;
                mTip += meas[size_t(par)].tip;
                ++nm;
            }
            if (nm > 0) {
                const float invM = 1.0f / float(nm);
                mRoot *= invM;
                mTip *= invM;
            }
            float side = cpos[g].x >= 0.0f ? 1.0f : -1.0f;
            if (nm > 0 && cpos[g].y > kGuardY && std::fabs(cpos[g].x) < kFaceX) {
                const float mSweepX = mTip.x - mRoot.x;
                const float mAfterX = mTip.x - cpos[g].x;
                if (mTip.x * side < -0.5f && mAfterX * side < -1.0f) {
                    side = -side;
                } else if (hairFrontSide != 0.0f && side != hairFrontSide && mSweepX * hairFrontSide >= -0.5f) {
                    side = hairFrontSide;
                }
            }
            if (d.stats.tailBundle) {
                const float x = cpos[g].x - tieX;
                C.fan = x / std::sqrt(2.25f + x * x) + 0.72f * (rnd01(in.seed, 32, g) - 0.5f);
            }
            C.gSide = side;
            C.sideSwap = (cpos[g].y > kGuardY) && (cpos[g].x * C.gSide < 0.0f);
            C.gRoot = guardRoot(cpos[g], C.gSide);
            C.gFront = C.gRoot.shift > 0.0f || C.gRoot.ramp;
            C.inverted = nm > 0 && (mTip.z - mRoot.z) > 1.0f;
            const bool crest = nm > 0 && cpos[g].z > 11.5f && std::fabs(cpos[g].x) < 3.5f && cpos[g].y < 4.0f && mRoot.y < 4.0f;
            C.backFlow = (cpos[g].y < kFrontY) || crest || d.stats.highTie;
            for (int a = 0; a < 4; ++a) {
                C.wavePh[a] = 6.2831853f * rnd01(rs, 4 + uint32_t(a), g);
                C.waveF[a] = 0.6f + 0.8f * rnd01(rs, 8 + uint32_t(a), g);
            }
        }
        std::sort(rad.begin(), rad.end());
        for (uint32_t i = 0; i < G; ++i) {
            Impl::Chain& C = d.ch[rad[i].second];
            C.layer = uint8_t(std::min<uint32_t>(2, i * 3 / G));
            C.clear = 0.15f + std::max(p.layerGap, 0.0f) * float(C.layer) + 0.15f * rnd01(rs, 12, rad[i].second);
        }
    }

    d.hasUV = in.uv != nullptr;
    if (d.hasUV) d.uvC.assign(size_t(K) * P * 2, 0.0f);

    std::vector<float> cardBox;
    uint32_t nCards = 0;
    if (d.hasUV && in.strandCard) {
        for (size_t s = 0; s < S; ++s) nCards = std::max<uint32_t>(nCards, uint32_t(in.strandCard[s]) + 1);
        cardBox.assign(size_t(nCards) * 4, 0.0f);
        for (uint32_t c = 0; c < nCards; ++c) { cardBox[c * 4] = cardBox[c * 4 + 1] = 1e30f; cardBox[c * 4 + 2] = cardBox[c * 4 + 3] = -1e30f; }
        for (size_t s = 0; s < S; ++s) {
            float* bx = &cardBox[size_t(in.strandCard[s]) * 4];
            for (size_t v = s * P * 2; v < (s + 1) * P * 2; ++v) {
                bx[0] = std::min(bx[0], in.uv[v * 2]); bx[1] = std::min(bx[1], in.uv[v * 2 + 1]);
                bx[2] = std::max(bx[2], in.uv[v * 2]); bx[3] = std::max(bx[3], in.uv[v * 2 + 1]);
            }
        }
    }

    std::vector<uint32_t> cardCand;
    if (d.hasUV && L.cardStrands > 0) {
        cardCand.reserve(cand.size());
        for (uint32_t i = 0; i < uint32_t(cand.size()); ++i)
            if (cand[i].s < L.cardStrands) cardCand.push_back(i);
    }
    float maxLen = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        Impl::Rib& R = d.rib[k];
        if (R.parent < 0) continue;
        const size_t s = size_t(R.parent);
        const Measure& m = meas[s];
        const bool rev = R.rev != 0;
        const int jaL = rev ? (int(P) - 1 - int(R.ja)) : int(R.ja);
        const int jbL = rev ? (int(P) - 1 - int(R.jb)) : int(R.jb);
        V3 H[64];
        for (size_t u = 0; u < P; ++u) H[u] = in.skinToHead.point(rc[s * P + (rev ? (P - 1 - u) : u)]);

        const V3 b = H[jbL];
        R.gRoot = guardRoot(b, d.ch[R.c0].gSide);
        float d0 = len(b - cpos[R.c0]), d1 = 1e30f;
        R.c1 = R.c0;
        for (uint32_t g = 0; g < G; ++g) {
            if (g == R.c0) continue;
            const float dd = len(b - cpos[g]);
            if (dd < d1) { d1 = dd; R.c1 = g; }
        }
        if (R.c1 == R.c0) { R.w0 = 1.0f; R.w1 = 0.0f; }
        else { R.w0 = (d0 + d1) > 1e-6f ? d1 / (d0 + d1) : 1.0f; R.w1 = 1.0f - R.w0; }
        {
            const float dc = len(cpos[R.c1] - cpos[R.c0]);
            const float s0 = 1.5f * dc + 1.0f, s1 = 3.0f * dc + 2.5f;
            R.part0 = s0 * s0;
            R.partK = 1.0f / (s1 * s1 - s0 * s0);
        }
        R.rank = std::fmod(float(k) * 0.61803399f + rnd01(rs, 13, 0), 1.0f);
        R.rS = rnd01(rs, 14, k);
        R.rV = rnd01(in.seed, 20, uint32_t(R.parent));
        float a = 0.0f;
        for (int i = 0; i < R.nO; ++i) {
            if (i) a += len(H[jaL + i] - H[jaL + i - 1]);
            R.over[i] = a;
        }
        R.lenOver = a;
        R.lenBase = 0.0f;
        R.endPoint = uint8_t(rev ? P - 1 - m.last : m.last);
        for (size_t j = size_t(jbL) + 1; j <= m.last; ++j) R.lenBase += len(H[j] - H[j - 1]);
        if (!d.stats.tailBundle && m.last > size_t(jbL) && !d.ch[R.c0].inverted)
            R.sweep.measure(H + jbL, m.last - size_t(jbL), R.lenBase);
        R.Lp = std::max(m.lenAll, 1e-3f);
        R.tipZ = m.tip.z;
        R.fall = 1.0f;
        R.halfA = 0.5f * widthAt(s, R.ja) * d.unit;
        R.patch = sim.strandPatch(uint32_t(s));
        R.lock = sim.wetLock(s);
        {
            R.uJ = P > 1 ? float(jbL) / float(P - 1) : 1.0f;
            R.uJ14 = std::pow(R.uJ, 1.4f);
            const StrandSim::WetJoin wj = sim.wetJoin(uint32_t(s), R.jb);
            R.wetOk = wj.ok && finite(wj.toWisp) && finite(wj.curlA) && finite(wj.curlB) && finite(wj.mess) && wj.curlLen > 0.5f;
            R.wc0 = R.c0;
            R.wc1 = R.c1;
            R.ww1 = R.w1;
            R.wPart0 = R.part0;
            R.wPartK = R.partK;
            if (R.wetOk) {
                R.toWisp = lin(in.skinToHead, wj.toWisp);
                R.cA = lin(in.skinToHead, wj.curlA);
                R.cB = lin(in.skinToHead, wj.curlB);
                R.mess = lin(in.skinToHead, wj.mess);
                R.cLen = wj.curlLen;
                R.ring = wj.ring;
                R.outerWisp = smooth01((-std::sin(wj.curlPh) - .46f) / .49f);
                R.cPh = 6.2831853f * wj.rootDist / wj.curlLen + wj.curlPh;
                R.cRJ = wj.curlRMax;
                const V3 wp = b + R.toWisp;

                constexpr float pitch = 6.2831853f / 26.f;
                const float angle = std::atan2(wp.x, 1.4f - wp.y);
                const float sector = pitch * std::round(angle / pitch);
                const float axis = sector + .042f * std::sin(7.f * sector + .55f);
                R.wetSide = {std::cos(axis), std::sin(axis), 0.f};
                R.wetSkew = .72f * std::sin(3.f * sector + .74f) + .28f * std::sin(9.f * sector + 1.72f);
                R.wetHem = .5f + .5f * std::sin(7.f * sector - .93f);
                R.wetPhase = 3.f * sector + .37f * std::sin(8.f * sector + .68f);
                R.wetCrown = smooth01((b.z + 1.2f) / 4.f);
                float e0 = 1e30f, e1 = 1e30f;
                for (uint32_t g = 0; g < G; ++g) {
                    const float dd = len(wp - cpos[g]);
                    if (dd < e0) { e1 = e0; R.wc1 = R.wc0; e0 = dd; R.wc0 = g; }
                    else if (dd < e1) { e1 = dd; R.wc1 = g; }
                }
                if (G < 2 || R.wc1 == R.wc0) { R.wc1 = R.wc0; R.ww1 = 0.0f; }
                else R.ww1 = (e0 + e1) > 1e-6f ? e0 / (e0 + e1) : 0.0f;
                const float dc = len(cpos[R.wc1] - cpos[R.wc0]);
                const float s0 = 1.5f * dc + 1.0f, s1 = 3.0f * dc + 2.5f;
                R.wPart0 = s0 * s0;
                R.wPartK = 1.0f / (s1 * s1 - s0 * s0);
            }
        }
        R.lay = std::max(p.layerGap, 0.0f) * 0.6f * rnd01(rs, 15, k);
        R.wPh = 6.2831853f * rnd01(rs, 16, k);
        R.uvHi = kUvHi + kUvJitter * (2.0f * rnd01(rs, 20, k) - 1.0f);
        R.uvLo = kUvLo + 0.5f * kUvJitter * (2.0f * rnd01(rs, 21, k) - 1.0f);
        R.wF = 0.7f + 0.6f * rnd01(rs, 17, k);
        const size_t ib = s * P + R.jb;
        R.side0 = unitOr(lin(in.skinToHead, rv[ib * 2 + 1] - rc[ib]), V3{1, 0, 0});
        {
            const float ang = 6.2831853f * rnd01(rs, 18, k);
            const float mag = 0.15f + 0.3f * rnd01(rs, 19, k);
            R.own = V3{std::cos(ang) * mag, std::sin(ang) * mag, 0.0f};
        }
        const float gain = R.fall * std::max(0.0f, R.tipZ - p.endZ) * 1.08f;
        maxLen = std::max(maxLen, R.lenBase + gain);
        if (d.hasUV) {
            size_t sT = s;
            if (s >= L.cardStrands && L.cardStrands > 0) {
                float best = 1e30f;
                for (const uint32_t i : cardCand) {
                    const Cand& c = cand[i];
                    const V3 e = c.b - b;
                    const float d2 = dot(e, e);
                    if (d2 < best) { best = d2; sT = c.s; }
                }
                if (sT != s) R.Lp = std::max(meas[sT].lenAll, 1e-3f);
            }
            float* uc = &d.uvC[(size_t(k) * P) * 2];
            float ex = 0.0f, ey = 0.0f;
            float dens[64];
            size_t nd = 0;
            float bx[4] = {1e30f, 1e30f, -1e30f, -1e30f};
            const bool revT = sim.strandReversed(uint32_t(sT));
            for (size_t j = 0; j < P; ++j) {
                const size_t jp = revT ? (P - 1 - j) : j;
                const float* u0 = &in.uv[((sT * P + jp) * 2) * 2];
                const float* u1 = u0 + 2;
                uc[j * 2] = 0.5f * (u0[0] + u1[0]);
                uc[j * 2 + 1] = 0.5f * (u0[1] + u1[1]);
                const float hx = 0.5f * (u1[0] - u0[0]), hy = 0.5f * (u1[1] - u0[1]);
                const float hw = 0.5f * widthAt(sT, int(jp)) * d.unit;
                if (hw > 0.004f) { ex += hx; ey += hy; dens[nd++] = std::sqrt(hx * hx + hy * hy) / hw; }
                for (int e = 0; e < 2; ++e) {
                    const float* q = e ? u1 : u0;
                    bx[0] = std::min(bx[0], q[0]); bx[1] = std::min(bx[1], q[1]);
                    bx[2] = std::max(bx[2], q[0]); bx[3] = std::max(bx[3], q[1]);
                }
            }
            const float el = std::sqrt(ex * ex + ey * ey);
            if (el > 1e-9f) { R.uvDir[0] = ex / el; R.uvDir[1] = ey / el; }
            if (nd) { std::nth_element(dens, dens + nd / 2, dens + nd); R.uvDens = dens[nd / 2]; }
            const float* box = (in.strandCard && nCards) ? &cardBox[size_t(in.strandCard[sT]) * 4] : bx;
            for (int e = 0; e < 4; ++e) R.uvBox[e] = box[e];
        }
    }
    if (!d.stats.tailBundle) {
        float bend = 0.f;
        uint32_t count = 0;
        for (const auto& R : d.rib) {
            if (dot(R.sweep.side, R.sweep.side) < .5f) continue;
            bend += R.sweep.wave;
            ++count;
        }

        if (count) d.cutBend = smooth01((bend / float(count) - .035f) / .45f);
    }
    d.stats.chains = G;
    d.stats.ribbons = uint32_t(d.members.size());
    d.stats.maxLength = maxLen;

    {
        const float den = std::pow(kChainRatio, float(N - 1)) - 1.0f;
        for (uint32_t k = 0; k < N; ++k) d.gK[k] = (std::pow(kChainRatio, float(k)) - 1.0f) / den;
        d.gK[N - 1] = 1.0f;
    }
    d.order.resize(K);
    std::iota(d.order.begin(), d.order.end(), 0u);
    d.byParent = d.order;
    std::sort(d.byParent.begin(), d.byParent.end(), [&](uint32_t a, uint32_t c) {
        return d.rib[a].parent != d.rib[c].parent ? d.rib[a].parent < d.rib[c].parent : a < c;
    });
    d.ctlK.assign(size_t(K) * (N - 1) * 2, 0);
    d.ctlT.assign(size_t(K) * (N - 1) * 2, 0.0f);
    d.ctlF.assign(size_t(K) * (N - 1), 0.0f);
    d.ctlG.assign(size_t(K) * (N - 1), 0.0f);
    d.ctlKw.assign(size_t(K) * (N - 1) * 2, 0);
    d.ctlTw.assign(size_t(K) * (N - 1) * 2, 0.0f);
    d.ctlU.assign(size_t(K) * (N - 1), 1.0f);
    d.tabWet.assign(size_t(K) * Q * 4, 0.0f);
    if (!d.stats.tailBundle) d.tabSweep.resize(size_t(K) * Q);
    d.tabC.assign(size_t(K) * Q * 4, 0);
    d.tabW.assign(size_t(K) * Q * 4, 0.0f);
    d.halfW.assign(size_t(K) * Q, 0.0f);
    d.arcQ.assign(size_t(K) * Q, 0.0f);
    d.rLast.assign(size_t(K) * Q, V3{});
    d.rPress.assign(K, 0.0f);
    d.rBy.assign(size_t(K) * Q, V3{});
    d.rTurn.assign(size_t(K) * Q, uint8_t(0));
    d.rHasLast.assign(K, 0);
    d.rFree.assign(size_t(K) * Q, V3{});
    d.rWay.assign(size_t(K) * Q, V3{});
    d.rLate.assign(size_t(K) * Q, V3{});
    d.rWayOk.assign(K, 0);
    d.rimLoad.assign(size_t(K) * Q, 0);
    d.rPush.assign(size_t(K) * Q, V3{});
    d.rPushed.assign(K, 0);
    d.rSeg.assign(K, 0.0f);
    d.rSegU.assign(K, 0.0f);
    d.rCut.assign(K, 0);
    d.anc.assign(size_t(K) * kMaxOver, V3{});
    d.ancPrev.assign(K, V3{});
    d.rOK.assign(K, 0);
    d.rWf.assign(K, 0.0f);
    d.rThin.assign(K, 1.0f);
    d.rShown.assign(K, 0);
    d.x.assign(size_t(G) * N, V3{});
    d.drawnNodes.assign(size_t(G) * N, V3{});
    d.drawHistory = false;
    d.fanRelease = 0.0f;
    d.xp = d.x; d.xs = d.x; d.cd = d.x; d.xq = d.x; d.stAt = d.x; d.stBy = d.x;
    d.stN.assign(d.x.size(), 0);
    d.stHit = d.stN;
    d.stillT = 0.0f;
    d.shHint.assign(d.x.size(), 3);
    d.nClose.assign(d.x.size(), 1);
    d.shHold.assign(d.x.size(), 0.0f);
    d.gFace.assign(d.x.size() * kMaxGearBoxes, 0);
    d.hSide.assign(d.x.size(), 0);
    d.rHelm.assign(size_t(K) * 3, 0);
    d.rSide.assign(K, 0);
    d.chainOrder.resize(G);
    std::iota(d.chainOrder.begin(), d.chainOrder.end(), 0u);
    d.nrm.assign(size_t(G) * N, V3{0, -1, 0});
    d.wet.assign(size_t(G) * N, 0.0f);
    d.went.assign(size_t(G) * N, V3{});
    d.segL.assign(size_t(G) * N, 0.0f);
    d.lengthNow = clamp01(p.length);
    d.variationNow = clamp01(std::isfinite(p.variation) ? p.variation : 0.0f);
    d.rebuild(p);
    d.changed();
    d.ok = true;
    return true;
}

void Hang::Impl::rebuild(const HangParams& p) {
    const float len01 = clamp01(lengthNow);
    const float ragK = std::clamp(p.ragged / 1.5f, 0.0f, 2.0f);
    const float wEnd = 0.5f * std::max(p.width, 0.0f);
    const float taperK = clamp01(std::isfinite(p.taper) ? p.taper : 0.0f);
    const float spread = clamp01(p.spread);
    const float var01 = clamp01(variationNow);
    for (Chain& C : ch) C.L = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        Rib& R = rib[k];
        if (R.parent < 0) continue;

        const float ragged = 1.0f - ragK * (0.08f * R.rS * R.rS + 0.04f * ch[R.c0].rGroup);

        const float vr = 0.6f * R.rV * std::sqrt(R.rV) + 0.4f * ch[R.c0].rV;

        const float added = len01 * R.fall * std::max(0.0f, R.tipZ - p.endZ) * 1.08f * (1.0f - 0.85f * var01 * clamp01(vr));
        R.L = std::max(0.0f, (R.lenBase + added) * ragged);
        R.Ltot = R.lenOver + R.L;
        ch[R.c0].L = std::max(ch[R.c0].L, R.L);
        ch[R.c1].L = std::max(ch[R.c1].L, R.L);
    }
    {
        float lRef = 0.5f;
        for (uint32_t k = 0; k < K; ++k) if (rib[k].parent >= 0) lRef = std::max(lRef, rib[k].L);
        float sum = 0.0f;
        for (uint32_t i = 0; i < (Q > 3 ? Q - 2 : 1); ++i) sum += drawStep(i);
        wetDs0 = std::max(lRef / sum, 0.05f);
    }
    for (uint32_t c = 0; c < G; ++c) {
        Chain& C = ch[c];
        C.L = std::max(C.L, 0.5f);
        for (uint32_t k = 1; k < N; ++k) segL[size_t(c) * N + k] = C.L * (gK[k] - gK[k - 1]);
        segL[size_t(c) * N] = 0.0f;
    }
    for (uint32_t k = 0; k < K; ++k) {
        Rib& R = rib[k];
        if (R.parent < 0) continue;
        const uint32_t nO = R.nO, nC = nO + N - 1;

        float ca[kMaxCtl];
        for (uint32_t i = 0; i < nO; ++i) ca[i] = R.over[i];
        for (uint32_t m = 1; m < N; ++m) {
            const float u = R.L * gK[m];
            ca[nO - 1 + m] = R.lenOver + u;
            const size_t ci = size_t(k) * (N - 1) + (m - 1);
            const float e = std::exp(-u / 3.0f);
            ctlF[ci] = spread + (1.0f - spread) * e;
            ctlG[ci] = 1.0f - e;
            for (int slot = 0; slot < 2; ++slot) {
                const Chain& C = ch[slot ? R.c1 : R.c0];
                const float rho = std::min(u / C.L, 1.0f);
                uint32_t seg = 0;
                while (seg + 2 < N && gK[seg + 1] < rho) ++seg;
                const float span = gK[seg + 1] - gK[seg];
                ctlK[ci * 2 + slot] = uint8_t(seg);
                ctlT[ci * 2 + slot] = span > 1e-9f ? clamp01((rho - gK[seg]) / span) : 0.0f;
            }
            for (int slot = 0; slot < 2; ++slot) {
                const Chain& C = ch[slot ? R.wc1 : R.wc0];
                const float rho = std::min(u / C.L, 1.0f);
                uint32_t seg = 0;
                while (seg + 2 < N && gK[seg + 1] < rho) ++seg;
                const float span = gK[seg + 1] - gK[seg];
                ctlKw[ci * 2 + slot] = uint8_t(seg);
                ctlTw[ci * 2 + slot] = span > 1e-9f ? clamp01((rho - gK[seg]) / span) : 0.0f;
            }
            ctlU[ci] = std::pow(R.uJ + (1.0f - R.uJ) * gK[m], 1.4f);
        }

        const uint32_t nFree = Q - nO;
        float reach[kMaxQ];
        float dden = 0.0f;
        for (uint32_t i = 0; i < nFree; ++i) reach[i] = dden += drawStep(i);
        const float sTip0 = R.lenOver + R.lenBase;

        const DrySweep& sw = R.sweep;
        const float group = ch[R.c0].rV;
        const float stepMax = R.L * drawStep(nFree - 1) / dden;
        const float tangentEnd = R.L * reach[0] / dden;
        const float period = std::max(23.5f, 4.25f * stepMax);
        const float rate = 6.2831853f / period;
        const float phase = sw.phase + .23f * (group - .5f) + .13f * (R.rV - .5f);
        const float carry = std::clamp(-4.f * (sw.arch + sw.skew) / (std::max(1.f, R.lenBase) * rate), -.87f, .87f);
        const float energy = .80f * cutBend + .20f * sw.wave;
        const float depth = (.19f + 1.58f * energy) * (.83f + .31f * sw.layer + .08f * R.rV);
        const float growth = clamp01((R.L - R.lenBase) / std::max(.1f, R.L));
        const float trim = growth * (.035f + .215f * sw.hem + .035f * R.rV) * (.55f + .45f * energy);
        const float taper = .50f + .26f * sw.layer + .12f * sw.hem;

        const float offset = 6.2831853f * R.lock.winding + .48f * (R.rV - .5f);
        const float crossAt = .24f + .23f * R.lock.winding;
        const float bendRate = 4.45f + 2.02f * sw.layer + .32f * R.rV;
        const float endBias = std::sin(offset + 2.1f * sw.hem);
        const float lockRate = 4.55f + 2.61f * sw.lockTurn;
        const float lockSize = (.98f + 1.38f * sw.lockDepth) * smooth01((R.L - R.lenBase) / 20.f);
        const float tier = .012f + .29f * sw.lockHem * sw.lockHem + .033f * R.rV;
        for (uint32_t i = 0; i < Q; ++i) {
            uint8_t* tc = &tabC[(size_t(k) * Q + i) * 4];
            float* tw = &tabW[(size_t(k) * Q + i) * 4];
            float s;
            if (i < nO) {
                s = ca[i];
                tc[0] = tc[1] = tc[2] = tc[3] = uint8_t(i);
                tw[0] = 1.0f; tw[1] = tw[2] = tw[3] = 0.0f;
            } else {
                const float fr = reach[i - nO] / dden;
                s = R.lenOver + R.L * (i + 1 == Q ? 1.0f : fr);
                uint32_t j = nO - 1;
                while (j + 2 < nC && ca[j + 1] < s) ++j;
                const float t1 = ca[j], t2 = std::max(ca[j + 1], t1 + 1e-5f);
                const float t0 = j > 0 ? std::min(ca[j - 1], t1 - 1e-5f) : t1 - (t2 - t1);
                const float t3 = j + 2 < nC ? std::max(ca[j + 2], t2 + 1e-5f) : t2 + (t2 - t1);
                tc[0] = uint8_t(j > 0 ? j - 1 : j); tc[1] = uint8_t(j); tc[2] = uint8_t(j + 1);
                tc[3] = uint8_t(j + 2 < nC ? j + 2 : j + 1);
                splineWeights(t0, t1, t2, t3, std::clamp(s, t1, t2), tw);
            }
            arcQ[size_t(k) * Q + i] = s;
            if (!tabSweep.empty() && i >= nO && R.lenBase > 1.f) {
                const float u = s - R.lenOver, t = clamp01(u / R.lenBase);
                const float tail = std::max(0.f, s - sTip0);
                const float f = clamp01(u / std::max(.01f, R.L));
                const float rise = smooth01((u - tangentEnd) / 5.f) *
                    (R.face ? .35f + .65f * smooth01((u - 5.f) / 9.f) : 1.f);
                const float cut = 4.f * t * (1.f - t) * (sw.arch + sw.skew * (2.f * t - 1.f));
                const float follow = carry * std::sin(rate * tail) * (1.f - .78f * smooth01(tail / period));
                const float height = u - .82f * sw.joinZ;
                const float wave = phase + rate * height * (1.07f - .18f * f);
                const float amp = depth * smooth01((u - 1.f) / 10.f) * (.79f + .31f * f);
                const float x = cut + follow + amp * std::sin(wave);
                const float roll = .5f + .5f * std::cos(wave + .64f * sw.layer);
                const float lift = amp * (.07f + 1.14f * roll * roll);

                const float rows = float(i - nO);
                const float shorten = rows * trim * smooth01(f / .79f);
                const float tip = taper * smooth01((f - .49f + .12f * sw.hem) / .60f);
                const float free = rise * smooth01((u - 3.f) / 8.f);
                const float over = smooth01((f - crossAt + .25f) / .34f) * (1.f - smooth01((f - crossAt - .16f) / .42f));
                const float end = smooth01((f - .50f - .09f * endBias) / .48f);
                const float across = std::sin(offset + bendRate * f) * (1.25f + .81f * over) + endBias * end;
                const float out = .54f + .94f * over + .42f * R.rV * end;
                const float stagger = std::max(-.70f * shorten, rows * growth * .077f * endBias * end);

                const float body = free * smooth01((u - 1.f) / 13.f);
                const float curve = sw.lockPhase + lockRate * f * (1.13f - .13f * f);
                const float turn = std::sin(curve);
                const float crest = .5f + .5f * std::cos(curve + .65f);
                const float sweep = lockSize * body * (turn + .68f * (sw.lockTurn - .5f) * end);
                const float relief = lockSize * body * (.11f + .59f * crest * crest);

                const float cutRows = rows * growth * tier * smooth01(rows / (.83f * float(nFree - 1)));
                const float fine = body * (.13f + .20f * sw.lockDepth + .18f * end);
                tabSweep[size_t(k) * Q + i] = {rise * std::clamp(x, -2.38f, 2.38f),
                    rise * lift, shorten, tip,
                    free * (across - .31f * x), free * (out - .45f * lift), stagger,
                    free * (.14f + .14f * over + .55f * end), sweep, relief, cutRows, fine};
            }
            {
                float* tw3 = &tabWet[(size_t(k) * Q + i) * 4];
                tw3[0] = tw3[1] = tw3[2] = tw3[3] = 0.0f;
                if (i >= nO && R.wetOk && R.L > 1e-4f) {
                    const float v = s - R.lenOver;
                    const float gr = kDrawRatio - 1.0f;
                    const float vs = std::max(0.0f, (R.cLen / kWetWavePts - wetDs0) / gr);
                    float turns = std::min(v, vs) / R.cLen;
                    if (v > vs) turns += std::log((wetDs0 + gr * v) / (wetDs0 + gr * vs)) / (kWetWavePts * gr);
                    const float ph = R.cPh + 6.2831853f * turns;
                    const float U = R.uJ + (1.0f - R.uJ) * clamp01(v / R.L);

                    const float lam = v > vs ? kWetWavePts * (wetDs0 + gr * v) : R.cLen;
                    const float grow = smooth01(v / std::max(lam, 1e-3f));
                    const float a = R.patch * (U + kWetWaveAmp * lam * grow);

                    tw3[0] = a * std::cos(ph);
                    tw3[1] = a * std::sin(ph);
                    tw3[2] = R.patch * (U * std::sqrt(U) - R.uJ * std::sqrt(R.uJ));
                    tw3[3] = hs::wet::CurlRadiusMax(wetDs0 + gr * v, lam);
                    if (!tabRing.empty() && R.ring.radius > 0.f) {
                        const auto& ring = R.ring;
                        const float spacing = 3.86f + .066f * ring.pitch;
                        const float flat = std::max(0.f, (ring.pitch / spacing - wetDs0) / gr);
                        float count = std::min(v, flat) / ring.pitch;
                        if (v > flat) count += std::log((wetDs0 + gr * v) / (wetDs0 + gr * flat)) / (spacing * gr);
                        const float start = ring.angle(R.uJ);
                        const float theta = start + ring.spin * 6.2831853f * count;
                        const float envelope = ring.envelope(R.uJ + (1.f - R.uJ) * smooth01(v / 9.f));
                        const float flare = smooth01(v / 13.f);
                        const float radius = ring.radius * envelope * (.94f + .51f * flare);
                        const float retained = ring.radius * ring.envelope(R.uJ) * (1.f - smooth01(v / 7.f));
                        const float ease = smooth01(v / 4.f) * (R.face ? .24f + .76f * smooth01((v - 5.f) / 10.f) : 1.f);
                        auto& step = tabRing[size_t(k) * Q + i];
                        step.dry = V3{radius * std::cos(theta) - retained * std::cos(start),
                            radius * std::sin(theta) - retained * std::sin(start), radius * .77f * flare} * ease;
                        step.winding = theta - ring.phase;

                        const float period = 15.5f + 2.5f * R.wetHem;
                        const float startStretch = std::max(0.f, (period / kWetWavePts - wetDs0) / gr);
                        float wetTurns = std::min(v, startStretch) / period;
                        if (v > startStretch)
                            wetTurns += std::log((wetDs0 + gr * v) / (wetDs0 + gr * startStretch)) / (kWetWavePts * gr);
                        const float angle = R.wetPhase + 6.2831853f * wetTurns;
                        const float width = smooth01((v - 2.f) / 12.f) * (.82f + .18f * R.wetHem) *
                            std::lerp(1.6f, 2.3f, smooth01(v / 26.f));
                        step.wetBend = width * std::sin(angle);
                        step.wetRoll = .28f * width * std::cos(angle);
                    }
                }
            }

            float w = sTip0 > 1e-4f && s < sTip0 ? R.halfA + (wEnd - R.halfA) * (s / sTip0) : wEnd;

            const float tLen0 = 0.12f * R.Ltot;
            const float tLen = tLen0 + taperK * std::max(0.85f * R.L - tLen0, 0.0f);
            const float taper0 = R.Ltot - tLen;
            const float tipKeep = 0.30f - 0.25f * taperK;
            const float tx = (tLen > 1e-4f && R.Ltot > 1e-4f) ? clamp01((s - taper0) / tLen) : 0.0f;
            const float profile = 1.f - (1.f - tipKeep) * tx;
            w *= profile;
            if (!tabSweep.empty() && i >= nO && R.lenBase > 1.f) {
                const float full = std::max({tLen0, .85f * R.L, 1.e-4f});
                const float narrow = 1.f - .95f * clamp01((s - (R.Ltot - full)) / full);
                tabSweep[size_t(k) * Q + i].taper *= clamp01(1.f - narrow / profile);
            }

            if (R.wide > 1.0f && i >= nO) {
                const float in = clamp01(float(i - nO + 1) / 3.0f);
                const float out = R.Ltot > 1e-4f ? 1.0f - tx : 0.0f;
                w *= 1.0f + (R.wide - 1.0f) * in * out;
            }
            halfW[size_t(k) * Q + i] = w;
        }
    }
    keyLen = lengthNow; keyEndZ = p.endZ; keyRagged = p.ragged; keyWidth = p.width; keySpread = p.spread;
    keyVar = variationNow; keyTaper = taperK;
    built = true;
}

static void solveLengths(V3* X, const float* Ls, uint32_t N, float steady) {
    for (int r = 0; r < kLivelyRounds; ++r) {
        V3 d[kMaxNodes];
        float up[kMaxNodes], lam[kMaxNodes];
        for (uint32_t k = 1; k < N; ++k) {
            const V3 dv = X[k] - X[k - 1];
            const float l = len(dv);
            d[k] = l > 1e-6f ? dv * (1.0f / l) : V3{0.0f, 0.0f, -1.0f};
            lam[k] = l - Ls[k];
        }
        for (uint32_t k = 1; k < N; ++k) {
            const float lo = k > 1 ? -dot(d[k], d[k - 1]) : 0.0f;
            const float m = (k == 1 ? 1.0f : 2.0f) - (k > 1 ? lo * up[k - 1] : 0.0f);
            up[k] = (k + 1 < N ? -dot(d[k], d[k + 1]) : 0.0f) / m;
            lam[k] = (lam[k] - (k > 1 ? lo * lam[k - 1] : 0.0f)) / m;
        }
        for (uint32_t k = N - 2; k >= 1; --k) lam[k] -= up[k] * lam[k + 1];

        if (r == 0 && steady > 0.0f) {
            V3 y[kMaxNodes];
            float c[kMaxNodes], t[kMaxNodes + 1];
            for (uint32_t k = 1; k < N; ++k) t[k] = std::max(lam[k], 0.0f) / Ls[k];
            t[N] = 0.0f;
            for (uint32_t k = 1; k < N; ++k) {
                const float m = 1.0f + t[k] + t[k + 1] - (k > 1 ? t[k] * c[k - 1] : 0.0f);
                c[k] = t[k + 1] / m;
                y[k] = (X[k] + (k > 1 ? y[k - 1] : X[0]) * t[k]) * (1.0f / m);
            }
            for (uint32_t k = N - 2; k >= 1; --k) y[k] += y[k + 1] * c[k];
            for (uint32_t k = 1; k < N; ++k) {
                V3 to = X[k] - d[k] * lam[k];
                if (k + 1 < N) to += d[k + 1] * lam[k + 1];
                y[k] = to + (y[k] - to) * steady;
            }
            for (uint32_t k = 1; k < N; ++k) X[k] = y[k];
            continue;
        }
        for (uint32_t k = 1; k < N; ++k) {
            X[k] -= d[k] * lam[k];
            if (k + 1 < N) X[k] += d[k + 1] * lam[k + 1];
        }
    }
}

void Hang::Impl::wetChain(uint32_t c, const Ctx& q, float dt, float wetGlobal) {
    Chain& C = ch[c];
    const V3* X = &x[size_t(c) * N];
    float* W = &wet[size_t(c) * N];
    const float* Ls = &segL[size_t(c) * N];
    float sum = 0.0f;
    for (uint32_t k = N; k-- > 1;) {
        float w = W[k];
        if (X[k].z < q.waterZ) {
            w = std::min(1.0f, w + dt * 2.0f);
        } else {
            const float wickT = (k + 1 < N && q.wick > 1e-3f) ? W[k + 1] - Ls[k + 1] / q.wick : 0.0f;
            if (wickT > w) w = std::min(wickT, w + dt * 4.0f / q.wickTime);
            else w = std::max(std::max(wickT, 0.0f), w - dt / q.wickTime);
        }
        w = std::max(w, wetGlobal);
        W[k] = w;
        sum += w;
    }
    W[0] = W[1];
    C.wetMean = sum / float(N - 1);

    const float want = X[N - 1].z < q.waterZ ? 0.0f : std::max(wetGlobal, C.wetMean);
    C.clump += std::clamp(want - C.clump, -kWetClumpRate * dt, kWetClumpRate * dt);
}

void Hang::Impl::stepChain(uint32_t c, const Ctx& q, bool firstSub) {
    Chain& C = ch[c];
    V3* X = &x[size_t(c) * N];
    V3* Xp = &xp[size_t(c) * N];
    V3* Cd = &cd[size_t(c) * N];
    const float* W = &wet[size_t(c) * N];
    const float join = q.wetBond * C.clump * clamp01((X[N - 1].z - q.waterZ) * .5f);
    const float attraction = q.cohK * (1.0f - 0.42f * q.looseAir * (1.0f - C.clump)) * (1.f + .9f * join);
    const float* Ls = &segL[size_t(c) * N];
    const V3 root = C.rootPrev + (C.root - C.rootPrev) * q.rootA;
    X[0] = root;
    Xp[0] = root;
    Cd[0] = V3{};

    const bool windOn = q.windK > 0.0f && q.wl > 1e-3f;
    V3 windAcc{}, trailingAcc{}, fanAcc{};
    if (windOn) {
        float w[4], late[4]{}, mine[4];
        for (int a = 0; a < 4; ++a) {
            const double cyc = double(C.waveF[a]) * q.gustHz[a] * time;
            const float at = 6.2831853f * float(cyc - std::floor(cyc));
            const float its = std::sin(at + C.wavePh[a]);
            mine[a] = its;
            if (C.part) {
                const float strand = std::sin(at + C.strandPh[a]);
                w[a] = its + (1.0f - kOwnGust) * (q.gw[a] - strand);
            } else
                w[a] = q.ownGust * its + (1.0f - kOwnGust) * q.gw[a];
            if (q.weatherShare > 0.0f) {
                const float behind = at - 6.2831853f * C.waveF[a] * q.gustHz[a] * kGustTravel;
                late[a] = q.ownGust * std::sin(behind + C.wavePh[a]) + (1.0f - kOwnGust) * q.trail[a];
            }
            if (q.shake > 0.0f) {
                const double quick = double(C.waveF[a]) * q.quickHz[a] * time;
                const float now = 6.2831853f * float(quick - std::floor(quick)) + C.wavePh[a];
                mine[a] = its * (1.0f - q.shake) + std::sin(now) * q.shakeAmp;
                w[a] = w[a] * (1.0f - q.shake) + std::sin(now) * q.shakeAmp;
                late[a] = late[a] * (1.0f - q.shake) + std::sin(now - 6.2831853f * C.waveF[a] * q.quickHz[a] * kGustTravel) * q.shakeAmp;
            }
        }
        const auto gustForce = [&](const float* wave) {
            const float gust = 1.0f + q.turb * (0.6f * wave[0] + 0.4f * wave[1]);
            return (q.air * gust + q.side * (q.turb * 0.6f * wave[2] * q.wl) + V3{0.0f, 0.0f, q.turb * 0.3f * wave[3] * q.wl}) * q.windK;
        };
        windAcc = gustForce(w);
        if (q.weatherShare > 0.0f) trailingAcc = gustForce(late) - windAcc;
        if (q.fanStrength > 0.0f) {
            const float off = dot(X[N-1] - q.tipMean, q.tieSide);
            const float share = C.fan - std::clamp(off * 0.103f, std::min(0.0f, C.fan), std::max(0.0f, C.fan));
            const float load = q.flutter * (1.0f - smooth01((std::fabs(off) - 7.0f) / 5.0f));
            const auto own = [&](int a) { return q.ownGust == kOwnGust && q.shake == 0.0f ? (w[a] - (1.0f - kOwnGust) * q.gw[a]) / kOwnGust : mine[a]; };
            const float across = own(3) * 1.05f * load;
            const float along = own(0) * 0.48f * load;
            fanAcc = (q.tieSide * (1.28f * share + across) + q.fwd * along) * q.fanStrength;
            fanAcc.z = 0.0f;
        }
    }

    V3 before[kMaxNodes];

    const bool calm = C.part && C.strandAsleep && !(len(C.root - C.rootPrev) > 0.01f);
    C.beside = calm ? uint16_t(std::min<uint32_t>(C.beside + 1u, 60000u)) : uint16_t(0);
    const float calmStep = std::max(0.5f * std::exp(-float(C.beside) * q.h / kPartSettles), 0.02f);
    if (C.part && split && split->off.size() == x.size())
        for (uint32_t k = 1; k < N; ++k) {
            const V3& off = split->off[size_t(c) * N + k];
            const float far = len(off), over = far - (kPartCalm + kPartWind * std::min(q.wl * 0.01f, 1.0f)) * C.L * gK[k];
            if (!(over > 0.0f) || !finite(off)) continue;
            const V3 by = off * (std::min(kPartHome * over, kPartFastest) * q.h / far);
            X[k] -= by;
            Xp[k] -= by;
        }
    if (calm) std::copy_n(X, N, before);

    V3 vPre[kMaxNodes]{}, xWas[kMaxNodes]{};
    V3 tipGiven{};
    for (uint32_t k = 1; k < N; ++k) {
        V3 xk = X[k], xpk = Xp[k];
        const float deep = clamp01((q.waterZ - xk.z) * 0.5f);
        V3 vb{};
        if (q.carry) {
            V3 turnRest;
            const V3 mv = q.given(xk, C.L * gK[k], deep, Cd[k], turnRest);
            xk += mv;
            xpk += mv;
            if (calm) before[k] += mv;
            vb = Cd[k] - turnRest * (1.0f - kTurnDrag);
            if (k + 1 == N) tipGiven = mv;
        } else {
            Cd[k] = V3{};
        }
        const float w = W[k];

        V3 v = vb + ((xk - xpk) - vb) * (q.dampDry * (1.0f - w * (1.0f - q.dampDry)));

        if (q.dampRise != q.dampDry)
            v.z = vb.z + (xk.z - xpk.z - vb.z) * (q.dampRise * (1.0f - w * (1.0f - q.dampRise)));
        if (q.wetBrake > 0.f && w > 0.f && deep < 1.f)
            v -= (v - vb) * (q.wetBrake * w * (1.f - deep));
        if (deep > 0.0f) v *= 1.0f - deep * (1.0f - q.waterDamp);
        const float a = gK[k];
        V3 acc{0.0f, 0.0f, q.gravZ + (q.floatZ - q.gravZ) * deep};
        if (deep < 1.0f && windOn) {
            const float uniform = 0.6f + 0.4f * a;
            if (q.weatherShare > 0.0f) {
                const float dry = (1.0f - deep) * (1.0f - q.wetCalmer * w) / (1.0f + 2.0f * q.wetSag * w);

                const V3 edge = xk - Xp[k - 1];
                const float along = dot(edge, q.airDir);
                const float area = 1.0f - 0.60f * clamp01(along * along / std::max(1e-5f, dot(edge, edge)));
                const float load = q.weatherShare * dry * q.weatherGain * q.pressure[k] * area;
                const V3 gust = windAcc + trailingAcc * q.gustLag[k];
                const float drag = q.h * q.windK * load * 0.38f;
                v -= (v - vb) * (drag / (1.0f + drag));
                acc += windAcc * ((1.0f - q.weatherShare) * dry * uniform) + gust * (load / (1.0f + drag));
            } else {
                acc += windAcc * ((1.0f - deep) * uniform * (1.0f - q.wetCalmer * w) / (1.0f + 2.0f * q.wetSag * w));
            }
        }
        if (q.fanStrength > 0.0f)
            acc += fanAcc * (a * a * (1.0f - w) * (1.0f - deep));

        const V3 slip = v - vb;
        const float speed2 = dot(slip, slip);
        if (speed2 > (80.0f * q.h) * (80.0f * q.h) && deep < 1.0f) {
            const float drag = (std::sqrt(speed2) - 80.0f * q.h) * q.fastDrag * (1.0f - deep);
            v -= slip * (drag / (1.0f + drag));
        }

        if (q.lively && speed2 < q.calmStep * q.calmStep)
            v -= slip * ((1.0f - q.calmKeep) * (1.0f - smooth01(std::sqrt(speed2) / q.calmStep)));

        if (q.flow > 0.0f && deep < 1.0f) {
            const float response = q.flow * (1.0f - deep) * (1.0f - 0.65f * w) * (0.55f + 0.45f * a);
            const float rate = response * (C.backFlow ? 4.35f : 1.90f);
            const float mix = rate * q.h / (1.0f + rate * q.h);
            const V3 rel = v - vb;
            v.z += (std::min(q.descent, 385.0f) * q.h - rel.z) * mix;

            if (C.backFlow) {
                const float away = 1.0f - 0.16f * smooth01((xk.z - root.z) / 14.0f);
                const float out = (0.53f * std::min(q.descent, 285.0f) * q.h) * away;
                v.x -= (rel.x + q.fwd.x * out) * mix * 0.85f;
                v.y -= (rel.y + q.fwd.y * out) * mix * 0.85f;
            }
        }

        if (C.backFlow && !q.helm && xk.z > root.z && deep < 1.0f) {
            const float rise = smooth01((xk.z - root.z) / 14.0f) * (1.0f - deep);
            const float lower = std::max(0.0f, vb.z - v.z - 116.0f * q.h);
            const float roll = lower * (0.81f * rise);
            v.z += roll;
            v.x -= q.fwd.x * (0.30f * roll);
            v.y -= q.fwd.y * (0.30f * roll);

            const float spill = rise * (1.0f - std::min(q.flow, 1.0f)) * 620.0f * q.h * q.h;
            v.x -= q.fwd.x * spill;
            v.y -= q.fwd.y * spill;
        }
        v += acc * (q.h * q.h);
        if (firstSub) v += q.kick * (q.h * (0.5f + 0.5f * a));
        const float vl2 = dot(v, v);
        if (vl2 > q.maxStep * q.maxStep) v *= q.maxStep / std::sqrt(vl2);
        Xp[k] = xWas[k] = xk;
        X[k] = xk + v;
        vPre[k] = v - Cd[k];
        if (lift.active && deep <= 0.f)
            lift.support(X[k], Xp[k], Cd[k], q.rootA, q.h, q.invN, C.clear + q.shNeed);
    }

    const float pad = 1.5f + len(C.root - C.rootPrev) * q.invN;
    const Col* near[kChainCols];
    size_t nn = 0;
    const Box* nearB[kMaxGearBoxes];
    uint8_t nearBi[kMaxGearBoxes];
    uint32_t nb = 0;
    bool helmOn = false;
    {
        V3 lo = X[0], hi = X[0];
        for (uint32_t k = 1; k < N; ++k) { lo = vmin(lo, X[k]); hi = vmax(hi, X[k]); }
        const float bp = pad + 2.5f;
        lo -= V3{bp, bp, bp};
        hi += V3{bp, bp, bp};
        if (q.helm) {
            const V3 e = vmax(vmax(lo - q.helm->c, q.helm->c - hi), V3{});
            helmOn = dot(e, e) <= q.helm->r2;
        }
        C.bodyMask = 0;
        C.sleeveMask = 0;
        bool crowded = false;
        auto reachesNode = [&](const Col& col) {
            const float radius = col.reach + pad;
            for (uint32_t k = 0; k < N; ++k) {
                const V3 d = X[k] - col.mid;
                if (dot(d, d) <= radius * radius) return true;
            }
            return false;
        };
        for (size_t i = 0; i < q.nCols; ++i) {
            const Col& col = q.cols[i];
            if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
            if (i < q.nSleeves) C.sleeveMask |= uint8_t(1u << i);
            else if (i < 32 && ownBody(col)) C.bodyMask |= 1u << i;

            if (nn == kChainCols && !crowded) {
                crowded = true;
                size_t kept = 0;
                for (size_t j = 0; j < nn; ++j)
                    if (reachesNode(*near[j])) near[kept++] = near[j];
                nn = kept;
            }
            if (nn >= kChainCols) break;
            if (!crowded || reachesNode(col)) near[nn++] = &col;
        }
        for (uint32_t i = 0; i < q.nGear; ++i) {
            const Box& bx = q.gear[i];
            if (bx.lo.x > hi.x || bx.hi.x < lo.x || bx.lo.y > hi.y || bx.hi.y < lo.y || bx.lo.z > hi.z || bx.hi.z < lo.z) continue;
            nearBi[nb] = uint8_t(i);
            nearB[nb++] = &bx;
        }
    }
    uint64_t mask[kMaxNodes];
    uint64_t any = 0;

    uint64_t headBits = 0;
    for (size_t i = 0; i < nn; ++i) headBits |= uint64_t((near[i]->cap.flags & kColOwnHead) != 0) << i;
    for (uint32_t k = 0; k < N; ++k) {
        uint64_t m = 0;
        const V3 xl = X[k] - V3{pad, pad, pad}, xh = X[k] + V3{pad, pad, pad};
        for (size_t i = 0; i < nn; ++i) {
            const Col& col = *near[i];
            const V3 e = X[k] - col.mid;
            const float rr = col.reach + pad;

            const bool in = (col.lo.x <= xh.x) & (col.hi.x >= xl.x) & (col.lo.y <= xh.y) & (col.hi.y >= xl.y) & (col.lo.z <= xh.z) &
                            (col.hi.z >= xl.z) & (dot(e, e) <= rr * rr);
            m |= uint64_t(in) << i;
        }
        mask[k] = m;
        if (k) any |= m;
    }

    uint64_t rootIn = 0;
    for (uint64_t m = mask[0]; m; m &= m - 1) {
        const int i = std::countr_zero(m);
        V3 t = X[0];
        float dep;
        V3 nv;
        if (pushOut(t, *near[i], near[i]->R + C.clear, dep, nv)) rootIn |= 1ull << i;
    }
    float rootHeadSd = 1e30f;
    if (q.headSdf) {
        const V3 qs0 = q.worldToSdf.point(X[0]);
        if (q.headSdf->contains(qs0)) rootHeadSd = q.headSdf->distance(qs0) * q.sdfScale;
    }
    auto pushHeadSdf = [&](uint32_t k, float& penK, V3& hitNK) -> bool {
        if (!q.headSdf || hSide[size_t(c) * N + k] == 1) return false;
        const V3 qs = q.worldToSdf.point(X[k]);
        if (!q.headSdf->contains(qs)) return false;
        V3 g;
        const float d = q.headSdf->distanceGrad(qs, g);
        const float dW = d * q.sdfScale;
        const float baseNeed = 0.08f + C.clear;
        const float need = (k == 1 && rootHeadSd < baseNeed) ? std::min(baseNeed, std::max(0.02f, rootHeadSd + 0.04f)) : baseNeed;
        if (dW >= need || !(len(g) > 1e-5f)) return false;
        const V3 nW = unitOr(lin(q.sdfToWorld, g), V3{0.0f, 0.0f, 1.0f});
        const float dep = need - dW;
        X[k] += nW * dep;
        if (dep > penK) { penK = dep; hitNK = nW; }
        return true;
    };

    const TorsoShell* const shell = q.shell;
    uint8_t* const H = &shHint[size_t(c) * N];
    uint8_t* const GF = &gFace[size_t(c) * N * kMaxGearBoxes];
    const float shNeed = q.shNeed + C.clear;
    float shSlack[kMaxNodes];
    float rootUnder[kMaxGearBoxes];
    const float* const hold = &shHold[size_t(c) * N];
    bool shClose = false;
    uint8_t ncl[kMaxNodes] = {};
    bool touch = false;

    uint8_t* const HS = &hSide[size_t(c) * N];
    bool rootBox = false;
    if (helmOn) {
        HelmetShell::Q hq;
        const V3 x0 = q.helmAt(X[0]);

        const uint8_t own0 = C.rootSide ? C.rootSide : HS[0];
        HS[0] = helmAsk(*q.helm, x0, hq) ? (own0 ? own0 : (q.helm->sh->entersUnder(hq) ? 1 : 2)) : 0;
        rootBox = helmBox(*q.helm, x0);
    } else {
        std::memset(HS, 0, N);
    }
    if (shell || nb) {
        float rootDeep = 0.0f;
        V3 nv;
        if (shell && !rootBox) {
            V3 t = X[0];
            bool cl;
            rootDeep = pushWorn(*q.shFrame, t, shNeed, 0.0f, nv, H[0], cl);
        }
        for (uint32_t i = 0; i < nb; ++i) rootUnder[i] = boxIn(*nearB[i], X[0], shNeed);
        const float shellLeft = gearOnly ? 0.0f : q.shLeft;
        for (uint32_t k = 0; k < N; ++k) shSlack[k] = std::max(std::max(0.0f, rootDeep - kShellRootSlope * C.L * gK[k]), hold[k] * shellLeft);

        if (shell && rootBox) {
            uint32_t e = 0;
            for (uint32_t k = 1; k < N; ++k)
                if (!helmBox(*q.helm, q.helmAt(X[k]))) { e = k; break; }
            if (e) {
                float lo = 0.0f, hi = 1.0f;
                for (int it = 0; it < 5; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    if (helmBox(*q.helm, q.helmAt(X[e - 1] + (X[e] - X[e - 1]) * mid))) lo = mid;
                    else hi = mid;
                }
                V3 t = X[e - 1] + (X[e] - X[e - 1]) * hi;
                bool cl;
                uint8_t hint = H[e];
                const float exitDeep = pushWorn(*q.shFrame, t, shNeed, 0.0f, nv, hint, cl);
                const float arcB = C.L * (gK[e - 1] + (gK[e] - gK[e - 1]) * hi);
                if (exitDeep > 0.0f)
                    for (uint32_t k = e; k < N; ++k) shSlack[k] = std::max(shSlack[k], exitDeep - kShellRootSlope * (C.L * gK[k] - arcB));
            }
        }
    }

    auto helmNode = [&](uint32_t k) -> bool {
        const Helm& hm = *q.helm;
        const uint8_t up = HS[k - 1];
        {
            const V3 e = X[k] - hm.c;
            if (!up && dot(e, e) > hm.r2) { HS[k] = 0; return false; }
        }
        const V3 xs = q.helmAt(X[k]), ps = q.helmAt(X[k - 1]);
        HelmetShell::Q hq;
        const uint8_t s = helmSideNode(hm, xs, up, HS[k], hq);
        HS[k] = s;
        V3 ys = xs;
        float mv = 0.0f;
        const float need = shNeed * hm.inv;
        if (s) mv = helmKeep(hq, ys, s, s == 2 ? need : 0.0f);
        if (s != up && (!s || !up)) {
            float allow = 0.0f;
            if (up) {
                HelmetShell::Q pq;
                if (helmAsk(hm, ps, pq)) allow = helmWrong(pq, up);
            }
            const float me = helmEdge(hm, ps, ys, s ? s : up, allow);
            if (me > 0.0f) {
                mv += me;
                if (s && hm.sh->query(ys, hq)) helmKeep(hq, ys, s, s == 2 ? need : 0.0f);
            }
        }
        if (mv > 0.0f) {
            V3 dv = lin(hm.out, ys - xs);
            const float d2 = dot(dv, dv);
            if (d2 > q.helmStep * q.helmStep) dv = dv * (q.helmStep / std::sqrt(d2));
            X[k] += dv;
            touch = true;
        }
        return helmBox(hm, xs);
    };
    uint8_t* const sHit = &stHit[size_t(c) * N];
    if (firstSub) std::memset(sHit, 0, N);

    auto shellAndGear = [&](uint32_t k, float& deep, V3& dn) {
        V3 nv;

        const bool helmHere = helmOn && helmNode(k);
        if (shell && !helmHere) {
            bool cl;
            const V3 was = X[k];
            const float dep = pushWorn(*q.shFrame, X[k], shNeed, shSlack[k], nv, H[k], cl);
            if (dep > 0.0f) {
                q.offSlope(was, X[k], nv, dep);
                sHit[k] |= hitWorn;
            }
            shClose |= cl;
            ncl[k] |= uint8_t(cl);
            touch |= dep > 0.0f;
            if (dep > deep) { deep = dep; dn = nv; }
        }
        if (!nb) return;
        uint8_t* const fc = &GF[size_t(k) * kMaxGearBoxes];
        float slack[kMaxGearBoxes];
        uint32_t hit = 0, under = 0;
        for (uint32_t i = 0; i < nb; ++i) {
            slack[i] = std::max(gearSlack(rootUnder[i], C.L * gK[k]), hold[k] * q.shLeft);
            const float dep = gearPush(*nearB[i], X[k], shNeed, slack[i], q.headC, q.headUp, nv, fc[nearBi[i]]);
            if (!(dep > 0.0f)) continue;
            sHit[k] |= hitWorn;
            hit |= 1u << i;
            if (fc[nearBi[i]] == 2) under |= 1u << i;
            if (dep > deep) { deep = dep; dn = nv; }
        }
        if (!hit) return;
        touch = true;

        float back = 0.0f;
        if (shell && !helmHere) {
            bool cl;
            back = pushWorn(*q.shFrame, X[k], shNeed, shSlack[k], nv, H[k], cl);
            if (back > deep) { deep = back; dn = nv; }
        }
        if (!under) return;
        for (uint32_t i = 0; i < nb; ++i) {
            if (under >> i & 1u) continue;
            const float dep = gearPush(*nearB[i], X[k], shNeed, slack[i], q.headC, q.headUp, nv, fc[nearBi[i]]);
            back = std::max(back, dep);
            if (dep > deep) { deep = dep; dn = nv; }
        }
        if (!(back > 0.02f)) return;

        const float soft = headSlack(X[k], q.headC, q.headUp);
        bool again = false;
        for (uint32_t i = 0; i < nb; ++i) {
            if (!(under >> i & 1u) || !(boxIn(*nearB[i], X[k], shNeed) > slack[i] + soft + 0.02f)) continue;
            fc[nearBi[i]] = 1;
            const float dep = gearPush(*nearB[i], X[k], shNeed, slack[i], q.headC, q.headUp, nv, fc[nearBi[i]]);
            again |= dep > 0.0f;
            if (dep > deep) { deep = dep; dn = nv; }
        }
        if (again && shell && !helmHere) {
            bool cl;
            const float dep = pushWorn(*q.shFrame, X[k], shNeed, shSlack[k], nv, H[k], cl);
            if (dep > deep) { deep = dep; dn = nv; }
        }
    };

    const float gWeight = q.guard ? guardWindWeight(q.guardAirX, C.gSide) : 0.0f;
    auto guardNode = [&](uint32_t k) {
        if (stats.highTie && !q.helm) {
            const float arc = C.L * gK[k];
            if (arc < 23.0f) {
                const V3 r = q.gIn.point(root);
                const V3 h = q.gIn.point(X[k]);
                const float travel = std::min(arc * 0.68f, std::max(0.0f, r.y + 6.5f));
                const float span = 0.15f + 0.14f * arc;
                const float dx = std::clamp(h.x - r.x, -span, span) - (h.x - r.x);
                const float dy = std::min(0.0f, r.y - travel - h.y);
                const float fade = 1.0f - smooth01((arc - 12.0f) / 11.0f);
                X[k] += lin(q.gOut, V3{dx, dy, 0.0f}) * fade;
            }
        }
        if (!(gWeight > 1e-4f)) return;

        if (q.helm && (HS[k] == 1 || HS[k - 1] == 1)) return;
        const V3 w0 = q.helmBack > 0.0f ? X[k] + (q.dHead.point(X[k]) - X[k]) * q.helmBack : X[k];
        V3 h = q.gIn.point(w0);
        const V3 h0 = h;
        if (guardPush(h, C.gRoot, C.L * gK[k], C.gSide, gWeight, -1.0f, q.helm != nullptr)) {
            const V3 shift = lin(q.gOut, h - h0);
            X[k] += shift;

            {
                const V3 n = unitOr(shift, V3{});
                const float out = dot(X[k] - Xp[k] - Cd[k], n);
                if (out > 0.0f) Xp[k] += n * std::min(out, dot(shift, n));
            }
        }
    };
    float pen[kMaxNodes];
    V3 hitN[kMaxNodes];
    bool chainHandHit = false;
    uint8_t handMask[kMaxNodes]{};
    constexpr float handRelease = 0.16f;
    C.handTime = q.carry ? std::max(0.0f, C.handTime - q.h) : 0.0f;
    C.press = q.carry ? std::max(0.0f, C.press - q.h) : 0.0f;
    auto markContact = [&](uint32_t k, uint8_t flags) {
        chainHandHit = true;
        if ((flags & kColExternal) && q.carry) C.press = kPressTime;
        handMask[k] = 1;
        if (flags & kColHand) {
            sHit[k] |= hitHand;
            if (q.carry) C.handTime = handRelease;
        }
    };
    float pushMax = 0.0f;
    auto collide = [&](bool mids) {
        for (uint32_t k = 1; k < N; ++k) {
            const V3 before = X[k];
            for (uint64_t m = HS[k] == 1 ? mask[k] & ~headBits : mask[k]; m; m &= m - 1) {
                const Col& col = *near[std::countr_zero(m)];
                float dep;
                V3 nv;
                const V3 was = X[k];
                const bool isHand = (col.cap.flags & (kColHand | kColExternal)) != 0;
                const bool hit = isHand ? pushOutSide(X[k], col, col.R + C.clear, Xp[k], dep, nv)
                                        : pushOut(X[k], col, col.R + C.clear, dep, nv);
                if (!hit) continue;
                if (isHand) markContact(k, col.cap.flags);
                if (col.moving) sHit[k] |= hitMoving;
                if (ownBody(col)) q.offSlope(was, X[k], nv, dep);
                if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
            }
            if (q.planes)
                for (const Plane& pl : *q.planes) {
                    if (pl.bed) {
                        const float depth = pl.bed->height(X[k]) + q.margin + C.clear - X[k].z;
                        if (depth > 0.0f) {
                            const float push = std::min(depth, 3.0f);
                            X[k].z += push;
                            if (push > pen[k]) { pen[k] = push; hitN[k] = {0,0,1}; }
                        }
                        continue;
                    }
                    const V3 r = X[k] - pl.p;
                    const float dn = dot(r, pl.n);
                    const float need = q.margin + C.clear;
                    if (dn >= need || dn < -8.0f) continue;
                    const V3 lat = r - pl.n * dn;
                    if (dot(lat, lat) > pl.radius * pl.radius) continue;
                    X[k] += pl.n * (need - dn);
                    if (need - dn > pen[k]) { pen[k] = need - dn; hitN[k] = pl.n; }
                }
            if (q.headSdf) pushHeadSdf(k, pen[k], hitN[k]);
            if (q.guard) guardNode(k);
            if (shell || nb || helmOn) shellAndGear(k, pen[k], hitN[k]);
            pushMax = std::max(pushMax, len(X[k] - before));
        }
        if (!mids) return;

        for (uint32_t k = 1; k < N; ++k) {
            uint64_t m = mask[k - 1] | mask[k];
            if (k == 1) m &= ~rootIn;
            if (HS[k] == 1) m &= ~headBits;
            if (!m) continue;
            V3 mp = (X[k - 1] + X[k]) * 0.5f;
            const V3 mpPrev = (Xp[k - 1] + Xp[k]) * 0.5f;
            for (; m; m &= m - 1) {
                const Col& col = *near[std::countr_zero(m)];
                float dep;
                V3 nv;
                const V3 m0 = mp;
                const bool isHand = (col.cap.flags & (kColHand | kColExternal)) != 0;
                const bool hit = isHand ? pushOutSide(mp, col, col.R + C.clear, mpPrev, dep, nv)
                                        : pushOut(mp, col, col.R + C.clear, dep, nv);
                if (!hit) continue;
                if (isHand) {
                    markContact(k, col.cap.flags);
                    if (k > 1) markContact(k - 1, col.cap.flags);
                }
                if (col.moving) {
                    sHit[k] |= hitMoving;
                    if (k > 1) sHit[k - 1] |= hitMoving;
                }
                if (ownBody(col)) q.offSlope(m0, mp, nv, dep);
                const V3 mv = mp - m0;
                if (k == 1) {
                    X[1] += mv * 2.0f;
                    if (dep > pen[1]) { pen[1] = dep; hitN[1] = nv; }
                } else {
                    X[k - 1] += mv;
                    X[k] += mv;
                    if (dep > pen[k - 1]) { pen[k - 1] = dep; hitN[k - 1] = nv; }
                    if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
                }
            }
        }
    };
    for (uint32_t k = 0; k < N; ++k) { pen[k] = 0.0f; hitN[k] = V3{}; }
    V3 hairMove[kMaxNodes];
    for (int it = 0; it < q.iters; ++it) {
        if (q.lively) solveLengths(X, Ls, N, q.steady);
        else for (uint32_t k = 1; k < N; ++k) {
            const V3 dv = X[k] - X[k - 1];
            const float l = len(dv);
            if (!(l > 1e-6f)) { X[k] = X[k - 1] + V3{0.0f, 0.0f, -Ls[k]}; continue; }
            const float corr = (l - Ls[k]) / l;
            if (k == 1) X[k] -= dv * corr;
            else { X[k - 1] += dv * (corr * 0.35f); X[k] -= dv * (corr * 0.65f); }
        }

        X[1] += (X[0] + C.dir * Ls[1] - X[1]) * (q.beta0 * (1.0f - 0.70f * std::min(1.0f, q.flow)));
        for (uint32_t k = 2; k < N; ++k) {
            const V3 e = X[k - 1] - X[k - 2];
            const float el = len(e);
            if (!(el > 1e-6f)) continue;
            const V3 u0 = e * (1.0f / el);
            const V3 g = (X[k - 1] + u0 * Ls[k] - X[k]) * (q.beta[k] * (1.0f / 3.0f));
            X[k] += g;
            X[k - 1] -= g * 2.0f;
            if (k > 2) X[k - 2] += g;

            const V3 f = X[k] - X[k - 1];
            const float fl = len(f);
            if (!(fl > 1e-6f)) continue;
            const float cs = dot(u0, f) / fl;
            if (cs < q.cosMax) {
                const V3 pr = f * (1.0f / fl) - u0 * cs;
                const float pl = len(pr);
                if (pl > 1e-6f) X[k] = X[k - 1] + (u0 * q.cosMax + pr * (q.sinMax / pl)) * fl;
            }
        }

        if (it == 0 && q.cohK > 0.0f)
            for (uint32_t a = 0; a < C.nNb; ++a) {
                const V3* O = &xs[size_t(C.nb[a]) * N];
                const float d0 = std::max(C.nbD[a], 0.2f);
                const float dLo = (1.5f - .42f * join) * d0;
                const float dMid = dLo + 1.0f;
                const float dHi = 3.0f * d0 + 2.5f;
                for (uint32_t k = 1; k < N; ++k) {
                    const V3 dv = O[k] - X[k];
                    const float dl = len(dv);
                    if (dl > dLo && (q.helm || dl < dHi)) {
                        const float fade = q.helm ? 1.0f : 1.0f - smooth01((dl - dMid) / std::max(dHi - dMid, 1e-3f));
                        X[k] += dv * ((dl - dLo) / dl * attraction * fade);
                    } else if (dl < 0.4f * d0 && dl > 1e-5f) {
                        X[k] -= dv * ((0.4f * d0 - dl) / dl * std::min(1.0f, 4.0f * q.cohK));
                    }
                }
            }

        if (q.partner.count) {
            const float gain = std::min(0.75f, 90.0f * q.h / float(q.iters));
            V3 prevMid;
            for (uint32_t k = 1; k < N; ++k) {
                const V3 mid = k + 1 < N ? q.partner.push((X[k] + X[k + 1]) * 0.5f) : V3{};
                const V3 point = q.partner.push(X[k]);
                const V3 by = (point * 0.70f + (mid + prevMid) * 0.25f) * (gain * smooth01(C.L * gK[k] / 4.0f));
                prevMid = mid;
                if (HS[k] == 1 || !(dot(by, by) > 1e-10f)) continue;
                X[k] += by;
                hairMove[k] += by;
                C.partnerPush = std::max(C.partnerPush, len(by));
            }
        }
        if (any || q.planes || q.headSdf || shell || nb || helmOn || q.guard) {
            collide(it + 1 == q.iters);

            for (uint32_t k = 1; k < N; ++k) {
                if (!(pen[k] > 0.0f)) continue;
                const V3 rel = (X[k] - Xp[k]) - Cd[k];
                const V3 vt = rel - hitN[k] * dot(rel, hitN[k]);
                const float vl = len(vt);
                if (!(vl > 1e-7f)) continue;

                const float fric = vl < q.slideStep ? q.fricRest + (q.fric - q.fricRest) * smooth01(vl / q.slideStep) : q.fric;
                const float fKin = fric * (1.0f + 2.0f * q.wetStick * W[k]) * pen[k];
                const float fStick = (q.fric > 0.0f && it + 1 == q.iters) ? 0.02f : 0.0f;
                const float f = std::min(vl, std::max(fStick, fKin));
                X[k] -= vt * (f / vl);
            }
        }
    }

    const float sMin = 0.90f, sMax = 1.0f + q.stretch;
    for (uint32_t k = 1; k < N; ++k) {
        auto clampLen = [&]() {
            const V3 dv = X[k] - X[k - 1];
            const float l = len(dv);
            if (!(l > 1e-6f)) { X[k] = X[k - 1] + V3{0.0f, 0.0f, -Ls[k]}; return; }
            const float want = std::clamp(l, Ls[k] * sMin, Ls[k] * sMax);
            if (want != l) X[k] = X[k - 1] + dv * (want / l);
        };
        clampLen();

        if (q.guard) {
            const V3 before = X[k];
            guardNode(k);

            if (!q.helm && dot(X[k] - before, X[k] - before) > 0.0f) clampLen();
        }

        uint64_t m = mask[k];
        for (size_t i = 0; i < nn; ++i) {
            const Col& col = *near[i];
            const V3& p = X[k];
            const bool in = (p.x >= col.lo.x) & (p.x <= col.hi.x) & (p.y >= col.lo.y) & (p.y <= col.hi.y) & (p.z >= col.lo.z) & (p.z <= col.hi.z);
            m |= uint64_t(in) << i;
        }
        if (HS[k] == 1) m &= ~headBits;

        for (int round = 0; round < 24 && m; ++round) {
            bool hit = false;
            for (uint64_t mm = m; mm; mm &= mm - 1) {
                const Col& col = *near[std::countr_zero(mm)];
                float dep;
                V3 nv;
                const V3 was = X[k];
                const bool isHand = (col.cap.flags & (kColHand | kColExternal)) != 0;
                const bool hitCol = isHand ? pushOutSide(X[k], col, col.R + C.clear, Xp[k], dep, nv)
                                           : pushOut(X[k], col, col.R + C.clear, dep, nv);
                if (hitCol) {
                    if (isHand) markContact(k, col.cap.flags);
                    if (col.moving) sHit[k] |= hitMoving;
                    if (ownBody(col)) q.offSlope(was, X[k], nv, dep);
                    hit = true;
                    if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
                }
            }
            if (!hit) break;
            if (round == 0) clampLen();
        }
        if (q.headSdf && pushHeadSdf(k, pen[k], hitN[k])) clampLen();
        if (shell || nb || helmOn) {
            bool shMoved = false;
            for (int round = 0; round < 8; ++round) {
                float dep = 0.0f;
                V3 nv;
                shellAndGear(k, dep, nv);
                shMoved |= dep > 0.0f;
                if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
                if (!(dep > (nb ? 0.05f : 0.25f))) break;
            }

            for (int alt = 0; alt < 4 && shMoved && m; ++alt) {
                bool hit = false;
                for (uint64_t mm = m; mm; mm &= mm - 1) {
                    const Col& col = *near[std::countr_zero(mm)];
                    float dep;
                    V3 nv;
                    const V3 was = X[k];
                    const bool isHand = (col.cap.flags & (kColHand | kColExternal)) != 0;
                    const bool hitCol = isHand ? pushOutSide(X[k], col, col.R + C.clear, Xp[k], dep, nv)
                                               : pushOut(X[k], col, col.R + C.clear, dep, nv);
                    if (hitCol) {
                        if (isHand) markContact(k, col.cap.flags);
                        if (col.moving) sHit[k] |= hitMoving;
                        if (ownBody(col)) q.offSlope(was, X[k], nv, dep);
                        if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
                        if (dep > 0.05f) hit = true;
                    }
                }
                if (!hit) break;
                float dep = 0.0f;
                V3 nv;
                shellAndGear(k, dep, nv);
                if (dep > pen[k]) { pen[k] = dep; hitN[k] = nv; }
                if (!(dep > 0.0f)) break;
            }
        }

        if (pen[k] > 0.0f) {
            const V3 rel = (X[k] - Xp[k]) - Cd[k];
            const float vn = dot(rel, hitN[k]);
            if (vn > 0.0f) Xp[k] += hitN[k] * vn;
        }
    }

    if (q.lively && dot(q.kick, q.kick) == 0.0f) {
        const V3 drive = (C.root - C.rootPrev) * q.invN - tipGiven - Cd[N - 1];
        const float free = q.whip * q.h;
        float before = float(N - 1) * (dot(drive, drive) + free * free), after = 0.0f, most = dot(drive, drive);
        for (uint32_t k = 1; k < N; ++k) {
            const V3 rel = X[k] - Xp[k] - Cd[k];
            before += dot(vPre[k], vPre[k]);
            most = std::max(most, dot(vPre[k], vPre[k]));
            after += dot(rel, rel);
        }
        if (after > before) {
            const float cut = 1.0f - std::sqrt(before / after);
            for (uint32_t k = 1; k < N; ++k) Xp[k] += (X[k] - Xp[k] - Cd[k]) * cut;
        }
        const float cap = 1.15f * std::sqrt(most) + free;
        for (uint32_t k = 1; k < N; ++k) {
            const V3 rel = X[k] - Xp[k] - Cd[k];
            const float l = len(rel);
            if (l > cap) Xp[k] += rel * (1.0f - cap / l);
        }

        bool lies = false;
        for (uint32_t k = 1; k < N; ++k) lies |= pen[k] > 0.0f;
        for (uint32_t k = 1; k < N; ++k) lies &= X[k].z >= q.waterZ;
        lies &= !shell && !nb && !helmOn;
        V3* Went = &went[size_t(c) * N];
        V3 half[kMaxNodes];
        half[0] = X[0];
        bool turns = false;
        for (uint32_t k = 1; k < N; ++k) {
            const V3 now = X[k] - xWas[k] - Cd[k], last = Went[k];
            Went[k] = now;
            half[k] = X[k];
            const float a = dot(now, now), b = dot(last, last), ab = -dot(now, last);
            if (!lies || !(ab > 0.0f) || ab * ab < 0.25f * a * b || a > q.toFroStep * q.toFroStep) continue;
            half[k] -= now * 0.5f;
            turns = true;
        }

        for (uint32_t k = 1; k < N && turns; ++k) {
            const float l = len(half[k] - half[k - 1]);
            turns = l > Ls[k] * 0.9f && l < Ls[k] * (1.0f + q.stretch);
        }
        for (uint32_t k = 1; k < N && turns; ++k) {
            const V3 d = X[k] - half[k];
            if (!(dot(d, d) > 0.0f)) continue;
            X[k] = half[k];
            Xp[k] = X[k] - Cd[k];
            Went[k] = d;
        }
    }
    if (chainHandHit) {
        const float maxPushV = 35.0f * q.h;
        const float maxCarryV = 55.0f * q.h;
        for (uint32_t k = 1; k < N; ++k) {
            const V3 rel = (X[k] - Xp[k]) - Cd[k];
            if (handMask[k]) {
                V3 deltaV = rel - vPre[k];
                const float dl = len(deltaV);
                if (dl > maxPushV) deltaV *= (maxPushV / dl);
                V3 vNew = vPre[k] * 0.35f + deltaV * 0.25f;
                const float vl = len(vNew);
                if (vl > maxPushV) vNew *= (maxPushV / vl);
                Xp[k] = X[k] - Cd[k] - vNew;
            } else {
                const float cap = std::max(len(vPre[k]), maxCarryV);
                const float rl = len(rel);
                if (rl > cap && rl > 1e-6f) Xp[k] = X[k] - Cd[k] - rel * (cap / rl);
            }
        }
    }

    if (q.partner.count && C.partnerPush > 0.0f) {
        for (uint32_t k = 1; k < N; ++k) {
            const float amount = len(hairMove[k]);
            if (!(amount > 1e-5f)) continue;
            const V3 normal = hairMove[k] * (1.0f / amount);
            const float dv = dot(X[k] - Xp[k] - Cd[k] - vPre[k], normal);
            if (dv > 0.0f) Xp[k] += normal * std::min(dv, amount);
        }
    }

    if (C.handTime > 0.0f && dot(q.kick, q.kick) == 0.0f && q.flow < 0.05f) {
        const float strength = smooth01(C.handTime / handRelease);
        const float quiet = 30.0f * q.h;
        const float retain = std::exp(-10.0f * q.h);
        for (uint32_t k = 1; k < N; ++k) {
            if (handMask[k]) continue;
            const V3 rel = X[k] - Xp[k] - Cd[k];
            const float speed2 = dot(rel, rel);
            if (!(speed2 > quiet * quiet)) continue;
            const float speed = std::sqrt(speed2);
            const float limit = std::max(55.0f * q.h, len(vPre[k]));
            const float reduced = quiet + (std::min(speed, limit) - quiet) * retain;
            Xp[k] += rel * (strength * (speed - reduced) / speed);
        }
    }
    C.shClose = shClose;
    C.touched = touch;
    if (shell) {
        ncl[0] = ncl[1];
        std::memcpy(&nClose[size_t(c) * N], ncl, N);
    }
    C.maxPush = std::max(C.maxPush, pushMax);

    C.capped = false;
    if (q.easeStep > 0.0f && C.ease) {
        float m2 = 0.0f;
        for (uint32_t k = 1; k < N; ++k) {
            const V3 rel = X[k] - Xp[k] - Cd[k];
            m2 = std::max(m2, dot(rel, rel));
        }
        if (m2 > q.easeStep * q.easeStep) {
            const float sc = q.easeStep / std::sqrt(m2);
            for (uint32_t k = 1; k < N; ++k) X[k] = Xp[k] + Cd[k] + (X[k] - Xp[k] - Cd[k]) * sc;
            C.capped = true;
        }
    }
    if (calm)
        for (uint32_t k = 1; k < N; ++k) X[k] = before[k] + (X[k] - before[k]) * calmStep;

    bool bad = false;
    float rest = 0.0f;
    V3* Xq = &xq[size_t(c) * N];
    for (uint32_t k = 1; k < N; ++k) {
        if (!finite(X[k]) || !finite(Xp[k])) { bad = true; break; }
        nrm[size_t(c) * N + k] = pen[k] > 0.0f ? hitN[k] : outward(X[k], q);
        const V3 mv = X[k] - Xq[k];
        rest = std::max(rest, dot(mv, mv));
    }
    nrm[size_t(c) * N] = nrm[size_t(c) * N + 1];
    if (bad) {
        ++C.bad;
        for (uint32_t k = 1; k < N; ++k) {
            X[k] = X[k - 1] + V3{0.0f, 0.0f, -Ls[k]};
            Xp[k] = X[k];
            nrm[size_t(c) * N + k] = V3{0.0f, -1.0f, 0.0f};
        }
        C.quiet = 0;
        return;
    }

    const float band = C.strandAsleep ? kQuietStrand : kQuietBand;
    if (rest < band * band) {
        C.quiet = uint16_t(std::min<uint32_t>(uint32_t(C.quiet) + 4u, 60000u));
    } else if (touch && rest < kQuietTouch * kQuietTouch) {
        if (C.quiet < 60000) ++C.quiet;
    } else {
        C.quiet = 0;
        for (uint32_t k = 1; k < N; ++k) Xq[k] = X[k];
    }
}

void Hang::Impl::drape(Ctx q, float wetGlobal) {
    const V3 down{0.0f, 0.0f, -1.0f};
    std::fill(hSide.begin(), hSide.end(), uint8_t(0));
    for (uint32_t c = 0; c < G; ++c) {
        Chain& C = ch[c];
        V3* X = &x[size_t(c) * N];
        const float* Ls = &segL[size_t(c) * N];
        X[0] = C.root;

        const float yHead = dot(C.root - q.axisP, q.fwd);
        const float zHead = dot(C.root - q.axisP, q.headUp);
        float backK = C.backFlow ? kBackLean : kBackLean * (1.0f - smooth01((yHead - kFrontY) / 2.0f));
        if (C.backFlow) {
            const float lowFwd = clamp01((yHead + 1.5f) / 3.0f) * clamp01((5.0f - zHead) / 6.0f);
            const float highCrown = clamp01((zHead - 10.5f) / 2.0f) * clamp01((yHead + 2.5f) / 4.0f);
            backK *= 1.0f + 1.2f * std::max(lowFwd, highCrown);
        }
        const V3 back = q.fwd * -backK;

        V3 dir0 = C.dir;
        if (C.backFlow || yHead < kFrontY) {
            const float f = dot(dir0, q.fwd);
            if (f > 0.0f) dir0 = unitOr(dir0 - q.fwd * f, down);
        }
        if (C.backFlow || C.inverted) {
            const float u = dot(dir0, q.headUp);
            if (u > 0.0f) dir0 = unitOr(dir0 - q.headUp * u, down);
        }

        if (q.guard && !C.backFlow && (C.gFront || C.sideSwap)) dir0 = unitOr(lin(q.gOut, V3{C.gSide, -0.25f, -0.45f}), down);
        V3 dcur = dir0;
        float arc = 0.0f;
        for (uint32_t k = 1; k < N; ++k) {
            V3 out = outward(X[k - 1], q);
            if (C.backFlow) {
                const float of = dot(out, q.fwd);
                if (of > 0.0f) out = unitOr(out - q.fwd * of, down);
            }
            dcur = unitOr(dcur * 0.65f + down * 0.35f + out * (0.12f * std::exp(-arc / 10.0f)) + dir0 * (0.25f * std::exp(-arc / 8.0f)) +
                          back * std::exp(-arc / 14.0f), down);
            X[k] = X[k - 1] + dcur * Ls[k];
            arc += Ls[k];
            nrm[size_t(c) * N + k] = out;
        }
        nrm[size_t(c) * N] = nrm[size_t(c) * N + 1];
        for (uint32_t k = 0; k < N; ++k) {
            xp[size_t(c) * N + k] = X[k];
            wet[size_t(c) * N + k] = wetGlobal;
        }
        C.rootPrev = C.root;
        C.quiet = 0;
        C.asleep = false;
        C.wetMean = wetGlobal;
    }
    q.carry = false;
    q.windK = 0.0f;
    q.kick = V3{};
    q.rootA = 1.0f;
    q.helmBack = 0.0f;
    q.slopePush = 1e6f;
    for (int i = 0; i < 40; ++i) {
        std::memcpy(xs.data(), x.data(), x.size() * sizeof(V3));
        for (uint32_t c = 0; c < G; ++c) stepChain(c, q, false);
    }
    std::memcpy(xp.data(), x.data(), x.size() * sizeof(V3));
    std::memcpy(xq.data(), x.data(), x.size() * sizeof(V3));
    for (Chain& C : ch) { C.quiet = 0; C.maxPush = 0.0f; }
}

static void roundCorners(V3* p, uint32_t Q, const V3* prev, uint32_t freeFrom = kMaxQ, float ring = 0.f) {
    const float freeLo = kRoundLo - .216f * ring;
    float threshold = kRoundLo;
    auto sharp = [&](uint32_t row, const V3& u, const V3& v, float& uu, float& vv, float& d) {
        threshold = row >= freeFrom ? freeLo : kRoundLo;
        const float lo2 = threshold * threshold;
        uu = dot(u, u);
        vv = dot(v, v);
        d = dot(u, v);
        return uu > 1e-6f && vv > 1e-6f && !(d > 0.0f && d * d >= lo2 * uu * vv);
    };
    uint32_t first = Q, last = 0;
    uint64_t todo = 0;
    float uu, vv, d;
    for (uint32_t i = prev ? 0u : 1u; i + 1 < Q; ++i)
        if (sharp(i, p[i] - (i ? p[i - 1] : *prev), p[i + 1] - p[i], uu, vv, d)) {
            first = std::min(first, i);
            last = i;
            todo |= 1ull << i;
        }
    if (first == Q) return;
    auto share = [&]() { return kRoundMove * std::min((threshold - d / std::sqrt(uu * vv)) * (1.0f / (kRoundLo - kRoundHi)), 1.0f); };
    auto one = [&](uint32_t i) {
        if (!i) {
            if (!prev || !sharp(0, p[0] - *prev, p[1] - p[0], uu, vv, d)) return;
            p[1] += (p[0] + (p[0] - *prev) * std::sqrt(vv / uu) - p[1]) * (0.5f * share());
            todo |= 7ull;
            return;
        }
        if (!sharp(i, p[i] - p[i - 1], p[i + 1] - p[i], uu, vv, d)) return;
        const float la = std::sqrt(uu), lb = std::sqrt(vv);
        p[i] += (p[i - 1] + (p[i + 1] - p[i - 1]) * (la / (la + lb)) - p[i]) * share();
        todo |= 7ull << (i - 1);
    };
    auto look = [&](uint32_t i) {
        if (!(todo >> i & 1u)) return;
        todo &= ~(1ull << i);
        one(i);
    };
    for (int it = 0; it < kRoundPasses && todo; ++it) {
        first -= first > 0;
        last = std::min(last + 1, Q - 2);
        if (it & 1) for (uint32_t i = last + 1; i-- > first;) look(i);
        else for (uint32_t i = first; i <= last; ++i) look(i);
    }
}

bool Hang::Impl::evalRibbon(uint32_t r, V3* out, bool store, V3* curl) const {
    if (curl) std::fill_n(curl, Q, V3{});
    const Rib& R = rib[r];
    if (R.parent < 0 || !(rOK[r] & 1)) return false;
    if (evReplay && rHasLast[r]) {
        std::copy_n(&rLast[size_t(r) * Q], Q, out);
        return true;
    }
    const V3* A = &anc[size_t(r) * kMaxOver];
    V3 ctl[kMaxCtl];
    const uint32_t nO = R.nO;
    for (uint32_t i = 0; i < nO; ++i) ctl[i] = A[i];
    const V3* drawn = drawHistory ? drawnNodes.data() : x.data();
    const V3* XA = &drawn[size_t(R.c0) * N];
    const V3* XB = &drawn[size_t(R.c1) * N];
    const V3* NA = &nrm[size_t(R.c0) * N];

    const float release = fanRelease * (1.0f - ch[R.c0].clump);
    const float secondary = R.w1 * (1.0f - release);
    const V3 own = A[nO - 1] - (XA[0] * (R.w0 + R.w1 * release) + XB[0] * secondary);
    V3 extra = lin(evHead, R.own);
    if (evWave > 0.0f && evAir > 1.0f) {
        const double cyc = double(R.wF) * 0.9 * time;

        const float amp = evWave * std::min(evAir / 60.0f, 2.0f) * (helm ? 0.5f : 0.84f) * (1.0f - evCalmer * ch[R.c0].clump);
        extra += lin(evHead, R.side0) * (amp * std::sin(R.wPh + 6.2831853f * float(cyc - std::floor(cyc))));
    }
    const size_t cb = size_t(r) * (N - 1);

    const uint8_t* CA = &nClose[size_t(R.c0) * N];
    const uint8_t* CB = &nClose[size_t(R.c1) * N];
    uint8_t near[kMaxCtl];
    for (uint32_t i = 0; i < nO; ++i) near[i] = uint8_t(CA[1] | CB[1]);

    const float wetAmt = ch[R.c0].clump;
    const bool spiral = evCurlIn > .001f && R.wetOk && !R.rev && !tabRing.empty() && R.ring.radius > 0.f;
    const auto curlLoad = spiral ? wet::CurlLoad::forStyle(evCurlIn, wetAmt, evCurl) : wet::CurlLoad{};
    const float ring = curlLoad.radius(1.f) * (1.f - parentShare);
    const float closeRing = curlLoad.gather() * (1.f - parentShare) * (1.f - wetAmt) * (.70f - .35f * R.lock.escape);

    const float lookAmt = hs::wet::LookWet(wetAmt, evGrease);
    const float shapeWet = smooth01(lookAmt);
    const float shapeShare = evShape * (1.f - .25f * shapeWet);
    const float sweepGain = evShape * (1.f - .82f * shapeWet) * evSweep;
    const bool sweepOn = shapeShare > .001f && !tabSweep.empty() && dot(R.sweep.side, R.sweep.side) > .5f;
    const float dryLayer = sweepOn ? R.dryLayer : 0.f;
    const float separation = dryLayer * dryStyle.separation;
    const float looseShare = std::min(1.08f, R.dryWisp);
    const float bundlePull = std::min(.975f, separation * (.84f - .62f * looseShare));
    V3 sweepNormals[kMaxCtl];
    const V3* secondaryNormals = &nrm[size_t(R.c1) * N];
    if (sweepOn) std::fill_n(sweepNormals, nO, NA[0]);
    const bool wetOn = R.wetOk && lookAmt > 1e-3f;
    const float wetK = evCollapse * lookAmt;
    const float freeWet = wetOn && wetAmt > 0.f && !stats.tailBundle && !R.rev ?
        (helm ? 1.f - curlLoad.wave : 1.f) : 0.f;
    const float grip = evWetGrip * wetAmt * freeWet;
    const float cap = std::max(R.wetCrown, wet::Lock::cap(R.uJ));
    const float clJ = std::min(wetK * R.lock.closure(R.uJ, R.uJ14, grip) * (1.f - .86f * grip * cap), 1.f);
    const bool lean = (wetOn && wetK > 1e-3f) || closeRing > .001f;

    const float gather = grip * evCollapse * (.92f - .36f * R.lock.escape);
    if (gather > 0.f) extra *= 1.f - gather;

    const float collect = gather > 0.f && evWayOn ? evWetLock * wetAmt * evCollapse * freeWet *
        smooth01((R.L - R.lenBase) / 9.f) * (1.f - .68f * R.lock.escape) : 0.f;
    const float wetGroup = curlLoad.load * curlLoad.size * smooth01(collect / .90f);
    V3 wetAxis{};
    float across = 0.f;
    if (collect > 0.f) {
        const V3 anchor = evWayIn.point(A[nO - 1]) - V3{0.f, 1.4f, 0.f};
        across = std::clamp(-dot(anchor, R.wetSide), -1.6f, 1.6f);
        wetAxis = lin(evHead, R.wetSide);
    }
    V3 ownW{};
    const V3* XC = XA;
    const V3* XD = XB;
    if (lean) {
        XC = &drawn[size_t(R.wc0) * N];
        XD = &drawn[size_t(R.wc1) * N];
        ownW = A[nO - 1] + lin(evHead, R.toWisp) * (1.0f - clJ) - (XC[0] * (1.0f - R.ww1) + XD[0] * R.ww1);
    }
    for (uint32_t m = 1; m < N; ++m) {
        const size_t ci = cb + (m - 1);
        const uint32_t k0 = ctlK[ci * 2], k1 = ctlK[ci * 2 + 1];
        const V3 pa = XA[k0] + (XA[k0 + 1] - XA[k0]) * ctlT[ci * 2];
        const V3 pb = XB[k1] + (XB[k1 + 1] - XB[k1]) * ctlT[ci * 2 + 1];
        const float g = ctlG[ci];
        float w1 = secondary;
        const V3 ab = pb - pa;
        const float sep2 = dot(ab, ab);
        if (sep2 > R.part0) w1 *= 1.0f - smooth01((sep2 - R.part0) * R.partK);
        if (sweepOn) {
            const V3 na = NA[k0] + (NA[k0 + 1] - NA[k0]) * ctlT[ci * 2];
            const V3 nb = secondaryNormals[k1] + (secondaryNormals[k1 + 1] - secondaryNormals[k1]) * ctlT[ci * 2 + 1];
            sweepNormals[nO - 1 + m] = na + (nb - na) * w1;
        }
        const float loose = helm ? 1.0f : 1.0f + (1.0f - ch[R.c0].clump) * 0.55f * gK[m];
        const float lay = R.lay * (1.f - gather);
        ctl[nO - 1 + m] = pa + ab * w1 + own * ctlF[ci] + extra * (g * loose) + NA[k0 + 1] * (lay * g);
        if (bundlePull > 0.f) {
            V3& point = ctl[nO - 1 + m];
            V3 toward = pa - point;
            const V3 dir = XA[k0 + 1] - XA[k0];
            toward -= dir * (dot(toward, dir) / std::max(1.e-6f, dot(dir, dir)));
            const V3 no = unitOr(sweepNormals[nO - 1 + m], NA[k0 + 1]);
            toward -= no * std::min(0.f, dot(toward, no));
            const float close = smooth01((R.L * gK[m] - 3.f) / 12.f);
            const float local = 1.f - smooth01((dot(toward, toward) - 1.96f) / 7.f);
            point += toward * (bundlePull * close * local);
        }
        if (lean) {
            const float u = R.uJ + (1.f - R.uJ) * gK[m];
            const float cl = std::min(wetK * R.lock.closure(u, ctlU[ci], grip), 1.f);
            const float c = clJ < 0.999f ? clamp01(1.0f - (1.0f - cl) / (1.0f - clJ)) : 1.0f;
            const uint32_t j0 = ctlKw[ci * 2], j1 = ctlKw[ci * 2 + 1];
            const V3 qa = XC[j0] + (XC[j0 + 1] - XC[j0]) * ctlTw[ci * 2];
            const V3 qb = XD[j1] + (XD[j1 + 1] - XD[j1]) * ctlTw[ci * 2 + 1];
            const V3 cd2 = qb - qa;
            float v1 = R.ww1;
            const float sp2 = dot(cd2, cd2);
            if (sp2 > R.wPart0) v1 *= 1.0f - smooth01((sp2 - R.wPart0) * R.wPartK);
            V3 to = qa + cd2 * v1 + ownW * ctlF[ci] - ctl[nO - 1 + m];
            const float to2 = dot(to, to);
            if (to2 > kWetLeanMax * kWetLeanMax) to *= kWetLeanMax / std::sqrt(to2);
            const float coil = closeRing * smooth01((R.L * gK[m] - 1.f) / 8.f);
            ctl[nO - 1 + m] += to * (c + (1.f - c) * coil);
        }
        if (collect > 0.f) {
            const float t = gK[m];
            const float close = smooth01((R.L * t - 2.f - 3.f * cap) / (13.f + 4.f * R.wetHem));
            const V3 point = evWayIn.point(ctl[nO - 1 + m]) - V3{0.f, 1.4f, 0.f};
            const float pull = -dot(point, R.wetSide);
            const float nearLock = 1.f - smooth01((std::abs(pull - across) - 3.6f) / 6.f);
            const float bend = smooth01((t - .20f - .13f * R.wetHem) / .44f);
            const float tipBend = smooth01((t - .64f + .08f * R.wetSkew) / .35f);
            const float wave = R.wetSkew * (2.44f * bend - .68f - 1.59f * tipBend) +
                               (.5f - R.wetHem) * (5.2f * t * (1.f - t) - 1.28f * tipBend);
            const float target = std::lerp(across, std::clamp(pull, -3.6f, 3.6f), (.80f + .065f * tipBend + .10f * wetGroup) * nearLock);
            const float dist = std::clamp(target + wave * evCurl * curlLoad.wave, -3.8f, 3.8f);
            V3 shift = wetAxis * (dist * collect * close);
            const V3 tangent = XA[k0 + 1] - XA[k0];
            shift -= tangent * (dot(shift, tangent) / std::max(dot(tangent, tangent), 1e-6f));
            const V3 no = NA[k0 + 1];
            shift -= no * std::min(0.f, dot(shift, no));
            ctl[nO - 1 + m] += shift;
        }
        near[nO - 1 + m] = uint8_t(CA[k0] | CA[k0 + 1] | CB[k1] | CB[k1 + 1]);
        if (lean) {
            const uint8_t* CC = &nClose[size_t(R.wc0) * N];
            const uint8_t* CD = &nClose[size_t(R.wc1) * N];
            const uint32_t j0 = ctlKw[ci * 2], j1 = ctlKw[ci * 2 + 1];
            near[nO - 1 + m] |= uint8_t(CC[j0] | CC[j0 + 1] | CD[j1] | CD[j1 + 1]);
        }
    }

    if (nO >= 2) {
        const V3 tP = unitOr(A[nO - 1] - A[nO - 2], V3{0.0f, 0.0f, 0.0f});
        const V3 cDir = unitOr(XA[1] - XA[0], tP);
        const float tk = (stats.highTie && !helm ? 0.20f : kTanKeep) * clamp01((dot(tP, cDir) + 0.1f) / 0.45f);
        if (dot(tP, tP) > 0.5f && tk > 0.02f)
            for (uint32_t m = 1; m < N; ++m) {
                const float u = R.L * gK[m];
                const float w = tk * std::exp(-u / kTanBlend);
                if (w < 0.02f) break;
                V3& c = ctl[nO - 1 + m];
                c += (A[nO - 1] + tP * u - c) * w;
            }
    }

    if ((rOK[r] & 16) && parentShare > 0.f && !helm) {
        for (uint32_t m = 1; m < N; ++m) {
            const uint32_t j = nO - 1 + m;
            ctl[j] += (inherited[cb + m - 1] - ctl[j]) * parentShare;
            near[j] = 1;
        }
    }
    const uint8_t* tc = &tabC[size_t(r) * Q * 4];
    const float* tw = &tabW[size_t(r) * Q * 4];
    bool fin = true;
    for (uint32_t i = 0; i < Q; ++i, tc += 4, tw += 4) {
        const V3 v = i < nO ? ctl[i] : ctl[tc[0]] * tw[0] + ctl[tc[1]] * tw[1] + ctl[tc[2]] * tw[2] + ctl[tc[3]] * tw[3];
        fin = fin && std::fabs(v.x) < 1e30f && std::fabs(v.y) < 1e30f && std::fabs(v.z) < 1e30f;
        out[i] = v;
    }
    if (sweepOn && fin) {
        const V3 side = unitOr(lin(evHead, R.sweep.side), V3{});
        const float waves = 1.f + R.dryMix * (dryStyle.waves - 1.f);
        const float lockWaves = std::min(1.5f, separation * waves);
        V3 previous = out[nO - 1];
        const SweepPoint* offsets = &tabSweep[size_t(r) * Q];
        const uint8_t* indices = &tabC[(size_t(r) * Q + nO) * 4];
        const float* weights = &tabW[(size_t(r) * Q + nO) * 4];
        for (uint32_t i = nO; i < Q; ++i, indices += 4, weights += 4) {
            const V3 tangent = out[i + (i + 1 < Q ? 1 : 0)] - previous;
            previous = out[i];
            const V3 no = unitOr(sweepNormals[indices[0]] * weights[0] + sweepNormals[indices[1]] * weights[1] +
                                 sweepNormals[indices[2]] * weights[2] + sweepNormals[indices[3]] * weights[3], NA[0]);
            const SweepPoint& sample = offsets[i];
            V3 bend = side * (waves * sample.across + R.dryWisp * sample.cross) +
                      no * (waves * sample.lift + R.dryWisp * sample.rise);
            if (separation > 0.f) {
                const V3 around = cross(previous - evDryOrigin, evDryAxis);
                const V3 lateral = around * (1.f / std::sqrt(4.f + dot(around, around)));
                const V3 radial = cross(evDryAxis, lateral);
                bend *= 1.f - separation * (.48f - .37f * looseShare);
                bend += (lateral * sample.lockBend + radial * sample.lockOut) * lockWaves;
            }
            bend -= tangent * (dot(bend, tangent) / std::max(1.e-6f, dot(tangent, tangent)));
            bend -= no * std::min(0.f, dot(bend, no));
            out[i] += bend * sweepGain;
        }

        const float lockCut = collect * shapeShare * (.017f + .127f * R.wetHem);
        const float lockSpanInv = 1.f / float(std::max(1u, Q - nO));
        const float ends = 1.f + R.dryMix * (dryStyle.ends - 1.f);

        const float spacing = .26f * R.dryMix * smooth01(4.f * (std::max(dryStyle.ends, dryStyle.flyaways) - 1.f));
        float next = float(Q);
        for (uint32_t i = Q - 1; i > nO; --i) {
            const float rows = float(i - nO);
            const float tier = offsets[i].trim + (offsets[i].lockTrim - offsets[i].trim) * (.85f * dryLayer);
            const float trim = ends * std::max(0.f, tier + offsets[i].stagger * R.dryWisp) * shapeShare * (1.f - .62f * collect) +
                               rows * lockCut * smooth01(rows * lockSpanInv * 1.22f);
            const float row = std::max(float(nO), std::min(float(i) - trim, next - spacing));
            next = row;
            const uint32_t j = std::min(i - 1, uint32_t(row));
            out[i] = out[j] + (out[j + 1] - out[j]) * (row - float(j));
        }
    }

    const bool curlOn = R.wetOk && (wetAmt > 1e-3f || evCurlIn > 1e-3f);
    if (curlOn && fin && (evCurl > 1e-3f || evMess > 1e-3f || evCurlIn > 1e-3f)) {
        const float legacy = spiral ? 0.f : evCurlIn;
        const float kc = hs::wet::CurlAmount(evCurl, wetAmt, legacy) * curlLoad.wave;
        const float km = evMess * wetAmt * (1.f - .46f * grip) * (1.f - .60f * wetGroup);
        const float waterCurl = freeWet * std::max(0.f, kc - hs::wet::CurlAmount(0.f, 0.f, legacy));
        const V3 a = lin(evHead, R.cA), b = lin(evHead, R.cB), mv = lin(evHead, R.mess) * km;

        V3 tq[kMaxQ];
        for (uint32_t i = nO; i < Q; ++i) tq[i] = out[i + 1 < Q ? i + 1 : i] - out[i > 0 ? i - 1 : i];

        const V3* NB = &nrm[size_t(R.c1) * N];
        V3 nCtl[kMaxNodes], nTmp[kMaxNodes];
        nCtl[0] = unitOr(NA[0] + (NB[0] - NA[0]) * R.w1, NA[0]);
        for (uint32_t m = 1; m < N; ++m) {
            const size_t ci = cb + (m - 1);
            const uint32_t k0 = ctlK[ci * 2], k1 = ctlK[ci * 2 + 1];
            const V3 na = NA[k0] + (NA[k0 + 1] - NA[k0]) * ctlT[ci * 2];
            const V3 nb = NB[k1] + (NB[k1 + 1] - NB[k1]) * ctlT[ci * 2 + 1];
            float w1 = secondary;
            const V3 ab = (XB[k1] + (XB[k1 + 1] - XB[k1]) * ctlT[ci * 2 + 1]) - (XA[k0] + (XA[k0 + 1] - XA[k0]) * ctlT[ci * 2]);
            const float sep2 = dot(ab, ab);
            if (sep2 > R.part0) w1 *= 1.0f - smooth01((sep2 - R.part0) * R.partK);
            nCtl[m] = unitOr(na + (nb - na) * w1, NA[k0 + 1]);
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t m = 0; m < N; ++m)
                nTmp[m] = unitOr(nCtl[m > 0 ? m - 1 : 0] + nCtl[m] * 2.0f + nCtl[m + 1 < N ? m + 1 : N - 1], nCtl[m]);
            for (uint32_t m = 0; m < N; ++m) nCtl[m] = nTmp[m];
        }
        const uint8_t* tcw = &tabC[size_t(r) * Q * 4];
        const float* tww = &tabW[size_t(r) * Q * 4];
        const float* t3 = &tabWet[(size_t(r) * Q + nO) * 4];

        const float joinCurl = kc + waterCurl * (R.lock.wave(R.uJ) - 1.f);
        const float kJ = std::min(joinCurl * R.patch * R.uJ, R.cRJ);
        const float jx = kJ * std::cos(R.cPh), jy = kJ * std::sin(R.cPh);

        V3 e1 = unitOr(a, V3{1.0f, 0.0f, 0.0f});
        V3 tPrev = unitOr(cross(e1, b), V3{0.0f, 0.0f, -1.0f});
        for (uint32_t i = nO; i < Q; ++i, t3 += 4) {
            const V3 T = unitOr(tq[i], tPrev);
            const float c = dot(tPrev, T);
            if (c > -0.999f) e1 = e1 - (tPrev + T) * (dot(e1, T) / (1.0f + c));
            e1 = e1 - T * dot(e1, T);
            const float l1 = len(e1);
            e1 = l1 > 1e-4f ? e1 * (1.0f / l1) : unitOr(b - T * dot(b, T), V3{1.0f, 0.0f, 0.0f});
            const V3 e2 = cross(T, e1);
            tPrev = T;
            const float ar = std::sqrt(t3[0] * t3[0] + t3[1] * t3[1]);
            float amplitude = kc;
            if (waterCurl > 0.f && R.L > 1e-4f) {
                const float t = clamp01((arcQ[size_t(r) * Q + i] - R.lenOver) / R.L);

                const float u = R.uJ + (1.f - R.uJ) * t * t;
                const float coherent = 1.f - (.84f - .21f * smooth01((t - .74f) / .26f)) * collect * smooth01(t / .52f);
                amplitude += waterCurl * (R.lock.wave(u) * coherent - 1.f);
            }
            const float kr = ar > 1e-6f ? std::min(amplitude, t3[3] / ar) : amplitude;
            V3 off = e1 * (t3[0] * kr - jx) + e2 * (t3[1] * kr - jy);
            if (curl) curl[i] = e1 * (t3[0] * kr) + e2 * (t3[1] * kr);
            const uint8_t* tci = tcw + size_t(i) * 4;
            const float* twi = tww + size_t(i) * 4;
            auto nAt = [&](uint8_t idx) -> V3 {
                const uint32_t m = idx >= nO ? std::min<uint32_t>(uint32_t(idx) - (nO - 1), N - 1) : 0u;
                return nCtl[m];
            };
            const V3 no = unitOr(nAt(tci[0]) * twi[0] + nAt(tci[1]) * twi[1] + nAt(tci[2]) * twi[2] + nAt(tci[3]) * twi[3], V3{});
            if (ring > 0.f) {
                const size_t row = size_t(r) * Q + i;
                const auto& step = tabRing[row];
                V3 radial = step.dry;
                float gain = curlLoad.size * (1.f - parentShare);
                if (curlLoad.load > 0.f) {
                    const float v = std::max(0.f, arcQ[row] - R.lenOver);
                    const float t = clamp01(v / std::max(R.L, .001f));

                    const float advance = -curlLoad.unwind() * step.winding;
                    const float sn = std::sin(advance), cs = std::cos(advance);
                    radial.x = step.dry.x * cs - step.dry.y * sn;
                    radial.y = step.dry.x * sn + step.dry.y * cs;
                    radial.z *= 1.f - .68f * curlLoad.load;
                    const float along = std::lerp(R.uJ, 1.f, t);
                    const float fall = std::lerp(.22f * R.uJ, 1.f, t);
                    gain = curlLoad.radius(std::lerp(along, fall, smooth01(v / 7.f))) * (1.f - parentShare);
                }
                float room = 1.f;
                if (helm) {
                    const float clear = helmF.sh->zBottom() - helmF.in.point(out[i]).z;
                    room = smooth01((clear - kHelmUnder) / 3.f);
                }
                radial *= gain * room * (1.f - .72f * wetGroup);
                V3 coil = e1 * radial.x + e2 * radial.y;
                if (wetGroup > 0.f) {
                    const V3 side = wetAxis - T * dot(wetAxis, T);
                    coil += (side * step.wetBend + cross(T, side) * step.wetRoll) *
                        (room * wetGroup * (1.f - parentShare));
                }
                off += coil + (no - T * dot(no, T)) * radial.z;
                if (curl) curl[i] += coil;
            }
            const float dn = dot(off, no), n2 = dot(no, no);
            if (n2 > 1e-6f) {
                const float eps = 0.4f * kr * ar + 1e-3f;
                if (dn < eps) {
                    const float push = dn <= -eps ? -dn : (eps - dn) * (eps - dn) / (4.0f * eps);
                    off = off + no * push;
                }
            }
            out[i] += off + mv * t3[2];
        }
    }

    const float recent = std::max(ch[R.c0].handTime, ch[R.c1].handTime);
    const bool followHand = fin && evHandDt > 0.0f && rHasLast[r];
    const float press = std::max(ch[R.c0].press, ch[R.c1].press);
    const bool pressed = fin && !helm && evPress > 0.0f && rHasLast[r];
    if (followHand && store) {
        const float* arc = &arcQ[size_t(r) * Q];
        const V3* was = &rLast[size_t(r) * Q];
        const float fade = smooth01(recent / 0.1f);
        const float retain = 0.027f / (0.027f + evHandDt);
        const float limit = 0.4f + evHandDt * 114.0f;
        for (uint32_t i = nO; i < Q; ++i) {
            const float along = arc[i] - arc[nO - 1];
            if (!(along > 3.0f)) continue;
            const V3 from = evCarry.point(was[i]);
            const V3 prev = from + (evBody.point(was[i]) - from) * smooth01(along / 14.0f);
            const V3 by = prev - out[i];
            const float speed = len(by);
            if (!(speed > 0.003f) || !finite(by)) continue;
            const uint8_t* controls = &tabC[(size_t(r) * Q + i) * 4];
            const auto held = [&](uint32_t idx) {
                const uint32_t m = std::min(idx > nO - 1 ? idx - nO + 1 : 0u, N - 1);
                return (stHit[size_t(R.c0) * N + m] | stHit[size_t(R.c1) * N + m]) & hitHand;
            };
            if (held(controls[1]) || held(controls[2])) continue;
            const float damp = std::max(retain * fade, 1.0f - limit / speed);
            out[i] += by * (damp * smooth01((along - 3.0f) / 10.0f));
        }
    }

    if (evPartner.count && fin) {
        const float* arc = &arcQ[size_t(r) * Q];
        const V3 skull = evHead.point({0.0f, 1.84f, 4.96f});
        const float scale = std::max(0.01f, linScale(evHead));
        V3 prev;
        V3 here = nO < Q ? evPartner.push(out[nO]) : V3{};
        for (uint32_t i = nO; i < Q; ++i) {
            const V3 next = i + 1 < Q ? evPartner.push(out[i + 1]) : V3{};
            V3 by = here * 0.48f + (prev + next) * 0.10f;
            prev = here;
            here = next;
            if (!(dot(by, by) > 1e-10f)) continue;

            const V3 n = out[i] - skull;
            const float d2 = dot(n, n), inward = dot(n, by);
            if (inward < 0.0f && d2 > 1e-6f)
                by -= n * ((inward / d2) * (1.0f - smooth01((std::sqrt(d2) / scale - 7.4f) * 0.65f)));
            out[i] += by * smooth01((arc[i] - arc[nO - 1]) * 0.25f);
        }
    }

    if (evGuard && fin) {
        const float gSide = ch[R.c0].gSide;
        const float gWeight = guardWindWeight(evGuardAirX, gSide);
        if (gWeight > 1e-4f) {
            const V3 hJoin = evHeadIn.point(out[nO - 1]);
            const float xLive = std::max(0.0f, hJoin.x * gSide);
            float arc = 0.0f;
            for (uint32_t i = nO; i < Q; ++i) {
                V3 h = evHeadIn.point(out[i]);
                const V3 h0 = h;
                arc += len(out[i] - out[i - 1]);
                if (guardPush(h, R.gRoot, arc, gSide, gWeight, helm ? -1.0f : xLive, bool(helm), !helm)) out[i] += lin(evHead, h - h0);

            }
        }
    }
    if (fin && !helm) roundCorners(out, Q, rOK[r] & 8 ? &ancPrev[r] : nullptr, nO + 2, ring);

    if (fin && !helm && !evShRib && colN) {
        uint32_t mask = ch[R.c0].bodyMask | ch[R.c1].bodyMask;
        for (; mask; mask &= mask - 1) {
            const uint32_t j = std::countr_zero(mask);
            if (j >= colN) break;
            const Col& col = colsNow[j];
            if (!ownBody(col)) continue;
            const float radius = col.cap.r - 0.22f;
            if (!(radius > 0.0f)) continue;
            const float bound2 = col.reach * col.reach;
            for (uint32_t i = nO + 1; i < Q; ++i) {
                const V3 off = out[i] - col.mid;
                if (dot(off, off) >= bound2) continue;
                const float t = clamp01(dot(out[i] - col.cap.a, col.ab) * col.invL2);
                const V3 v = out[i] - (col.cap.a + col.ab * t);
                const float d2 = dot(v, v);
                if (d2 >= radius * radius) continue;
                const float d = std::sqrt(d2);
                const float over = radius - d;
                out[i] += v * (over * smooth01(over * 2.0f) / std::max(d, 0.35f * radius));
            }
        }
    }

    V3* last = &rLast[size_t(r) * Q];
    const bool limit = evEase > 0.0f && rHasLast[r] && ((evEasing && (ch[R.c0].ease || ch[R.c1].ease)) || rHasLast[r] == 3);

    auto hard = [&](bool count) {
        if (!helm && nO >= 2 && nO < Q) {
            const V3 incoming = out[nO - 1] - out[nO - 2], outgoing = out[nO] - out[nO - 1];
            const float cosA = dot(incoming, outgoing) / std::sqrt(std::max(1e-12f, dot(incoming, incoming) * dot(outgoing, outgoing)));
            if (cosA < 0.5f) {
                const float blend = smooth01((0.5f - cosA) * 2.0f);
                const V3 a = out[0], c = out[nO], chord = c - a;
                const float l2 = dot(chord, chord);

                V3 b = out[nO - 1];
                if (l2 > 1e-6f) {
                    const float t = dot(b - a, chord) / l2;
                    b += chord * (std::clamp(t, 0.25f, 0.75f) - t);
                }
                const V3 mid = (a + c) * 0.5f;
                const V3 dev = b - mid;
                if (dot(dev, dev) > 0.20f * l2)
                    b = mid + dev * std::sqrt(0.20f * l2 / dot(dev, dev));
                for (uint32_t i = 1; i < nO; ++i) {
                    const float t = float(i) / float(nO), s = 1.0f - t;
                    const V3 curve = a * (s * s) + b * (2.0f * t * s) + c * (t * t);
                    out[i] += (curve - out[i]) * blend;
                }
            }
        }
        const float* aq = &arcQ[size_t(r) * Q];
        float worst = 0.0f, longest = 0.0f;
        uint32_t cut = 0;
        for (uint32_t i = 1; i < Q; ++i) {
            const float rest = std::max(aq[i] - aq[i - 1], 0.0f);
            float lim = stats.tailBundle && !helm && i >= nO
                ? rest * 1.40f + 0.18f : rest * kRibbonHard + (i < nO ? kOverHard : kHardSlack);
            const V3 dv = out[i] - out[i - 1];
            float l = len(dv);

            if (i >= nO && l > 7.4f && std::isfinite(l)) {
                const float onset = std::max(7.4f, 1.28f * rest - 0.4f);
                if (l > onset) {
                    const float excess = l - onset;
                    lim = std::min(lim, onset + 0.5f * (excess / (0.5f + excess)));
                }
            }
            if (!(l <= lim)) {
                out[i] = l > lim ? out[i - 1] + dv * (lim / l) : out[i - 1];
                l = l > lim ? lim : 0.0f;
                ++cut;
            }
            if (i < nO) continue;
            longest = std::max(longest, l);
            if (rest >= 0.25f) worst = std::max(worst, l / rest);
        }
        if (evBed && !helm) evBed->drape(out, Q, 0.45f);
        if (count) {
            rSeg[r] = worst;
            rSegU[r] = longest;
            rCut[r] = uint8_t(std::min<uint32_t>(cut, 255u));
        }
    };
    if (!store && (followHand || pressed || limit || (evHold > 0.0f && rPushed[r] && rHasLast[r]))) {
        if (fin) {
            for (uint32_t i = nO; i < Q; ++i) out[i] = last[i];
            hard(false);
        }
        return fin;
    }
    V3 freeLine[kMaxQ];
    if (helm && fin) std::copy_n(out, Q, freeLine);

    uint8_t hst[kMaxQ], hbx[kMaxQ];
    const Helm* const hm = (helm && fin) ? &helmF : nullptr;

    const bool roundContact = fin && !hm && evShRib && Q > nO + 2;
    V3 contact[kMaxQ];
    if (roundContact)
        for (uint32_t i = nO; i < Q; ++i) contact[i] = out[i];
    uint32_t hMoved = 0;
    bool hAfter = false;
    if (hm) {
        HelmetShell::Q hq;
        V3 ps = hm->in.point(out[nO - 1]);
        uint8_t prev = helmSide(*hm, ps, 0, rSide[r], nullptr, hq);
        const uint8_t pbx = helmBox(*hm, ps);
        for (uint32_t i = 0; i < nO; ++i) { hst[i] = prev; hbx[i] = pbx; }
        const uint8_t* HS0 = &hSide[size_t(R.c0) * N];
        const uint8_t* tq = &tabC[(size_t(r) * Q + nO) * 4];
        uint32_t rimAt = 0;
        for (uint32_t i = nO; i < Q; ++i, tq += 4) {
            const V3 e = out[i] - hm->c;
            if (dot(e, e) > hm->r2) { hst[i] = 0; hbx[i] = 0; prev = 0; continue; }
            V3 hx = hm->in.point(out[i]);
            hbx[i] = helmBox(*hm, hx);
            uint8_t was = 0;
            if (!prev) {
                const uint32_t m = tq[1] > nO - 1 ? tq[1] - (nO - 1) : 0;
                was = HS0[m ? std::min<uint32_t>(ctlK[(cb + (m - 1)) * 2] + 1u, N - 1) : 1u];
            }
            const uint8_t sd = helmSide(*hm, hx, prev, was, &ps, hq);
            bool mv = sd && helmKeep(hq, hx, sd, 0.0f) > 0.0f;
            const bool rimOut = prev == 1 && !sd && hx.z < hm->sh->origin().z && !hm->sh->inFace(hx);
            if (rimOut && !rimAt) rimAt = i;
            if (sd != prev && (!sd || !prev) &&
                (rimOut ? helmEdgeRim(*hm, ps, hx) : helmEdge(*hm, ps, hx, sd ? sd : prev)) > 0.0f) {
                mv = true;
                if (sd && hm->sh->query(hx, hq)) helmKeep(hq, hx, sd, 0.0f);
            }
            if (mv) { out[i] = hm->out.point(hx); ++hMoved; }
            hst[i] = sd;
            prev = sd;
            ps = hx;
        }

        if (rimAt && rimAt + 1 < Q) {
            const float* aqR = &arcQ[size_t(r) * Q];

            float lo = 0.0f, hi = 1.0f;
            {
                const V3 pa = hm->in.point(out[rimAt - 1]), pb = hm->in.point(out[rimAt]);
                HelmetShell::Q cq;
                for (int b = 0; b < 5; ++b) {
                    const float mid = 0.5f * (lo + hi);
                    if (helmAsk(*hm, pa + (pb - pa) * mid, cq)) lo = mid;
                    else hi = mid;
                }
            }
            const float aC = aqR[rimAt - 1] + (aqR[rimAt] - aqR[rimAt - 1]) * hi;
            auto share = [&](uint32_t m) {
                const float dA = aqR[m] - aC;
                return dA < 0.0f ? 1.0f - smooth01(-dA / kRimRoundAbove) : 1.0f - smooth01(dA / kRimRoundArc);
            };
            uint32_t first = rimAt, last = rimAt;
            while (first > nO && share(first - 1) > 0.0f) --first;
            while (last + 2 < Q && hst[last + 1] == 0 && share(last + 1) > 0.0f) ++last;
            for (int it = 0; it < kRimRoundIter; ++it) {
                for (uint32_t m = first; m <= last; ++m) {
                    if (m < rimAt && hst[m] != 1) continue;
                    const float wm = share(m);
                    if (!(wm > 0.0f)) continue;

                    const V3 a = hm->in.point(out[m - 1]), b = hm->in.point(out[m + 1]);
                    V3 xs = hm->in.point(out[m]);
                    const float z = xs.z;
                    xs += ((a + b) * 0.5f - xs) * wm;
                    xs.z = z;
                    HelmetShell::Q q;
                    if (helmAsk(*hm, xs, q)) {
                        if (q.r > q.lim) helmKeep(q, xs, 1, 0.0f);
                        else if (q.r < q.flr && q.r > 1e-4f) xs = q.ro + (xs - q.ro) * (q.flr / q.r);
                    } else if (m < rimAt) {
                        continue;
                    }
                    out[m] = hm->out.point(xs);
                }
                V3 ps0 = hm->in.point(out[rimAt - 1]), x0 = hm->in.point(out[rimAt]);
                if (helmEdgeRim(*hm, ps0, x0) > 0.0f) out[rimAt] = hm->out.point(x0);
            }
            hMoved += last - first + 1;
        }
    } else {
        std::memset(hst, 0, Q);
        std::memset(hbx, 0, Q);
    }

    bool held = false;
    auto limitTravel = [&]() {
        for (uint32_t i = nO; i < Q; ++i) {
            const V3 from = evCarry.point(last[i]);
            const V3 dv = out[i] - from;
            const float d2 = dot(dv, dv);
            if (d2 > evEase * evEase) { out[i] = from + dv * (evEase / std::sqrt(d2)); held = true; }
        }
    };
    if (fin && store && limit && gearOnly) limitTravel();
    float bend = 0.0f;
    bool arm = false;
    float slk[kMaxQ];
    V3 pre[kMaxQ];
    for (uint32_t i = 0; i < Q; ++i) { slk[i] = evShSlack; pre[i] = out[i]; }
    bool guardRim = false;
    const Box* bx[kMaxGearBoxes];
    uint32_t nb = 0;
    if (evShRib && fin) {
        const bool doShell = shell && (ch[R.c0].shClose || ch[R.c1].shClose || (lean && (ch[R.wc0].shClose || ch[R.wc1].shClose)));
        uint8_t bi[kMaxGearBoxes];
        if (nGear) {
            static_assert(kMaxGearBoxes == 8);
            uint64_t touch = 0;
            for (uint32_t k = 0; k < N; ++k) {
                uint64_t a, b;
                std::memcpy(&a, &gFace[(size_t(R.c0) * N + k) * kMaxGearBoxes], 8);
                std::memcpy(&b, &gFace[(size_t(R.c1) * N + k) * kMaxGearBoxes], 8);
                touch |= a | b;
            }
            V3 lo = out[nO - 1], hi = lo;
            for (uint32_t i = nO; i < Q; ++i) { lo = vmin(lo, out[i]); hi = vmax(hi, out[i]); }
            for (uint32_t b = 0; b < nGear; ++b) {
                const Box& g = gear[b];
                if (g.os != 0.0f && !(touch >> (8 * b) & 0xffu)) continue;
                if (g.lo.x > hi.x || g.hi.x < lo.x || g.lo.y > hi.y || g.hi.y < lo.y || g.lo.z > hi.z || g.hi.z < lo.z) continue;
                bi[nb] = uint8_t(b);
                bx[nb++] = &g;
            }
        }
        hAfter = nb != 0;
        guardRim = doShell && shFrame.pads && shoulders.wornRim;
        if (doShell || nb) {
            uint8_t hint = shHint[size_t(R.c0) * N + 1];
            V3 nv;
            float deep = 0.0f;
            bool cl;

            auto clearOf = [&](V3& x, const V3& start, float slack, bool* lg = nullptr, float* hh = nullptr) -> bool {
                const V3 was = x;
                const float dep = pushWorn(shFrame, x, evShNeed, slack, nv, hint, cl, lg, hh, kWornUp);
                if (!(dep > 0.0f)) return false;
                const float move = wornMove(dep, nv, was - start);
                if (!(move > 0.0f)) { x = was; return false; }
                if (move < dep) x = was + nv * move;
                if (x.x == was.x && x.y == was.y && x.z == was.z) return false;
                bend = std::max(bend, move);
                return true;
            };

            uint32_t i0 = nO - 1;
            if (hbx[i0]) {
                i0 = Q;
                for (uint32_t i = nO; i < Q; ++i)
                    if (!hbx[i]) { i0 = i; break; }
            }
            const float* aq0 = &arcQ[size_t(r) * Q];
            float aB = i0 < Q ? aq0[i0] : 0.0f;
            if (doShell && i0 < Q) {
                V3 t = out[i0];
                if (i0 >= nO && hm) {
                    float lo = 0.0f, hi = 1.0f;
                    for (int it = 0; it < 5; ++it) {
                        const float mid = 0.5f * (lo + hi);
                        if (helmBox(*hm, hm->in.point(out[i0 - 1] + (out[i0] - out[i0 - 1]) * mid))) lo = mid;
                        else hi = mid;
                    }
                    t = out[i0 - 1] + (out[i0] - out[i0 - 1]) * hi;
                    aB = aq0[i0 - 1] + (aq0[i0] - aq0[i0 - 1]) * hi;
                }
                deep = pushWorn(shFrame, t, evShNeed, 0.0f, nv, hint, cl, nullptr, nullptr, kWornUp);
            }
            for (uint32_t i = nO; i < Q; ++i) slk[i] = std::max(evShSlack, deep - kShellRootSlope * (i0 < Q && i >= i0 ? std::max(0.0f, aq0[i] - aB) : 0.0f));
            uint8_t fc[kMaxGearBoxes] = {0, 0, 0, 0, 0, 0, 0, 0};
            float under[kMaxGearBoxes];
            for (uint32_t b = 0; b < nb; ++b) under[b] = boxIn(*bx[b], ctl[nO - 1], evShNeed);
            const float* aq = &arcQ[size_t(r) * Q];
            const uint8_t* GF = &gFace[size_t(R.c0) * N * kMaxGearBoxes];
            const uint8_t* tq = &tabC[(size_t(r) * Q + nO) * 4];

            const bool sparse = doShell && !nb && !(evShSlack > 0.0f);
            uint8_t pc[kMaxQ] = {};
            const float lipTop = doShell ? shell->chestTop() : 0.0f;
            auto atLip = [&](float h) { return h > lipTop - kChordBelow && h < lipTop + kChordAbove; };
            if (sparse) {
                uint8_t did[kMaxQ] = {};
                auto look = [&](uint32_t i) {
                    const uint8_t* t4 = tq + size_t(i - nO) * 4;
                    did[i] = 1;

                    if (hbx[i] || !(near[t4[0]] | near[t4[1]] | near[t4[2]] | near[t4[3]])) return;
                    const float arcSh = i0 < Q && i >= i0 ? std::max(0.0f, aq[i] - aB) : 0.0f;
                    bool lg;
                    float hh;
                    if (clearOf(out[i], pre[i], std::max(evShSlack, deep - kShellRootSlope * arcSh), &lg, &hh)) did[i] = 2;
                    pc[i] = uint8_t((lg || cl) && atLip(hh));
                };
                for (uint32_t i = nO; i < Q; i += 2) look(i);
                if (((Q - nO) & 1u) == 0) look(Q - 1);
                for (uint32_t i = nO + 1; i + 1 < Q; i += 2)
                    if (did[i - 1] == 2 || did[i + 1] == 2 || pc[i - 1] || pc[i + 1] || hbx[i - 1]) look(i);
            }
            for (uint32_t i = sparse ? Q : nO; i < Q; ++i, tq += 4) {
                const float arc = aq[i] - aq[nO - 1];
                const float arcSh = i0 < Q && i >= i0 ? std::max(0.0f, aq[i] - aB) : 0.0f;
                const bool shHere = doShell && !hbx[i] && (near[tq[0]] | near[tq[1]] | near[tq[2]] | near[tq[3]]);
                if (shHere) {
                    bool lg;
                    float hh;
                    clearOf(out[i], pre[i], std::max(evShSlack, deep - kShellRootSlope * arcSh), &lg, &hh);
                    pc[i] = uint8_t((lg || cl) && atLip(hh));
                }
                if (!nb) continue;

                const uint32_t m = tq[1] > nO - 1 ? tq[1] - (nO - 1) : 0;
                const uint32_t node = m ? std::min<uint32_t>(ctlK[(cb + (m - 1)) * 2] + 1u, N - 1) : 1u;
                const V3 before = out[i];
                uint32_t low = 0;
                for (uint32_t b = 0; b < nb; ++b) {
                    if (!fc[b]) fc[b] = GF[size_t(node) * kMaxGearBoxes + bi[b]];
                    if (gearPush(*bx[b], out[i], evShNeed, std::max(evGearSlack, gearSlack(under[b], arc)), evHeadC, evHeadUp, nv, fc[b]) > 0.0f && fc[b] == 2) low |= 1u << b;
                }
                if (low) {
                    float back = shHere ? pushWorn(shFrame, out[i], evShNeed, std::max(evShSlack, deep - kShellRootSlope * arcSh), nv, hint, cl) : 0.0f;
                    for (uint32_t b = 0; b < nb; ++b)
                        if (!(low >> b & 1u)) back = std::max(back, gearPush(*bx[b], out[i], evShNeed, std::max(evGearSlack, gearSlack(under[b], arc)), evHeadC, evHeadUp, nv, fc[b]));
                    if (back > 0.02f)
                        for (uint32_t b = 0; b < nb; ++b) {
                            const float slack = std::max(evGearSlack, gearSlack(under[b], arc));
                            if (!(low >> b & 1u)) continue;
                            if (!(boxIn(*bx[b], out[i], evShNeed) > slack + headSlack(out[i], evHeadC, evHeadUp) + 0.02f)) continue;
                            fc[b] = 1;
                            gearPush(*bx[b], out[i], evShNeed, slack, evHeadC, evHeadUp, nv, fc[b]);
                        }
                }
                const V3 mvd = out[i] - before;
                const float m2 = dot(mvd, mvd);
                if (m2 > kGearRibbon * kGearRibbon) out[i] = before + mvd * (kGearRibbon / std::sqrt(m2));
            }

            if (doShell) {
                const uint8_t* const tc0 = &tabC[(size_t(r) * Q + nO) * 4];
                uint8_t todo[kMaxQ + 1];
                {
                    const uint8_t* tc = tc0;
                    for (uint32_t i = nO; i < Q; ++i, tc += 4)
                        todo[i] = uint8_t(!hbx[i] && (near[tc[0]] | near[tc[1]] | near[tc[2]] | near[tc[3]]) && (pc[i] | pc[i - 1]));
                    todo[Q] = 0;
                }
                for (int sweep = 0; sweep < kChordSweeps; ++sweep) {
                    bool any = false;
                    uint8_t next[kMaxQ + 1] = {};
                    for (uint32_t i = nO; i < Q; ++i) {
                        if (!todo[i]) continue;
                        const bool fixedUp = i - 1 < nO || hbx[i - 1];
                        for (const float f : {0.5f, 0.25f, 0.75f}) {
                            const float am = aq[i - 1] + (aq[i] - aq[i - 1]) * f;
                            const float arcSh = i0 < Q && i >= i0 ? std::max(0.0f, am - aB) : 0.0f;
                            const V3 m0 = out[i - 1] + (out[i] - out[i - 1]) * f;
                            if (hbx[i - 1] && hm && helmBox(*hm, hm->in.point(m0))) continue;
                            V3 m = m0;
                            const V3 start = pre[i - 1] + (pre[i] - pre[i - 1]) * f;
                            if (!clearOf(m, start, std::max(evShSlack, deep - kShellRootSlope * arcSh))) {
                                if (f == 0.5f && !cl) break;
                                continue;
                            }
                            const V3 dm = m - m0;
                            if (!fixedUp) {
                                out[i - 1] += dm;
                                out[i] += dm;
                            } else {
                                out[i] += dm * (1.0f / f);
                            }
                            if (!fixedUp) next[i - 1] = 1;
                            next[i] = 1;
                            if (i + 1 < Q) next[i + 1] = 1;
                            any = true;
                        }
                    }
                    if (!any) break;
                    for (uint32_t i = nO; i < Q; ++i) todo[i] = uint8_t(next[i] && !hbx[i]);
                }

                if (hm && !nb) {
                    constexpr float maxMove = 0.85f;
                    for (uint32_t i = nO; i < Q; ++i) {
                        if (hst[i] || (!hbx[i] && i != i0)) continue;
                        V3 p = out[i];
                        float hh;
                        const float d = pushWorn(shFrame, p, evShNeed, evShSlack, nv, hint, cl, nullptr, &hh);
                        if (d <= 0.0f || !atLip(hh)) continue;
                        HelmetShell::Q hq;
                        if (d > maxMove) p = out[i] + nv * maxMove;
                        if (helmAsk(*hm, hm->in.point(p), hq)) {
                            TorsoShell::Q q;
                            if (!shell->query(shFrame, out[i], q, hint) || !(q.R > q.r)) continue;

                            const float reach = std::min(maxMove, 1.5f * d);
                            p = out[i] + q.dir * std::min(reach, q.R - q.r);
                            if (helmAsk(*hm, hm->in.point(p), hq)) continue;
                            float lo = 0.0f, hi = 1.0f;
                            for (int j = 0; j < 4; ++j) {
                                const float u = (lo + hi) * 0.5f;
                                const V3 dir = q.dir * (1.0f - u) + nv * u;
                                const V3 test = out[i] + dir * (reach / std::max(0.1f, len(dir)));
                                if (helmAsk(*hm, hm->in.point(test), hq)) hi = u;
                                else { lo = u; p = test; }
                            }
                        }
                        out[i] = p;
                    }
                }
            }
        }
    }

    if (fin && evShRib && nSleeves) {
        uint32_t mask = (ch[R.c0].sleeveMask | ch[R.c1].sleeveMask) & ((1u << nSleeves) - 1u);
        for (; mask; mask &= mask - 1) {
            const Col& col = colsNow[std::countr_zero(mask)];
            const float radius = col.cap.r + evShNeed + 0.18f;
            const float bound = col.reach + 3.0f;
            bool prevNear = false;
            for (uint32_t i = nO; i < Q; ++i) {
                const V3 off = out[i] - col.mid;
                const bool close = dot(off, off) < bound * bound;
                V3 normal;
                float dep;
                if (close && !hbx[i]) arm |= pushOut(out[i], col, radius, dep, normal);
                if ((close || prevNear) && i > nO && !hbx[i] && !hbx[i - 1]) {
                    V3 mid = (out[i] + out[i - 1]) * 0.5f;
                    if (pushOut(mid, col, radius, dep, normal)) {
                        arm = true;
                        out[i - 1] += normal * dep;
                        out[i] += normal * dep;
                    }
                }
                prevNear = close;
            }
        }
    }
    if (roundContact) {
        V3 projected[kMaxQ];
        for (uint32_t i = nO; i < Q; ++i) projected[i] = contact[i] = out[i] - contact[i];
        for (uint32_t i = nO; i < Q; ++i) {
            const V3 push = projected[i];
            const float d2 = dot(push, push);
            if (d2 < 0.0064f) continue;
            const float inv = 1.0f / d2;
            const float ramp = smooth01((d2 - 0.0064f) * 12.0f);
            for (uint32_t k = std::max(nO, i > 2 ? i - 2 : 0u); k < std::min(Q, i + 3); ++k) {
                if (k == i || dot(push, contact[k]) < -0.01f) continue;
                const float share = k + 1 == i || i + 1 == k ? 0.62f : 0.20f;
                const float got = dot(push, contact[k]) * inv;
                const float travel = std::max(0.0f, share - got) * ramp;
                if (travel <= 0.0f) continue;
                const float weight = std::min(travel, 1.75f / std::sqrt(d2));
                const V3 extraPush = push * weight;
                out[k] += extraPush;
                contact[k] += extraPush;
            }
        }
    }
    uint32_t lastHeld = nO - 1;
    if (bend > 0.f || (hm && ring > 0.f)) {
        for (uint32_t i = Q; i-- > nO;)
            if (hst[i] || hbx[i]) { lastHeld = i; break; }
    }

    const float contactRing = hm ? ring : ring * wetGroup;
    const uint32_t freeCoil = contactRing > 0.f ? lastHeld + 3 : kMaxQ;
    if (bend > 0.0f) {
        const uint32_t from = lastHeld;

        auto strength = [&](float move) { return hm ? smooth01(move * 2.0f) : 1.0f; };
        auto smooth = [&](float weight) {
            V3* const raw = contact;
            if (weight < 1.0f) std::copy(out + from + 1, out + Q, raw + from + 1);
            const float* aq = &arcQ[size_t(r) * Q];
            for (uint32_t i = from + 1; i < Q; ++i) {
                const float room = kWornJoin * (aq[i] - aq[from]);
                const V3 way = out[i] - pre[i];
                const float d2 = dot(way, way);
                if (d2 > room * room) out[i] = pre[i] + way * (room / std::sqrt(d2));
            }
            if (from + 2 < Q) roundCorners(out + from, Q - from, from ? &out[from - 1] : nullptr, freeCoil - from, contactRing);
            if (weight < 1.0f)
                for (uint32_t i = from + 1; i < Q; ++i) out[i] = raw[i] + (out[i] - raw[i]) * weight;
        };
        const float weight = strength(bend);
        smooth(weight);
        if (shell) {
            uint8_t hint = shHint[size_t(R.c0) * N + 1];
            V3 nv;
            bool cl;
            float more = 0.0f;
            for (uint32_t i = from + 1; i < Q; ++i) {
                V3 x = out[i];
                const float dep = pushWorn(shFrame, x, evShNeed, slk[i], nv, hint, cl, nullptr, nullptr, kWornUp);
                if (!(dep > 0.0f)) continue;
                const float move = weight * std::min(wornMove(dep, nv, out[i] - pre[i]), kWornAgain);
                if (!(move > 0.0f)) continue;
                out[i] += nv * move;
                more = std::max(more, move);
            }
            if (more > 0.0f) smooth(strength(more));
        }
    }

    uint8_t* load = store ? &rimLoad[size_t(r) * Q] : nullptr;
    if (load) std::fill_n(load, Q, uint8_t(0));
    auto clearRim = [&]() {
        const float scale = shFrame.s;
        const V3 axis = neckAxis * (1.0f / scale);
        const float* width = &halfW[size_t(r) * Q];
        const float* arc = &arcQ[size_t(r) * Q];
        uint8_t hint = shHint[size_t(R.c0) * N + 1];
        const float fade = 1.0f - smooth01(evShSlack / scale);
        auto band = [&](V3 p) {
            const V3 v = p - neckOrigin;
            const float h = dot(v, axis);
            return smooth01(std::min((h + 14.0f) * 0.20f, (7.0f - h) * 0.33f));
        };
        auto touchesHelmet = [&](const V3& p) {
            if (!hm) return false;
            HelmetShell::Q q;
            return helmAsk(*hm, hm->in.point(p), q) && !q.open;
        };
        float before = band(out[nO - 1]);
        for (uint32_t i = nO; i < Q; ++i) {
            const float after = band(out[i]);
            const float extent = std::max(before, after);
            before = after;
            if (extent <= 0 || touchesHelmet(out[i])) continue;
            const bool free = i > nO && !touchesHelmet(out[i - 1]);
            const float across = shoulders.on ? dot(out[i] - shoulders.center, shoulders.across) : 0.0f;
            const float travel = rimTravel[across < 0] * smooth01((std::fabs(across) - 4.0f) * 0.16f);
            const float extra = std::min(0.62f * scale, 0.34f * scale + std::max(width[i - 1], width[i]) * rThin[r] * rimWidth) + travel * scale;
            auto check = [&](float f) {
                V3 p = out[i - 1] + (out[i] - out[i - 1]) * f;
                const float w = band(p) * fade;
                if (!(w > 0.0f)) return false;
                const V3 start = pre[i - 1] + (pre[i] - pre[i - 1]) * f;
                const V3 taken = p - start;
                V3 normal;
                bool close;
                const float slack = hm ? evShSlack : slk[i - 1] + (slk[i] - slk[i - 1]) * f;
                float d = pushWorn(shFrame, p, evShNeed + extra * w, slack, normal, hint, close, nullptr, nullptr, kWornUp);

                if (travel > 0.05f && (f == 1.0f || f == 0.5f)) {
                    V3 fixed = start + taken, n;
                    bool nearFixed;
                    const float blend = smooth01((travel - 0.05f) * 4.0f);
                    const float dep = shell->push(shFrame, fixed, evShNeed + 0.46f * scale * w, slack, n, hint, nearFixed, nullptr, nullptr, kWornUp);
                    close |= nearFixed;
                    if (dep * blend > d && (d <= 0.0f || dot(n, normal) > 0.0f)) {
                        d = dep * blend;
                        normal = n;
                    }
                }
                if (!(d > 0)) return close;
                auto room = [&](uint32_t j) {
                    return kWornJoin * (arc[j] - arc[nO - 1]) - dot(out[j] - pre[j], normal);
                };
                const float available = f < 1.0f ? std::min(room(i), room(i - 1)) : room(i);
                float shift = w * std::min({hm ? d : wornMove(d, normal, taken), (hm ? 0.86f : 1.1f) * scale, available});
                if (hm && !free && f < 1.0f) shift = std::min(shift / f, 0.86f * scale);
                if (hm && shift > 0.0f && (touchesHelmet(out[i] + normal * shift) ||
                    (free && f < 1.0f && touchesHelmet(out[i - 1] + normal * shift)))) return true;

                for (uint32_t b = 0; b < nb && shift > 0.0f; ++b) {
                    auto avoid = [&](const V3& point) {
                        const Box& gearBox = *bx[b];
                        const float nearBy = boxIn(gearBox, point, evShNeed + shift);
                        if (nearBy <= 0.0f) return;
                        if (boxIn(gearBox, point + normal * shift, evShNeed) > boxIn(gearBox, point, evShNeed))
                            shift = std::max(0.0f, shift - nearBy);
                    };
                    avoid(out[i]);
                    if (f < 1.0f) {
                        if (free) avoid(out[i - 1]);
                        avoid(start + taken);
                    }
                }
                if (shift > 0) {
                    const V3 delta = normal * shift;
                    if (free && f < 1.0f) out[i - 1] += delta;
                    out[i] += delta;
                    bend = std::max(bend, shift);
                    if (load) {
                        const uint8_t strength = uint8_t(255.0f * smooth01(shift * 5.0f / scale));
                        load[i] = std::max(load[i], strength);
                        if (free && f < 1.0f) load[i - 1] = std::max(load[i - 1], strength);
                    }
                }
                return true;
            };
            const bool close = check(1.0f);
            if (!free && !hm) continue;
            const V3 span = out[i] - out[i - 1];
            if (dot(span, span) < 1.44f * scale * scale) continue;
            if (check(0.5f) || close || hm) {
                check(0.25f);
                check(0.75f);
            }
        }
    };
    if (guardRim && !hm) clearRim();
    if (fin && store) {
        if (limit && !gearOnly) limitTravel();
        if (bend > 0.0f || rPushed[r]) {
            V3* was = &rPush[size_t(r) * Q];
            const bool hold = evHold > 0.0f && !held && rHasLast[r] == 1;
            const float most = evHold + (arm ? 1.5f * evArm : 0.0f);
            bool any = false;
            for (uint32_t i = nO; i < Q; ++i) {
                V3 way = out[i] - pre[i];
                if (hold) {
                    const V3 w = lin(evBody, was[i]), dv = way - w;
                    const float d2 = dot(dv, dv);
                    if (d2 > most * most) { way = w + dv * (most / std::sqrt(d2)); out[i] = pre[i] + way; }
                }
                was[i] = way;
                any |= dot(way, way) > 1e-8f;
            }
            rPushed[r] = any;
        }
    }
    if (hm) {
        if (Q > nO + 1) {
            V3 soft[kMaxQ];
            std::copy_n(out, Q, soft);
            roundCorners(soft, Q, nullptr, freeCoil, ring);
            for (uint32_t j = 1; j + 1 < Q; ++j) {
                const V3 d = soft[j] - out[j];
                if (dot(d,d) < 1.e-9f) continue;
                V3 x = hm->in.point(soft[j]);
                HelmetShell::Q sq;
                if (helmAsk(*hm, x, sq)) {
                    uint8_t side = hst[j];
                    if (!side) {
                        side = hst[j-1] ? hst[j-1] : hst[j+1];
                        if (!side) continue;
                    }
                    helmKeep(sq, x, side, 0.f);
                    if (side == 1 && sq.r > 1.e-4f && sq.r < sq.flr)
                        x = sq.ro + (x - sq.ro) * (sq.flr / sq.r);
                } else if (hst[j]) {
                    continue;
                }
                out[j] = hm->out.point(x);
                if (store && j >= nO && rPushed[r]) rPush[size_t(r)*Q+j] = out[j] - pre[j];
                ++hMoved;
            }
        }
    }

    if (hm) {
        for (uint32_t i = nO; i < Q; ++i) {
            if (hst[i] != 1 && hst[i - 1] != 1) continue;
            V3 p = hm->in.point(out[i]);
            HelmetShell::Q q;
            if (!helmAsk(*hm, p, q)) continue;
            if (!q.open) {
                if (hst[i] != 1 || p.z > hm->sh->origin().z + 1.0f || p.y > q.ro.y + 1.0f) continue;
                const float tight = std::clamp(1.0f - (q.lim - q.flr), 0.0f, 1.0f);
                q.lim = std::max(0.0f, q.lim - 0.65f * tight);
            }
            hst[i] = 1;
            if (helmKeep(q, p, 1, 0.0f) > 0.0f) {
                out[i] = hm->out.point(p);
                if (store && rPushed[r]) rPush[size_t(r) * Q + i] = out[i] - pre[i];
                ++hMoved;
            }
        }
    }
    if (guardRim && hm && !held) {
        hard(false);
        clearRim();
        if (store && rPushed[r])
            for (uint32_t i = nO; i < Q; ++i) rPush[size_t(r) * Q + i] = out[i] - pre[i];
    }

    if (pressed && store && !held && rHasLast[r] == 1) {
        const float* arc = &arcQ[size_t(r) * Q];
        rPress[r] = press > 0.0f ? kPressTime : std::max(0.0f, rPress[r] - evPressDt);
        const float most = rPress[r] > 0.0f ? evPress / std::max(smooth01(rPress[r] / kPressTime), 0.4f) : 1e9f;
        bool late = false;
        for (uint32_t i = nO; i < Q; ++i) {
            const size_t at = size_t(r) * Q + i;
            const float along = arc[i] - arc[nO - 1];
            const V3 head = evCarry.point(last[i]);
            const V3 from = head + (evBody.point(last[i]) - head) * smooth01(along / 14.0f);
            V3 go = stillMove(out[i] - from, rBy[at], rTurn[at], false, most);
            const float l = len(go);
            if (l > most) { go = go * (most / l); late = true; }
            if (finite(go)) out[i] += (from + go - out[i]) * smooth01(along / 3.0f);
        }
        if (late) rPress[r] = std::max(rPress[r], 1e-3f);
    } else if (store) {
        rPress[r] = 0.0f;
        std::fill_n(&rTurn[size_t(r) * Q], Q, uint8_t(0));
    }

    if (evTop > 0.0f && !pressed && store && !held && rHasLast[r] == 1) {
        const float* arc = &arcQ[size_t(r) * Q];
        for (uint32_t i = nO; i < Q; ++i) {
            const float along = arc[i] - arc[nO - 1];
            const V3 head = evCarry.point(last[i]);
            const V3 from = head + (evBody.point(last[i]) - head) * smooth01(along / 14.0f);
            const V3 go = out[i] - from;
            const float l2 = dot(go, go);
            if (l2 > evTop * evTop && finite(from)) out[i] = from + go * (evTop / std::sqrt(l2));
        }
    }

    if (!helm && store && !rWayOk.empty()) rWayOk[r] = 0;
    if (helm && fin && !rWayOk.empty()) {
        V3* free0 = &rFree[size_t(r) * Q];
        V3* way = &rWay[size_t(r) * Q];
        V3* late = &rLate[size_t(r) * Q];
        const bool go = rWayOk[r] && rHasLast[r] == 1 && !held && evWayOn && evPressDt > 0.0f;
        if (store) {
            const float keep = go ? std::exp(-evPressDt / kWayEase) : 0.0f;
            for (uint32_t i = 1; i < Q; ++i) {
                const V3 f = evWayIn.point(freeLine[i]), w = evWayIn.point(out[i]) - f;
                if (go && finite(w)) {
                    const V3 by = w - way[i];
                    const float l = len(by);
                    const float free1 = kWaySpeed * evPressDt + kWayShare * (len(f - free0[i]) + len(evBody.point(last[i]) - evCarry.point(last[i])));
                    if (l > free1) late[i] -= by * ((l - free1) / l);
                    late[i] *= keep;
                    const float ll = len(late[i]);
                    if (ll > kWayMost) late[i] *= kWayMost / ll;
                } else {
                    late[i] = {};
                }
                free0[i] = f;
                way[i] = w;
            }
            rWayOk[r] = 1;
        }
        for (uint32_t i = 1; i < Q; ++i)
            if (dot(late[i], late[i]) > 1e-8f) out[i] += lin(evHead, late[i]);
    }
    if (fin && store) {
        hard(true);
        hAfter = hAfter || held || rCut[r] != 0;
        std::copy_n(out, Q, last);
        rHasLast[r] = held ? 3 : 1;
    } else if (fin) {
        hard(false);
    }
    if (store) {
        uint8_t* hc = &rHelm[size_t(r) * 3];
        hc[0] = hc[1] = hc[2] = 0;
        if (hm) {
            hc[0] = hst[nO - 1] == 1;
            hc[1] = uint8_t(std::min<uint32_t>(hMoved, 255u));
            uint32_t bad = 0;
            HelmetShell::Q hq;
            for (uint32_t i = nO; hAfter && i < Q; ++i) {
                if (!hst[i]) continue;
                const V3 hx = hm->in.point(out[i]);
                if (helmAsk(*hm, hx, hq) && helmWrong(hq, hst[i]) > kHelmWrong) ++bad;
            }
            hc[2] = uint8_t(std::min<uint32_t>(bad, 255u));
        }
    }
    return fin;
}

void Hang::step(const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp, const HangParams& p,
                const FrameInput& in, const HangPose& pose) {
    Impl& d = *d_;
    const trace::AtExit traced([&d] { if (!d.split) trace::Line("hang", trace::Sum(d.x), trace::Sum(d.xp), trace::Sum(d.wet)); });
    ++d.calls;
    const StepPlan& plan = sim.stepPlan();
    d.evReplay = plan.mode == StepPlan::kNone;
    if (d.evReplay) {
        d.evCarry = M34{};
        d.evBody = M34{};
        return;
    }
    const bool fixedOn = sp.fixedStep > 0.0f;
    Params q = sp;
    if (fixedOn) q.holdRepeatedPoses = false;
    auto keepFrom = [&]() {
        d.fixFrom = pose;
        d.fixGearFromN = std::min<uint32_t>(pose.gear ? pose.gearCount : 0u, kMaxGearBoxes);
        for (uint32_t i = 0; i < d.fixGearFromN; ++i) d.fixGearFrom[i] = pose.gear[i];
        d.fixHave = fixedOn;
    };

    auto keepSolved = [&](const HangPose& at) {
        d.solvedOn = true;
        d.solvedHead = at.head;
        d.solvedTorso = at.torso;
        d.solvedShape = at.shapeBone;
    };
    if (plan.mode != StepPlan::kFixed || !d.fixHave) {
        d.fixedNow = false;
        d.aheadOn = false;
        stepAt(sim, mats, plan.dt > 0.0f ? plan.dt : dt, q, p, in, pose);
        keepSolved(pose);
        keepFrom();
        return;
    }
    const float f = plan.f;
    HangPose v = pose;
    const HangPose& a = d.fixFrom;
    v.head = lerpPose(a.head, pose.head, f);
    if (a.hasTorso && pose.hasTorso) v.torso = lerpPose(a.torso, pose.torso, f);
    v.shapeBone = lerpPose(a.shapeBone, pose.shapeBone, f);
    for (int b = 0; b < TorsoShell::kBones; ++b) v.shellBones[b] = lerpPose(a.shellBones[b], pose.shellBones[b], f);
    if (pose.gear && pose.gearCount && pose.gearCount == d.fixGearFromN) {
        for (uint32_t i = 0; i < pose.gearCount && i < kMaxGearBoxes; ++i) {
            const GearBox& g0 = d.fixGearFrom[i];
            const GearBox& g1 = pose.gear[i];
            GearBox& g = d.fixGearV[i];
            g = g1;
            if (len(g1.c - g0.c) > 30.0f) continue;
            g.c = lerpV(g0.c, g1.c, f);
            for (int e = 0; e < 3; ++e) g.ax[e] = unitOr(lerpV(g0.ax[e], g1.ax[e], f), g1.ax[e]);
            g.half = lerpV(g0.half, g1.half, f);
        }
        v.gear = d.fixGearV;
    }
    for (int i = 0; i < 4; ++i)
        if (a.sleeves[i].r > 0.0f && pose.sleeves[i].r > 0.0f) v.sleeves[i] = lerpCapsule(a.sleeves[i], pose.sleeves[i], f);
    if (a.shoulders.on && pose.shoulders.on) {
        v.shoulders.center = lerpV(a.shoulders.center, pose.shoulders.center, f);
        v.shoulders.across = lerpV(a.shoulders.across, pose.shoulders.across, f);
        v.shoulders.up = lerpV(a.shoulders.up, pose.shoulders.up, f);
        for (int i = 0; i < 2; ++i) v.shoulders.move[i] = lerpV(a.shoulders.move[i], pose.shoulders.move[i], f);
    }
    FrameInput vin = in;
    if (sim.stepColliders()) vin.colliders = sim.stepColliders();

    const int split = sp.fixedStep > 0.0f ? std::clamp(int(std::ceil(plan.h / sp.fixedStep - 1e-3f)), 1, 4) : 1;
    const float hh = plan.h / float(split);
    q.maxDt = hh * 1.001f;
    q.minDt = std::min(q.minDt, hh);

    if (plan.span > 0.0f) {
        const float inv = 1.0f / plan.span;
        d.aheadH = (trans(pose.head) - trans(a.head)) * inv;
        const M34& t1 = (pose.hasTorso && finiteM(pose.torso)) ? pose.torso : pose.head;
        const M34& t0 = (a.hasTorso && finiteM(a.torso)) ? a.torso : a.head;
        d.aheadT = (trans(t1) - trans(t0)) * inv;
        d.aheadOn = finite(d.aheadH) && finite(d.aheadT);
    }
    d.fixedNow = true;
    stepAt(sim, mats, float(plan.k) * plan.h, q, p, vin, v);
    d.fixedNow = false;
    d.aheadOn = false;
    keepSolved(v);
    keepFrom();
}

HangPose Hang::drawnPose(const HangPose& now) const {
    const Impl& d = *d_;
    HangPose w = now;
    if (d.solvedOn) {
        w.head = d.solvedHead;
        if (w.hasTorso) w.torso = d.solvedTorso;
        w.shapeBone = d.solvedShape;
    }
    return w;
}

void Hang::stepAt(const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp, const HangParams& p,
                  const FrameInput& in, const HangPose& pose) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    (void)mats;
    Impl& d = *d_;
    if (!d.ok) return;
    const Layout& L = sim.layout();
    if (L.strands != d.S || L.points != d.P || !finiteM(pose.head)) return;
    auto done = [&]() { d.stats.msStep = std::chrono::duration<float, std::milli>(clk::now() - t0).count(); };
    const uint32_t N = d.N, K = d.K, G = d.G;
    const float dtRaw = std::isfinite(dt) ? std::clamp(dt, 0.0f, 10.0f) : 0.0f;
    const float dtIn = std::min(dtRaw, 0.25f);
    d.parallel = p.parallel;
    const bool fresh = d.needDrape || !d.stepped;

    const bool styleMoved = d.dryStyle.advance(p, dtIn, fresh || !d.pPrevSet) &&
        !d.stats.tailBundle && !d.helm && !sim.helmetActive() && std::max(in.wetness, in.grease) < .42f;

    const float target = clamp01(std::isfinite(p.length) ? p.length : 0.0f);
    const float varTarget = clamp01(std::isfinite(p.variation) ? p.variation : 0.0f);
    if (fresh) {
        d.lengthNow = target;
        d.variationNow = varTarget;
    } else {
        const float mv = std::max(p.lengthEase, 0.0f) * dtIn;
        d.lengthNow += std::clamp(target - d.lengthNow, -mv, mv);
        d.variationNow += std::clamp(varTarget - d.variationNow, -mv, mv);
    }
    const float taperIn = clamp01(std::isfinite(p.taper) ? p.taper : 0.0f);
    if (d.tabRing.empty() && !d.stats.tailBundle && std::isfinite(in.curl) && in.curl > .001f) {
        d.tabRing.resize(size_t(K) * d.Q);
        d.built = false;
    }
    bool tablesMoved = false;
    if (!d.built || d.lengthNow != d.keyLen || p.endZ != d.keyEndZ || p.ragged != d.keyRagged || p.width != d.keyWidth ||
        p.spread != d.keySpread || d.variationNow != d.keyVar || taperIn != d.keyTaper) {
        d.rebuild(p);
        ++d.uvVer;
        tablesMoved = true;
    }

    const TorsoShell* sh = (p.shell && pose.shell && pose.shell->ok()) ? pose.shell : nullptr;
    TorsoShell::Pose shNow;

    d.shFrame.ov = (sh && pose.cape && pose.cape->on(sh->id())) ? pose.cape : nullptr;
    if (sh) {
        sh->pose(pose.shellBones, shNow);
        sh->frame(shNow, d.shFrame);
        if (!d.shFrame.ok) sh = nullptr;
    }
    if (!sh) d.shFrame.ov = nullptr;
    d.shell = sh;
    d.shoulders = pose.shoulders;
    if (sh && pose.shoulders.wornRim) {
        d.neckOrigin = trans(pose.shellBones[4]);
        d.neckAxis = unitOr(d.neckOrigin - trans(pose.shellBones[3]), V3{0, 0, 1});
        d.rimWidth = std::isfinite(pose.widthScale) ? std::max(0.0f, pose.widthScale) : 0.0f;
        for (int side = 0; side < 2; ++side)
            d.rimTravel[side] = pose.shoulders.on ? std::clamp(0.36f * (len(pose.shoulders.move[side]) / d.shFrame.s - 0.42f), 0.0f, 0.80f) : 0.0f;
    }
    const bool capeNow = d.shFrame.ov != nullptr;
    const uint32_t capeMove = capeNow ? d.shFrame.ov->moveSerial() : 0;
    const bool capeMoved = capeNow && d.capeOn && capeMove != d.capeMove;
    const bool capeTurn = capeNow != d.capeOn;
    const uint32_t shId = sh ? sh->id() : 0;

    d.parentShare = 0.f;
    constexpr float kTransferEnd = .16f;
    if (sp.motionPreview && d.lengthNow < kTransferEnd && !d.split && !d.stats.tailBundle &&
        !sim.helmetActive() && sim.stats().resting < .01f && !sim.hasHelmetShell() &&
        L.points <= kMaxQ && (!std::isfinite(in.waterZ) || trans(pose.head).z > in.waterZ + 24.f) &&
        std::isfinite(in.wetness) && std::isfinite(in.grease)) {
        const float cut = .5f * kFadeIn;
        d.parentShare = (1.f - smooth01((d.lengthNow - cut) / (kTransferEnd - cut))) *
            clamp01(1.f - 10.f * std::max(in.wetness, in.grease));
        if (d.parentShare > 0.f) d.inherited.resize(size_t(K) * (N - 1));
    }

    {
        const std::vector<uint8_t>& ms = sim.shellSides();
        const size_t mainP = sim.layout().points;
        const uint8_t* mainSides = (p.helmet && sim.hasHelmetShell() && ms.size() == size_t(sim.layout().strands) * mainP) ? ms.data() : nullptr;

        auto one = [&](uint32_t r) {
            Impl::Rib& R = d.rib[r];
            if (R.parent < 0) return;
            V3* A = &d.anc[size_t(r) * kMaxOver];

            const int jp = R.rev ? int(R.ja) + 1 : int(R.ja) - 1;
            const bool before = jp >= 0 && jp < int(sim.layout().points);
            const bool inherit = d.parentShare > 0.f && R.lenBase > .1f && R.endPoint < mainP &&
                (R.rev ? R.endPoint < R.jb : R.endPoint > R.jb);
            V3 pts[kMaxQ];
            sim.drawnCentresWorld(uint32_t(R.parent), before ? uint32_t(jp) : uint32_t(R.ja),
                inherit ? R.endPoint : R.jb, pts);
            for (uint32_t i = 0; i < R.nO; ++i) {
                A[i] = pts[i + (before ? 1 : 0)];
                R.crown[i] = sim.crownWidth(size_t(R.parent), R.rev ? R.ja - i : R.ja + i);
            }
            bool fin = true;
            for (uint32_t i = 0; i < R.nO; ++i) fin = fin && finite(A[i]);
            uint8_t f = fin ? 1 : 0;
            if (fin) {
                const uint32_t par = uint32_t(R.parent);

                const bool cut = R.losesStart && !sim.keptFollow() && !sim.helmetActive();
                if (!cut && sim.pointDrawn(par, R.ja) && sim.pointDrawn(par, R.jb)) {
                    f |= 2;
                } else if (sim.pointWorn(par, R.ja) && sim.pointWorn(par, R.jb)) {
                    f |= 4;
                }
            }
            if ((f & 2) && before && finite(pts[0]) && sim.pointDrawn(uint32_t(R.parent), uint32_t(jp))) {
                d.ancPrev[r] = pts[0];
                f |= 8;
            }
            if (inherit && (f & 2)) {
                const V3* path = pts + (before ? 1 : 0) + R.nO - 1;
                const uint32_t last = R.rev ? R.jb - R.endPoint : R.endPoint - R.jb;
                float arc[kMaxQ];
                arc[0] = 0.f;
                bool valid = true;
                for (uint32_t j = 1; j <= last; ++j) {
                    const auto point = R.rev ? R.jb - j : R.jb + j;
                    if (!finite(path[j]) || !sim.pointDrawn(uint32_t(R.parent), point)) {
                        valid = false;
                        break;
                    }
                    arc[j] = arc[j-1] + len(path[j] - path[j-1]);
                }
                if (valid && arc[last] > .1f && std::isfinite(arc[last])) {
                    const V3 down{0,0,-1};
                    const V3 tail = unitOr(path[last] - path[last-1], down);
                    uint32_t j = 1;
                    for (uint32_t m = 1; m < N; ++m) {
                        const float s = R.L * d.gK[m];
                        auto& target = d.inherited[size_t(r) * (N - 1) + m - 1];
                        if (s > R.lenBase) {
                            const float extra = s - R.lenBase;
                            const float bend = .5f * smooth01(extra / 3.f);
                            target = path[last] + unitOr(tail + (down - tail) * bend, down) * extra;
                        } else {
                            const float at = s * (arc[last] / R.lenBase);
                            while (j < last && arc[j] < at) ++j;
                            const float mix = clamp01((at - arc[j-1]) / std::max(arc[j] - arc[j-1], 1.e-5f));
                            target = path[j-1] + (path[j] - path[j-1]) * mix;
                        }
                    }
                    f |= 16;
                }
            }
            d.rOK[r] = f;
            d.rSide[r] = mainSides ? mainSides[size_t(R.parent) * mainP + R.jb] : uint8_t(0);
        };

        if (p.parallel && K >= 256) std::for_each(std::execution::par, d.byParent.begin(), d.byParent.end(), one);
        else for (const uint32_t r : d.byParent) one(r);
    }

    bool rootsSame = !fresh;
    for (uint32_t c = 0; c < G; ++c) {
        Impl::Chain& C = d.ch[c];
        V3 sum{}, dsum{};
        uint32_t n = 0;
        uint32_t nUnder = 0, nOut = 0;
        for (uint32_t m = C.m0; m < C.m1; ++m) {
            const uint32_t r = d.members[m];
            if (!(d.rOK[r] & 1)) continue;
            const V3* A = &d.anc[size_t(r) * kMaxOver];
            const uint32_t nO = d.rib[r].nO;
            sum += A[nO - 1];
            dsum += A[nO - 1] - A[nO - 2];
            ++n;
            nUnder += d.rSide[r] == 1;
            nOut += d.rSide[r] == 2;
        }
        C.rootSide = (nUnder || nOut) ? (nUnder >= nOut ? 1 : 2) : 0;
        const V3 nr = n ? sum * (1.0f / float(n)) : (fresh ? trans(pose.head) : C.root);
        d.xs[size_t(c) * N] = nr;
        d.xs[size_t(c) * N + 1] = n ? unitOr(dsum, C.dir) : C.dir;
        rootsSame = rootsSame && nr.x == C.root.x && nr.y == C.root.y && nr.z == C.root.z;
    }

    if (!fresh && sp.holdRepeatedPoses && rootsSame && !tablesMoved && !styleMoved && dtIn > 0.0f && d.staleRun < 2 &&
        std::memcmp(&pose.head, &d.headPrev, sizeof(M34)) == 0) {
        d.pendDt += dtIn;
        ++d.staleRun;
        d.evBody = M34{};
        d.evTop = 0.0f;
        d.evCarry = M34{};
        done();
        return;
    }
    d.staleRun = 0;

    const float dtAll = dtRaw + d.pendDt;
    float dtc = std::min(dtAll, 0.25f);
    const float hitchK = dtAll > 0.25f ? 0.25f / dtAll : 1.0f;
    d.pendDt = 0.0f;

    const M34 torsoNow = (pose.hasTorso && finiteM(pose.torso)) ? pose.torso : pose.head;
    const V3 hp = trans(pose.head);
    const bool teleport = !fresh && len(hp - trans(d.headPrev)) > sp.teleportDistance;

    bool helmNew = false;
    {
        std::shared_ptr<const HelmetShell> hsh;
        if (p.helmet) hsh = sim.helmetShellPtr();
        Helm& H = d.helmF;
        M34 hin;
        bool use = hsh && invertAffine(pose.head, hin);
        if (use) {
            const float sc = linScale(pose.head);
            const V3 grow{kHelmReach, kHelmReach, kHelmReach};
            H.in = hin;
            H.out = pose.head;
            H.inv = 1.0f / std::max(sc, 1e-6f);
            H.lo = hsh->lo() - grow;
            H.hi = hsh->hi() + grow;
            H.c = pose.head.point((H.lo + H.hi) * 0.5f);

            const float r = 0.5f * len(H.hi - H.lo) * sc + ((fresh || teleport) ? 0.0f : len(hp - trans(d.headPrev)));
            H.r2 = r * r;
            use = finite(H.c) && std::isfinite(H.r2);
        }
        if (!use) hsh.reset();
        helmNew = hsh.get() != d.helm.get();
        if (helmNew) {
            ++d.helmSerial;
            for (uint32_t c = 0; c < d.G; ++c) {
                bool was = false;
                for (uint32_t k = 0; k < d.N && !was; ++k) was = d.hSide[size_t(c) * d.N + k] != 0;
                d.ch[c].helmWas = was;
            }
            std::fill(d.hSide.begin(), d.hSide.end(), uint8_t(0));
        }
        d.helm = std::move(hsh);
        H.sh = d.helm.get();
    }
    M34 dHead, dTorso;
    bool carryOk = false;
    if (!fresh) {
        M34 ih, it;
        if (invertAffine(d.headPrev, ih) && invertAffine(d.torsoPrev, it)) {
            dHead = pose.head * ih;
            dTorso = torsoNow * it;
            carryOk = finiteM(dHead) && finiteM(dTorso);
        }
    }

    const bool farSkip = !fresh && !teleport && carryOk && p.lodFar > 0.0f && pose.cameraDist > p.lodFar && (d.frame & 1u);

    auto flatSmooth = [](TravelSmooth& sm, const V3& t, float dt) {
        constexpr float kHangTravelSmooth = 0.06f;
        const V3 f = sm.take(V3{t.x, t.y, 0.0f}, dt, kHangTravelSmooth);
        return V3{f.x, f.y, t.z};
    };
    V3 travelH{}, travelT{}, rigidH{}, rigidT{};
    if (!fresh) {
        travelH = hp - trans(d.headPrev);
        travelT = trans(torsoNow) - trans(d.torsoPrev);
    }

    d.shFrame.pads = !(std::fabs(travelT.z) > kPadStillSpeed * std::max(dt, 1e-4f));
    V3 feltH = travelH;
    if (fresh || teleport || !carryOk) {
        d.feelH.reset();
        d.feelT.reset();
        d.smH.reset();
        d.smT.reset();
        d.feelSkip = 0.0f;
    } else if (farSkip || dtc < 1e-5f) {
        d.feelSkip += dtc;
    } else {
        const float dtF = std::max(dtAll - d.feelSkip, 1e-4f);
        d.feelSkip = 0.0f;

        feltH = flatSmooth(d.smH, d.feelH.take(travelH, dtF, d.aheadOn ? &d.aheadH : nullptr), dtF);
        rigidH = travelH - feltH;
        rigidT = travelT - flatSmooth(d.smT, d.feelT.take(travelT, dtF, d.aheadOn ? &d.aheadT : nullptr), dtF);
    }
    {
        const V3 v = (fresh || teleport) ? V3{} : feltH * (1.0f / std::max(dtAll, 1e-4f));
        const float a = (fresh || teleport) ? 1.0f : 1.0f - std::exp(-dtAll / 0.05f);
        if (finite(v)) d.headVel = d.headVel + (v - d.headVel) * a;
        if (!finite(d.headVel)) d.headVel = {};
    }
    {
        const float aDir = (fresh || !carryOk) ? 1.0f : 1.0f - std::exp(-dtAll / kDirTime);
        const V3 headFwd = unitOr(V3{pose.head.m[0][1], pose.head.m[1][1], pose.head.m[2][1]}, V3{0.0f, 1.0f, 0.0f});
        const V3 headUp = unitOr(V3{pose.head.m[0][2], pose.head.m[1][2], pose.head.m[2][2]}, V3{0.0f, 0.0f, 1.0f});
        for (uint32_t c = 0; c < G; ++c) {
            Impl::Chain& C = d.ch[c];
            C.rootPrev = fresh ? d.xs[size_t(c) * N] : C.root;
            C.root = d.xs[size_t(c) * N];
            V3 nd = d.xs[size_t(c) * N + 1];
            if (C.backFlow || C.inverted) {
                const float f = C.backFlow ? dot(nd, headFwd) : 0.0f;
                const float u = dot(nd, headUp);
                if (f > 0.0f || u > 0.0f) {
                    if (u > 0.0f) nd -= headUp * u;
                    if (f > 0.0f) nd -= headFwd * f;
                    if (f > 0.1f || u > 0.25f) nd += headFwd * (C.backFlow ? -0.35f : 0.0f) - headUp * 0.5f;
                    nd = unitOr(nd, headUp * -1.0f);
                }
            }
            if (aDir >= 1.0f) {
                C.dir = nd;
            } else {
                const V3 was = unitOr(lin(dHead, C.dir), nd);
                C.dir = unitOr(was + (nd - was) * aDir, nd);
            }
            C.maxPush = 0.0f;
            if (fresh || teleport || C.asleep) C.handTime = C.press = 0.0f;
            C.partnerPush = 0.0f;
        }
    }

    const float moveScale = std::max(sp.moveWind, 0.0f) / Params::kMenuMoveWind;
    const float moveAir = kMoveAir * moveScale;

    const float falling = d.helm ? 0.0f : smooth01((-d.headVel.z - 50.0f) / 150.0f);
    V3 travelWind = d.headVel;
    if (d.helm && travelWind.z < 0.0f) travelWind.z *= 0.2f;
    if (!d.helm) {
        const float runFactor = 1.0f + 0.45f * (1.0f - falling);
        travelWind.x *= runFactor;
        travelWind.y *= runFactor;
    }
    V3 ambient = finite(in.wind) ? in.wind : V3{};

    if (sp.motionPreview && !d.helm && !sim.helmetActive() && !d.stats.tailBundle && !d.split &&
        sim.stats().resting < .01f && std::isfinite(in.wetness) &&
        (!std::isfinite(in.waterZ) || trans(pose.head).z > in.waterZ + 24.f)) {
        const float dry = clamp01(1.f - 10.f * in.wetness);
        const float ordinary = 1.f - smooth01((p.wind - 1.f) / 3.f);
        const float horizontal = std::sqrt(ambient.x * ambient.x + ambient.y * ambient.y);
        const float exposure = 1.f - dry * clamp01(p.weight) * ordinary * (165.f / (165.f + horizontal));
        ambient.x *= exposure;
        ambient.y *= exposure;
    }
    V3 air = p.wind > 0.0f ? ambient - travelWind * moveAir : V3{};
    float wl = len(air);
    if (wl > sp.maxAirSpeed && wl > 1e-4f) { air *= sp.maxAirSpeed / wl; wl = sp.maxAirSpeed; }
    uint32_t kser = 0;
    V3 kick = sim.lastKick(&kser);
    if (fresh || kser == d.kickSerial || !finite(kick)) kick = {};
    d.kickSerial = kser;
    const float wetGlobal = clamp01(std::isfinite(in.wetness) ? in.wetness : 0.0f);
    const float greaseIn = clamp01(std::isfinite(in.grease) ? in.grease : 0.0f);
    const float waterZ = std::isfinite(in.waterZ) ? in.waterZ : -1e30f;

    if (farSkip) { d.pendDt = dtc; dtc = 0.0f; }

    float maxL = 0.0f;
    for (const Impl::Chain& C : d.ch) maxL = std::max(maxL, C.L);
    const float margin = std::max(p.colliderMargin, 0.0f);
    const float maxClear = 0.3f + 2.0f * std::max(p.layerGap, 0.0f);
    size_t nCols = 0;
    d.nSleeves = 0;
    double sig = 0.0;
    {
        V3 lo = d.ch[0].root, hi = lo;
        for (const Impl::Chain& C : d.ch) { lo = vmin(lo, C.root); hi = vmax(hi, C.root); }
        float pad = 4.0f;
        if (fresh || teleport) {
            pad += maxL;
        } else {
            for (const V3& v : d.x) { lo = vmin(lo, v); hi = vmax(hi, v); }
            pad += len(hp - trans(d.headPrev)) + len(kick) * dtc;
        }
        lo -= V3{pad, pad, pad};
        hi += V3{pad, pad, pad};

        if (sh) {
            for (const Capsule& cap : pose.sleeves) {
                if (!(cap.r > 0.0f) || !finite(cap.a) || !finite(cap.b) || !std::isfinite(cap.r)) continue;
                Col& col = d.colsNow[nCols++];
                col.cap = cap;
                col.R = cap.r + margin;
                col.grow = col.R + maxClear;
                col.finish();
                sig += double(cap.a.x) + 1.3 * cap.a.y + 1.7 * cap.a.z + 2.1 * cap.b.x +
                       2.3 * cap.b.y + 2.9 * cap.b.z + 3.1 * cap.r;
            }
        }
        d.nSleeves = nCols;
        if (in.colliders)
            for (int pass = 0; pass < 3 && nCols < kMaxCols; ++pass)
                for (const Capsule& cap : *in.colliders) {
                    const int cls = (cap.flags & kColExternal) ? 1 : ((cap.flags & kColHand) ? 2 : 0);
                    if (cls != pass) continue;
                    if (!finite(cap.a) || !finite(cap.b) || !(cap.r > 0.0f) || !std::isfinite(cap.r)) continue;
                    Col col;
                    col.cap = cap;
                    col.R = cap.r + margin;
                    col.grow = col.R + maxClear;
                    col.finish();
                    if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
                    sig += double(cap.a.x) + 1.3 * double(cap.a.y) + 1.7 * double(cap.a.z) + 2.1 * double(cap.b.x) +
                           2.3 * double(cap.b.y) + 2.9 * double(cap.b.z) + 3.1 * double(cap.r);
                    d.colsNow[nCols++] = col;
                    if (nCols >= kMaxCols) break;
                }
        if (in.planes)
            for (const Plane& pl : *in.planes) sig += double(pl.p.x) + 1.3 * double(pl.p.y) + 1.7 * double(pl.p.z) + 2.1 * double(pl.n.z);
    }

    d.evArm = d.nSleeves == d.armN ? 0.0f : 1e9f;
    const Capsule* earlier[kMaxCols]{};
    float pressTravel = 0.0f;
    for (size_t i = 0; i < nCols; ++i) {
        Col& col = d.colsNow[i];
        const Capsule* old = carryOk && !fresh && !teleport ? priorCapsule(col.cap, d.colAt, d.colN, i) : nullptr;
        float travel = 0.0f;
        if (old) {
            travel = std::max(len(col.cap.a - dTorso.point(old->a)), len(col.cap.b - dTorso.point(old->b)));
            if (col.cap.part && (col.cap.flags & (kColHand | kColExternal))) earlier[i] = old;
        }
        if (old && (col.cap.flags & kColExternal)) pressTravel = std::max(pressTravel, travel);
        col.moving = !old || travel > kStillMove * dtAll;
        if (i < d.nSleeves) d.evArm = std::max(d.evArm, travel);
    }
    d.armN = d.nSleeves;

    uint32_t ng = 0;
    bool gearSame = false;
    bool gearNew = false;
    V3 gHalf[kMaxGearBoxes], gAt[kMaxGearBoxes];
    {
        bool hasAxis = false;
        V3 aP{}, aD{0.0f, 0.0f, 1.0f};
        {
            const V3 pel = trans(pose.shellBones[0]), neck = trans(pose.shellBones[4]);
            const V3 e = neck - pel;
            const float l = finite(e) ? len(e) : 0.0f;
            if (l > 5.0f && l < 1e4f) {
                hasAxis = true;
                aP = pel;
                aD = e * (1.0f / l);
            } else if (pose.hasTorso) {
                const V3 e2 = hp - trans(torsoNow);
                const float l2 = len(e2);
                if (l2 > 1.0f && l2 < 1e4f) { hasAxis = true; aP = trans(torsoNow); aD = e2 * (1.0f / l2); }
            }
        }
        M34 invT;
        const bool relOk = invertAffine(torsoNow, invT);
        const uint32_t nIn = pose.gear ? std::min(pose.gearCount, kMaxGearBoxes) : 0u;
        const GearBox* gb[kMaxGearBoxes];
        for (uint32_t i = 0; i < nIn; ++i) {
            const GearBox& g = pose.gear[i];
            if (!finite(g.c) || !finite(g.ax[0]) || !finite(g.ax[1]) || !finite(g.ax[2]) || !finite(g.half)) continue;
            const V3 hf{std::fabs(g.half.x), std::fabs(g.half.y), std::fabs(g.half.z)};

            if (hf.x + hf.y + hf.z - std::min(hf.x, std::min(hf.y, hf.z)) - std::max(hf.x, std::max(hf.y, hf.z)) >= kGearCover) continue;
            gb[ng] = &g;
            gHalf[ng] = hf;
            gAt[ng] = relOk ? invT.point(g.c) : g.c;
            ++ng;
        }
        gearSame = !fresh && !teleport && ng == d.nGearPrev;
        bool sameSet = gearSame;
        for (uint32_t i = 0; i < ng && sameSet; ++i) {
            const V3 dh = gHalf[i] - d.gearHalf[i];
            sameSet = std::fabs(dh.x) < 0.05f && std::fabs(dh.y) < 0.05f && std::fabs(dh.z) < 0.05f;
            gearSame = gearSame && sameSet && len(gAt[i] - d.gearAt[i]) < kGearJump;
        }

        gearNew = ng > 0 && !sameSet && !fresh && !teleport;
        const float grow = std::max(p.shellMargin, 0.0f) + maxClear;
        bool moved = !gearSame && (ng > 0 || d.nGearPrev > 0);
        for (uint32_t i = 0; i < ng; ++i) {
            makeBox(d.boxNow[i], *gb[i], hasAxis, aP, aD, gearSame ? d.boxPrev[i].w : -1, gearSame ? d.boxPrev[i].ws : 1.0f, grow);

            V3 a0 = unitOr(gb[i]->ax[0], V3{1.0f, 0.0f, 0.0f}), a1 = unitOr(gb[i]->ax[1], V3{0.0f, 1.0f, 0.0f});
            if (relOk) { a0 = unitOr(lin(invT, a0), a0); a1 = unitOr(lin(invT, a1), a1); }
            if (moved || len(gAt[i] - d.gearRef[i]) > kGearStill || dot(a0, d.gearAx[i][0]) < 0.99999f || dot(a1, d.gearAx[i][1]) < 0.99999f) {
                moved = true;
                d.gearRef[i] = gAt[i];
                d.gearAx[i][0] = a0;
                d.gearAx[i][1] = a1;
            }
        }
        if (moved) ++d.gearSerial;
        sig += 9.1 * double(d.gearSerial);
    }

    if (sh) {
        for (int i = 0; i < TorsoShell::kMaxNodes; ++i) sig += double(shNow.o[i].x) + 1.3 * double(shNow.o[i].y) + 1.7 * double(shNow.o[i].z);
        sig += 7.7 * double(shId);

        if (capeNow) sig += 0.37 + 5.9 * double(d.shFrame.ov->moveSerial());
    }
    sig += 3.3 * double(d.helmSerial);
    const bool shellTurn = (sh && shId != d.shellId) || (!sh && d.shPrevOk) || capeTurn;
    const bool outfitTurn = shellTurn || helmNew;

    bool boxTurn = false;
    if (gearNew && !outfitTurn) {
        std::fill(d.gFace.begin(), d.gFace.end(), uint8_t(0));
        if (d.shEase >= 1.0f || d.gearOnly) {
            const float margin = std::max(p.shellMargin, 0.0f);
            for (uint32_t c = 0; c < G && !boxTurn; ++c) {
                const float need = margin + d.ch[c].clear;
                for (uint32_t k = 1; k < N && !boxTurn; ++k) {
                    const V3 x = d.x[size_t(c) * N + k];
                    const V3 xe = carryOk ? dTorso.point(x) : x;
                    for (uint32_t b = 0; b < ng; ++b)
                        if (boxIn(d.boxNow[b], xe, need) > kEaseMin) { boxTurn = true; break; }
                }
            }
        }
    }
    if (fresh || teleport) {
        d.shEase = 1.0f;
        d.capT = 0.0f;

        std::fill(d.rHasLast.begin(), d.rHasLast.end(), uint8_t(0));
        d.gearOnly = false;
    } else if (outfitTurn || boxTurn) {
        d.gearOnly = !outfitTurn;
        ++d.stats.easeStarts;
        d.shEase = 0.0f;
        d.capOver = 0.0f;
        float mx = 0.0f;
        const float m0 = std::max(p.shellMargin, 0.0f);

        const V3 easeUp = unitOr(V3{pose.head.m[0][2], pose.head.m[1][2], pose.head.m[2][2]}, V3{0.0f, 0.0f, 1.0f});

        const Helm* const ehm = d.helm ? &d.helmF : nullptr;
        auto inHelmBox = [&](const V3& xw) { return ehm && helmBox(*ehm, ehm->in.point(xw)); };
        for (uint32_t c = 0; c < G; ++c) {
            const size_t i0 = size_t(c) * N;
            const float need = m0 + d.ch[c].clear;
            float rootDeep = 0.0f, rootUnder[kMaxGearBoxes], over = 0.0f;
            bool rootBox = false, anyBox = false;
            float exitArc = -1.0f, exitDeep = 0.0f;
            {
                V3 nv;
                const V3 x0 = carryOk ? dTorso.point(d.x[i0]) : d.x[i0];
                rootBox = inHelmBox(x0);
                anyBox = rootBox;
                if (outfitTurn && sh && !rootBox) {
                    V3 x = x0;
                    uint8_t hint = d.shHint[i0];
                    bool cl;
                    rootDeep = d.pushWorn(d.shFrame, x, need, 0.0f, nv, hint, cl);
                }
                for (uint32_t b = 0; b < ng; ++b) rootUnder[b] = boxIn(d.boxNow[b], x0, need);
            }
            for (uint32_t k = 0; k < N; ++k) {
                const size_t i = i0 + k;
                float deep = 0.0f;
                V3 nv;
                const V3 xe = carryOk ? dTorso.point(d.x[i]) : d.x[i];
                const float arc = d.ch[c].L * d.gK[k];
                const bool box = k && inHelmBox(xe);
                anyBox |= box;
                if (outfitTurn && k && sh && !box) {
                    V3 x = xe;
                    bool cl;
                    deep = d.pushWorn(d.shFrame, x, need, 0.0f, nv, d.shHint[i], cl);
                    float allow;
                    if (rootBox) {
                        if (exitArc < 0.0f) { exitArc = arc; exitDeep = deep; }
                        allow = exitDeep - kShellRootSlope * (arc - exitArc);
                    } else {
                        allow = rootDeep - kShellRootSlope * arc;
                    }
                    over = std::max(over, deep - std::max(0.0f, allow));
                }
                for (uint32_t b = 0; b < ng; ++b) {
                    V3 x = xe;
                    uint8_t& face = d.gFace[i * kMaxGearBoxes + b];
                    uint8_t f2 = face;
                    face = 0;
                    if (!k) continue;
                    deep = std::max(deep, boxPush(d.boxNow[b], x, need, 0.0f, nv, face));
                    x = xe;
                    over = std::max(over, gearPush(d.boxNow[b], x, need, gearSlack(rootUnder[b], arc), hp, easeUp, nv, f2));
                }
                d.shHold[i] = deep;
                mx = std::max(mx, deep);
            }
            d.ch[c].ease = over > kEaseMin || (shellTurn && d.ch[c].touched) || (helmNew && (anyBox || d.ch[c].helmWas));
        }
        d.shHoldMax = mx;
        d.shEaseT = std::max(std::max(p.shellEase, 1e-3f), mx / kShellSpeed);
        d.capT = d.shEaseT + kEaseTail;
    } else {
        d.shEase = std::min(1.0f, d.shEase + dtc / d.shEaseT);
        if (d.capT > 0.0f) {
            d.capT -= dtc;
            if (d.capT < kEaseTail && d.capOver < kEaseOver) {
                bool fast = false;
                for (const Impl::Chain& C : d.ch) fast |= C.capped;
                if (fast) { d.capOver += kEaseTail - d.capT; d.capT = kEaseTail; }
            }
        }
    }
    const bool easing = d.capT > 0.0f;
    d.nGear = ng;
    for (uint32_t i = 0; i < ng; ++i) d.gear[i] = d.boxNow[i];
    const float shLeft = (sh || ng) ? 1.0f - d.shEase : 0.0f;

    const bool running = !fresh && !teleport && !farSkip && dtc >= 1e-5f;
    const float nominal = dtc / std::max(sp.maxDt, 1e-3f);
    int n = running ? std::clamp(int(std::ceil(nominal)), 1, 8) : 1;

    if (running && !d.fixedNow && d.prevSteps > n && nominal > float(n) - 0.15f) ++n;
    const float h = std::max(dtc / float(n), sp.minDt);
    Impl::Ctx q;
    q.iters = std::clamp(p.iterations, 1, 8);
    q.air = air;
    q.wl = wl;
    q.side = wl > 1e-3f ? unitOr(cross(air, V3{0.0f, 0.0f, 1.0f}), V3{1.0f, 0.0f, 0.0f}) : V3{};
    q.windK = kAirResponse * std::max(p.wind, 0.0f);
    q.turb = std::clamp(sp.windTurbulence, 0.0f, 1.5f);

    const float blast = clamp01((p.wind - 2.0f) / 3.0f);

    const float weather = len(ambient);
    if (weather > 0.0f && wl > 1e-3f && q.windK > 0.0f) {
        q.airDir = air * (1.0f / wl);
        q.weatherShare = weather / (weather + moveAir * len(travelWind));
        const float load = q.windK * wl / 470.0f;
        q.weatherGain = 2.18f / std::sqrt(1.0f + load * load);
        q.weatherGain += (3.6f - q.weatherGain) * blast;
        q.air.z += 0.35f * wl * blast;
        for (uint32_t k = 1; k < N; ++k) {
            const float a = d.gK[k];

            q.pressure[k] = 0.16f + 1.28f * smooth01(a / 0.28f) * smooth01((1.0f - a) / 0.66f);
            q.pressure[k] += (std::max(q.pressure[k], 1.1f * smooth01(a / 0.28f)) - q.pressure[k]) * blast;
            q.gustLag[k] = smooth01(a);
        }
    }
    {
        constexpr float kMul[4] = {0.6f, 1.0f, 0.8f, 0.5f};
        constexpr float kQuick[4] = {1.0f, 1.7f, 1.3f, 0.9f};
        q.shake = sp.windShake();
        q.shakeAmp = std::pow(q.shake, 0.6f);
        q.ownGust = sp.windOwn < 0.2f ? kOwnGust * std::max(sp.windOwn, 0.0f) / 0.2f : kOwnGust;
        for (int a = 0; a < 4; ++a) {
            q.gustHz[a] = std::max(sp.gustSpeed, 0.0f) * kMul[a] * (1.0f + 1.5f * blast);
            q.quickHz[a] = std::max(sp.gustSpeed, 0.0f) * kQuick[a] * (1.0f + 1.5f * blast);
            const double cyc = 0.8 * double(q.gustHz[a]) * d.time;
            q.gw[a] = std::sin(6.2831853f * float(cyc - std::floor(cyc)) + 1.3f * float(a));
            if (q.weatherShare > 0.0f)
                q.trail[a] = std::sin(6.2831853f * (float(cyc - std::floor(cyc)) - 0.8f * q.gustHz[a] * kGustTravel) + 1.3f * float(a));
        }
    }
    q.wetCalmer = clamp01(sp.wetCalmer);
    q.wetSag = std::clamp(sp.wetSag, 0.0f, 2.0f);
    q.kick = kick;

    const float step = smooth01((-d.headVel.z - 30.0f) / 160.0f) * (1.0f - falling);
    q.gravZ = -(kGravity + 274.0f * (d.helm ? step : 0.0f)) * std::clamp(p.weight, 0.0f, 3.0f);
    q.floatZ = kGravity * kFloat * std::clamp(sp.buoyancy, 0.0f, 2.0f);
    q.waterZ = waterZ;
    {
        const float mb = std::clamp(p.maxBend, 5.0f, 175.0f) * 0.01745329f;
        q.cosMax = std::cos(mb);
        q.sinMax = std::sin(mb);
    }
    q.fric = std::clamp(p.friction, 0.0f, 4.0f);
    q.wetStick = std::clamp(sp.wetStick, 0.0f, 2.0f);
    q.stretch = std::clamp(p.stretch, 0.0f, 0.5f);
    q.cols = d.cols;
    q.nCols = nCols;
    q.nSleeves = d.nSleeves;
    q.planes = (in.planes && !in.planes->empty()) ? in.planes : nullptr;
    q.margin = margin;
    q.shell = sh;
    q.shFrame = &d.shFrame;
    const HeadSDF* const headSdfPtr = (sim.hasHeadSDF() && sim.headBone() < mats.size()) ? sim.headSDF() : nullptr;
    M34 sdfToWorldEnd{};
    bool sdfOkEnd = false;
    if (headSdfPtr) {
        sdfToWorldEnd = mats[sim.headBone()] * sim.sdfToSkin();
        M34 invW;
        if (finiteM(sdfToWorldEnd) && invertAffine(sdfToWorldEnd, invW)) {
            q.headSdf = headSdfPtr;
            q.sdfToWorld = sdfToWorldEnd;
            q.worldToSdf = invW;
            q.sdfScale = std::max(linScale(sdfToWorldEnd), 1e-4f);
            sdfOkEnd = true;
        }
    }
    q.gear = d.gear;
    q.nGear = ng;
    q.headC = hp;
    q.headUp = unitOr(V3{pose.head.m[0][2], pose.head.m[1][2], pose.head.m[2][2]}, V3{0.0f, 0.0f, 1.0f});
    q.shNeed = std::max(p.shellMargin, 0.0f);
    q.shLeft = shLeft;
    q.helm = d.helm ? &d.helmF : nullptr;
    q.guard = p.faceGuard && invertAffine(pose.head, q.gIn);
    q.guardAirX = q.guard && !q.helm ? lin(q.gIn, ambient).x * clamp01(p.wind) : 0.0f;
    q.gOut = pose.head;
    d.lift.active = false;
    if (capeNow && running && !q.helm)
        d.lift.build(*d.shFrame.ov, shNow, trans(pose.shellBones[4]));
    q.helmStep = (fresh || teleport) ? 1e9f : kHelmSpeed * h;

    q.easeStep = easing && !d.gearOnly ? kEaseSpeed * h : 0.0f;

    const bool bundle = d.stats.tailBundle && !q.helm;
    const bool wetMotion = sp.motionPreview && !q.helm && !in.inScene && !in.tailBundle && !bundle;
    if (wetMotion) q.wetBond = clamp01(sp.wetClump);
    q.lag = clamp01(p.inertia) * hitchK * (bundle ? 0.55f : 1.0f);
    q.share = 1.0f - q.lag;

    const float drop = std::clamp(-d.headVel.z, 0.0f, 560.0f);

    const float downNow = -travelT.z / std::max(dtAll, 1.0e-4f);
    q.descent = running && !q.helm ? std::min(drop, std::max(0.0f, downNow + 75.0f)) : 0.0f;
    q.flow = smooth01((q.descent - 135.0f) / 235.0f) * std::clamp(q.lag * 2.0f, 0.0f, 1.0f) *
             std::clamp(p.wind * moveScale, 0.0f, 1.5f);
    q.verticalShare = 1.0f - clamp01(p.inertia * (q.helm ? 1.18f : 1.63f)) * hitchK;
    q.shareTurn = 1.0f - clamp01(p.turnInertia) * hitchK * (bundle ? 0.25f : (q.helm ? 0.68f : 1.0f));
    if (bundle) {
        q.turb *= 0.5f;
        q.windK *= 0.75f;

        const V3 right = unitOr(lin(pose.head, V3{1, 0, 0}), V3{1, 0, 0});
        q.tieSide = V3{right.x, right.y, 0};
        q.looseAir = smooth01((wl - 15.0f) / 80.0f) * clamp01(4.0f * q.turb) * clamp01(p.wind);
        const float exposure = std::max(q.descent * moveScale, weather);
        q.flutter = q.looseAir * (0.55f + 0.45f * smooth01((exposure - 20.0f) / 75.0f));
        q.fanStrength = 144.0f * smooth01((wl - 10.0f) / 105.0f) * std::clamp(p.wind, 0.0f, 1.0f);
    }
    q.invN = 1.0f / float(n);
    q.dHead = dHead;
    q.dTorso = dTorso;
    q.carry = carryOk;
    if (carryOk) {
        q.tHead = hp - trans(d.headPrev);
        q.tTorso = trans(torsoNow) - trans(d.torsoPrev);
        q.rigidHead = rigidH;
        q.rigidTorso = rigidT;
    }
    q.wick = std::max(p.wick, 0.0f);
    q.wickTime = std::max(p.wickTime, 0.1f);
    q.axisP = hp;
    if (pose.hasTorso) {
        q.chestP = trans(torsoNow);
        q.across = unitOr(lin(torsoNow, V3{1.0f, 0.0f, 0.0f}), V3{});
        q.across.z = 0.0f;
        q.chestUp = unitOr(lin(torsoNow, V3{0.0f, 0.0f, 1.0f}), V3{0.0f, 0.0f, 1.0f});
    }
    q.fwd = unitOr(V3{pose.head.m[0][1], pose.head.m[1][1], pose.head.m[2][1]}, V3{0.0f, 1.0f, 0.0f});
    {
        const V3 headDown = unitOr(V3{-pose.head.m[0][2], -pose.head.m[1][2], -pose.head.m[2][2]}, V3{0.0f, 0.0f, -1.0f});
        q.axisD = pose.hasTorso ? unitOr(trans(torsoNow) - hp, headDown) : headDown;
    }
    auto setH = [&](float hh, float dampMul) {
        q.h = hh;
        if (wetMotion)
            q.wetBrake = 1.f - std::exp(-8.f * q.wetCalmer * hh);
        q.dampDry = std::exp(-(std::max(p.damping, 0.0f) + (bundle ? 3.5f : 0.0f)) * dampMul * hh);
        q.dampRise = bundle ? std::exp(-std::max(p.damping, 0.0f) * dampMul * hh) : q.dampDry;
        q.waterDamp = std::exp(-std::max(sp.waterDrag, 0.0f) * hh);
        q.lively = p.lively;
        if (p.lively) {
            q.fastDrag = p.fastDrag;
            q.whip = p.whip;
            q.steady = clamp01(p.steady);
            q.fricRest = std::clamp(p.restFriction, 0.0f, 4.0f);
            q.slideStep = p.slideSpeed * hh;
            q.toFroStep = p.toFro * hh;
            q.calmStep = p.calmSpeed * hh;
            q.calmKeep = std::exp(-std::max(p.calm, 0.0f) * dampMul * hh);
        }
        const float e = 60.0f * hh / float(q.iters);
        for (uint32_t k = 0; k < N; ++k) q.beta[k] = 1.0f - std::pow(1.0f - clamp01(p.stiffness) * (1.0f - 0.6f * d.gK[k]), e);
        q.beta0 = 1.0f - std::pow(0.9f, e);
        q.cohK = std::min(1.0f, std::clamp(p.cohesion, 0.0f, 2.0f) * 150.0f * hh * hh);
        q.maxStep = std::max(p.maxSpeed, 1.0f) * hh;
    };

    const float hairTime = d.fixedNow ? sim.stepPlan().f : 1.0f;
    const bool partnerChanged = bool(in.partnerHair) || d.evPartner.count;
    d.evPartner.at(in.partnerHair, hairTime);

    const bool paramsMoved = !d.pPrevSet || p.weight != d.pPrev.weight || p.damping != d.pPrev.damping || p.stiffness != d.pPrev.stiffness ||
                             p.maxBend != d.pPrev.maxBend || p.friction != d.pPrev.friction || p.cohesion != d.pPrev.cohesion ||
                             p.iterations != d.pPrev.iterations || p.colliderMargin != d.pPrev.colliderMargin || p.stretch != d.pPrev.stretch ||
                             p.layerGap != d.pPrev.layerGap || p.shellMargin != d.pPrev.shellMargin;
    const bool wakeAll = partnerChanged || !p.sleep || fresh || teleport || tablesMoved || paramsMoved || wl > 0.5f || dot(kick, kick) > 0.0f ||
                         sig != d.colSig || waterZ != d.waterPrev || std::fabs(wetGlobal - d.wetPrev) > 0.02f || d.shEase < 1.0f;
    uint32_t nAsleep = 0;
    for (Impl::Chain& C : d.ch) {
        if (wakeAll || (C.asleep && len(C.root - C.sleepRoot) > 0.01f)) {
            C.asleep = false;
            if (wakeAll) C.quiet = 0;
        } else if (!C.asleep && C.quiet >= 4 * kQuietSteps) {
            C.asleep = true;
            C.capped = false;
            C.sleepRoot = C.root;
            const size_t i0 = size_t(&C - d.ch.data()) * N;
            for (uint32_t k = 0; k < N; ++k) d.xp[i0 + k] = d.x[i0 + k];
        }
        nAsleep += C.asleep;
    }

    if (!fresh && dtc > 0.0f)
        for (uint32_t c = 0; c < G; ++c) d.wetChain(c, q, dtc, wetGlobal);

    if (fresh || (teleport && !carryOk)) {
        for (size_t i = 0; i < nCols; ++i) d.cols[i] = d.colsNow[i];
        setH(1.0f / 60.0f, 4.0f);
        d.drape(q, wetGlobal);
        d.prevSubDt = 0;
        d.prevSteps = 1;
    } else if (teleport || farSkip || dtc < 1e-5f) {
        for (uint32_t c = 0; c < G; ++c) {
            Impl::Chain& C = d.ch[c];
            V3* X = &d.x[size_t(c) * N];
            V3* Xp = &d.xp[size_t(c) * N];
            const V3 shift = teleport ? C.root - dHead.point(C.rootPrev) : V3{};
            for (uint32_t k = 1; k < N; ++k) {
                const float om = smooth01(C.L * d.gK[k] / 12.0f);
                const V3 a = dHead.point(X[k]), bb = dTorso.point(X[k]);
                const V3 vel = teleport ? V3{} : X[k] - Xp[k];
                X[k] = a + (bb - a) * om + shift;
                Xp[k] = X[k] - vel;
            }
            X[0] = Xp[0] = C.root;
            C.rootPrev = C.root;
            if (teleport) {
                for (int round = 0; round < 3; ++round)
                    for (uint32_t k = 1; k < N; ++k)
                        for (size_t i = 0; i < nCols; ++i) {
                            const Col& col = d.colsNow[i];
                            const V3 e = X[k] - col.mid;
                            if (dot(e, e) > col.reach * col.reach) continue;
                            float dep;
                            V3 nv;
                            pushOut(X[k], col, col.R + C.clear, dep, nv);
                        }
                for (uint32_t k = 1; k < N && (sh || ng); ++k) {
                    V3 nv;
                    bool cl;
                    const float need = q.shNeed + C.clear;
                    uint8_t& hint = d.shHint[size_t(c) * N + k];
                    if (sh) d.pushWorn(d.shFrame, X[k], need, 0.0f, nv, hint, cl);
                    bool hit = false;
                    for (uint32_t b = 0; b < ng; ++b) {
                        const float slack = gearSlack(boxIn(d.boxNow[b], X[0], need), C.L * d.gK[k]);
                        hit |= gearPush(d.boxNow[b], X[k], need, slack, q.headC, q.headUp, nv, d.gFace[(size_t(c) * N + k) * kMaxGearBoxes + b]) > 0.0f;
                    }
                    if (hit && sh) d.pushWorn(d.shFrame, X[k], need, 0.0f, nv, hint, cl);
                }
                C.quiet = 0;
                for (uint32_t k = 1; k < N; ++k) { Xp[k] = X[k]; d.xq[size_t(c) * N + k] = X[k]; }
            }
        }
    } else {
        setH(h, 1.0f);

        if (d.prevSubDt > 0 && std::fabs(h - d.prevSubDt) > 1e-6f) {
            const float scale = std::clamp(h / d.prevSubDt, 0.25f, 4.0f);
            for (size_t i = 0; i < d.x.size(); ++i) d.xp[i] = d.x[i] - (d.x[i] - d.xp[i]) * scale;
        }
        d.prevSubDt = h;
        d.prevSteps = n;

        M34 backHead, backTorso;
        bool backOk = false;
        if (n > 1 && carryOk) {
            M34 ih, it;
            if (invertAffine(pose.head, ih) && invertAffine(torsoNow, it)) {
                backHead = d.headPrev * ih;
                backTorso = d.torsoPrev * it;
                backOk = finiteM(backHead) && finiteM(backTorso);
            }
        }
        const bool par = p.parallel && G - nAsleep >= 24;
        const bool shBlend = sh && n > 1 && d.shPrevOk && shId == d.shellId;
        const V3 liftOrigin = d.lift.origin;
        const V3 liftFrom = d.lift.active && backOk ? backTorso.point(liftOrigin) : liftOrigin;
        const bool gBlend = ng && n > 1 && gearSame;
        for (int sub = 0; sub < n; ++sub) {
            q.rootA = float(sub + 1) / float(n);
            if (in.partnerHair) q.partner.at(in.partnerHair, q.rootA * hairTime);
            q.helmBack = carryOk ? 1.0f - q.rootA : 0.0f;
            const float back = backOk ? 1.0f - q.rootA : 0.0f;
            if (shBlend) {
                TorsoShell::Pose ps;
                TorsoShell::blend(d.shPosePrev, shNow, q.rootA, ps);
                sh->frame(ps, d.shFrame);
                if (d.lift.active) {
                    d.lift.origin = liftOrigin + (liftFrom - liftOrigin) * back;
                    d.lift.right = ps.x[4];
                    d.lift.back = ps.y[4] * -1.f;
                    d.lift.up = unitOr(cross(d.lift.back, d.lift.right), V3{0,0,1});
                }
                if (!d.shFrame.ok) sh->frame(shNow, d.shFrame);
            }
            for (uint32_t i = 0; i < ng && gBlend; ++i) {
                const Box& a = d.boxPrev[i];
                Box b = d.boxNow[i];
                if (a.w != b.w || a.ws != b.ws) continue;
                b.c = a.c + (b.c - a.c) * q.rootA;
                for (int e = 0; e < 3; ++e) {
                    b.ax[e] = unitOr(a.ax[e] + (b.ax[e] - a.ax[e]) * q.rootA, b.ax[e]);
                    b.h[e] = a.h[e] + (b.h[e] - a.h[e]) * q.rootA;
                }
                b.finish(std::max(p.shellMargin, 0.0f) + maxClear);
                d.gear[i] = b;
            }
            for (size_t i = 0; i < nCols; ++i) {
                Col col = d.colsNow[i];
                if (back > 0.0f && earlier[i]) {
                    col.cap = lerpCapsule(*earlier[i], col.cap, q.rootA);
                    col.R = col.cap.r + margin;
                    col.grow = col.R + maxClear;
                    col.finish();
                } else if (back > 0.0f && !(col.cap.flags & kColExternal)) {
                    const M34& B = (col.cap.flags & kColOwnHead) ? backHead : backTorso;
                    col.cap.a += (B.point(col.cap.a) - col.cap.a) * back;
                    col.cap.b += (B.point(col.cap.b) - col.cap.b) * back;
                    col.finish();
                }
                d.cols[i] = col;
            }
            if (sdfOkEnd) {
                M34 sw = sdfToWorldEnd;
                if (back > 0.0f) {
                    const M34 prev = backHead * sdfToWorldEnd;
                    for (int r = 0; r < 3; ++r)
                        for (int cc = 0; cc < 4; ++cc)
                            sw.m[r][cc] = sdfToWorldEnd.m[r][cc] + (prev.m[r][cc] - sdfToWorldEnd.m[r][cc]) * back;
                }
                M34 ws;
                if (finiteM(sw) && invertAffine(sw, ws)) {
                    q.headSdf = headSdfPtr;
                    q.sdfToWorld = sw;
                    q.worldToSdf = ws;
                    q.sdfScale = std::max(linScale(sw), 1e-4f);
                } else {
                    q.headSdf = nullptr;
                }
            }

            if (q.fanStrength > 0.0f) {
                V3 sum{};
                for (uint32_t c = 0; c < G; ++c) sum += d.x[size_t(c + 1) * N - 1] - hp;
                q.tipMean = hp + sum * (1.0f / float(G));
            }
            std::memcpy(d.xs.data(), d.x.data(), d.x.size() * sizeof(V3));

            if (q.carry)
                for (uint32_t c = 0; c < G; ++c) {
                    const Impl::Chain& C = d.ch[c];
                    if (C.asleep) continue;
                    V3* O = &d.xs[size_t(c) * N];

                    const V3* Pv = &d.xp[size_t(c) * N];
                    for (uint32_t k = 1; k < N; ++k) {
                        V3 rest, turnRest;
                        const V3 vel = O[k] - Pv[k];
                        O[k] += q.given(O[k], C.L * d.gK[k], clamp01((q.waterZ - O[k].z) * 0.5f), rest, turnRest) + vel;
                    }
                }
            auto one = [&](uint32_t c) {
                if (d.ch[c].asleep) {
                    d.x[size_t(c) * N] = d.xp[size_t(c) * N] = d.ch[c].root;
                    return;
                }
                d.stepChain(c, q, sub == 0);
            };
            if (par) std::for_each(std::execution::par, d.chainOrder.begin(), d.chainOrder.end(), one);
            else for (uint32_t c = 0; c < G; ++c) one(c);
        }
        d.time += double(dtc);
    }

    for (size_t i = 0; i < nCols; ++i) d.colAt[i] = d.colsNow[i].cap;
    d.colN = nCols;
    float stir = 0.0f;
    for (int e = 0; e < 3; ++e) {
        const V3 q = trans(d.headPrev) + unitOr(V3{d.headPrev.m[0][e], d.headPrev.m[1][e], d.headPrev.m[2][e]}, V3{}) * 8.0f;
        stir = std::max(stir, len(dHead.point(q) - dTorso.point(q)));
    }
    if (carryOk && !fresh && !teleport && !easing && !tablesMoved && !capeMoved && dot(kick, kick) == 0.0f) {
        auto slow = [&](const M34& m0, const M34& dm, float arm, float most) {
            const V3 o = trans(m0);
            float far = 0.0f;
            for (int e = 0; e < 3; ++e) {
                const V3 q = o + unitOr(V3{m0.m[0][e], m0.m[1][e], m0.m[2][e]}, V3{}) * arm, v = dm.point(q) - q;
                far = std::max(far, dot(v, v));
            }
            return far < most * most * dtAll * dtAll;
        };
        d.stillT = slow(d.torsoPrev, dTorso, 15.0f, kStillBody) && slow(d.headPrev, dHead, 8.0f, kStillHead) ? std::min(d.stillT + dtAll, 10.0f) : 0.0f;
    } else {
        d.stillT = 0.0f;
    }
    {
        const bool still = d.stillT > kStillShort;
        const float motion = 2.0f * stir + 1.5f * d.evArm;
        const float jump = d.stillT >= kStillLong ? kStillJump * dtAll + motion : 1e9f, most = 6.0f * dtAll;
        const float s = smooth01((d.stillT - kStillFrom) / (kStillLong - kStillFrom));
        const float cap = s > 0.01f ? kStillMove * dtAll / (s * s) + motion : 1e9f;
        float sum = 0.0f;
        for (uint32_t c = 0; c < G; ++c)
            for (uint32_t k = 1; k < N; ++k) {
                const size_t i = size_t(c) * N + k;
                if (d.stillT > 0.0f && !d.ch[c].asleep) {
                    const V3 from = dTorso.point(d.stAt[i]), by = d.x[i] - from;
                    sum += std::min(len(by), most);
                    if (still && !(d.stHit[i] & Impl::hitMoving) && (d.ch[c].touched || d.stN[i])) {
                        const bool jumps = (d.stHit[i] & Impl::hitWorn) && dot(by, by) > jump * jump;
                        V3 go = stillMove(by, d.stBy[i], d.stN[i], jumps, kStillMove * dtAll + motion);
                        const float l = len(go);
                        if (l > cap) go = go * (cap / l);
                        if (d.stN[i] || l > cap) { d.x[i] = from + go; d.xp[i] = d.x[i] - d.cd[i]; }
                        continue;
                    }
                }
                d.stN[i] = 0;
                d.stBy[i] = V3{};
            }
        if (sum > kStillHair * dtAll * float(G * (N - 1))) d.stillT = std::min(d.stillT, kStillFrom);
    }

    {
        uint32_t cut = 0;
        float worst = 0.0f;
        for (uint32_t c = 0; c < G; ++c) {
            V3* X = &d.x[size_t(c) * N];
            V3* Xp = &d.xp[size_t(c) * N];
            const float* Ls = &d.segL[size_t(c) * N];
            for (uint32_t k = 1; k < N; ++k) {
                const V3 dv = X[k] - X[k - 1];
                float l = len(dv);
                const float lim = Ls[k] * kChainHard + kHardSlack;
                if (!(l <= lim)) {
                    const V3 to = l > lim ? X[k - 1] + dv * (lim / l) : X[k - 1] + V3{0.0f, 0.0f, -Ls[k]};
                    const V3 mv = to - X[k];
                    X[k] = to;
                    Xp[k] = finite(mv) && finite(Xp[k]) ? Xp[k] + mv : to;
                    l = l > lim ? lim : Ls[k];
                    ++cut;
                }
                if (Ls[k] >= 0.25f) worst = std::max(worst, l / Ls[k]);
            }
        }
        d.stats.chainCut = cut;
        d.stats.chainSegMax = worst;
    }

    const bool handDraw = !capeNow && running && carryOk && !d.helm && !tablesMoved && !easing &&
        dtAll > 0.0f && dtAll < 0.065f && q.flow < 0.05f && dot(q.kick, q.kick) == 0.0f &&
        std::any_of(d.ch.begin(), d.ch.end(), [](const Impl::Chain& c) { return c.handTime > 0.0f; });
    d.evHandDt = handDraw ? dtAll : 0.0f;
    d.evPressDt = dtAll;
    const bool touched = std::any_of(d.ch.begin(), d.ch.end(), [](const Impl::Chain& c) { return c.press > 0.0f && !c.asleep; }) ||
        (d.evPress > 0.0f && std::any_of(d.rPress.begin(), d.rPress.end(), [](float t) { return t > 0.0f; }));
    const bool scene = sh && sh->turned();
    d.evPress = (touched || scene) && running && carryOk && !fresh && !teleport && !tablesMoved && !easing && dot(kick, kick) == 0.0f && dtAll < 0.25f
        ? kPressSpeed * dtAll + pressTravel + stir : 0.0f;
    d.evTop = p.lively && running && carryOk && !fresh && !teleport && !tablesMoved && !easing && dot(kick, kick) == 0.0f && dtAll < 0.25f
        ? p.topSpeed * dtAll : 0.0f;
    if (handDraw) {
        const float mix = 0.042f / (0.042f + dtAll);
        for (uint32_t c = 0; c < G; ++c) {
            const Impl::Chain& chain = d.ch[c];
            const size_t b = size_t(c) * N;
            const float amount = mix * smooth01(chain.handTime / 0.12f);
            d.drawnNodes[b] = d.x[b];
            for (uint32_t k = 1; k < N; ++k) {
                const size_t i = b + k;
                const V3 here = d.x[i];
                const V3 was = d.drawHistory ? d.drawnNodes[i] : d.stAt[i];
                d.drawnNodes[i] = here;
                if (!(amount > 1e-4f)) continue;
                const V3 head = dHead.point(was);
                const float travel = chain.L * d.gK[k];
                const V3 before = head + (dTorso.point(was) - head) * smooth01(travel / 12.0f);
                V3 delta = (before - here) * (amount * smooth01(travel / 4.0f));
                const float dist = len(delta);
                if (!(dist > 0.001f)) continue;
                float f = std::min(1.0f, 2.6f / dist);
                for (size_t j = 0; j < nCols && f > 0.0001f; ++j) {
                    const auto& col = d.colsNow[j];
                    const V3 mid = here - col.mid;
                    const float radius = col.reach + dist * f;
                    if (dot(mid, mid) > radius * radius) continue;
                    const float a = clamp01(dot(here - col.cap.a, col.ab) * col.invL2);
                    const V3 axis = here - (col.cap.a + col.ab * a);
                    const float into = -dot(axis, delta);
                    if (!(into > 1e-6f)) continue;
                    const float gap = len(axis);
                    f = std::min(f, gap * std::max(0.0f, gap - col.R - chain.clear) / into);
                }
                if (f > 0.0f && finite(delta)) d.drawnNodes[i] += delta * f;
            }
        }
    }
    std::copy(d.x.begin(), d.x.end(), d.stAt.begin());

    if (capeNow && running && carryOk && !d.helm && !tablesMoved && !easing && dtAll < 0.060f) {
        const float vertical = smooth01((std::fabs(d.headVel.z) - 35.0f) / 60.0f);

        d.capeFlight = d.drawHistory ? std::max(vertical, d.capeFlight - 1.65f * dtc) : 0.0f;
        const float response = std::lerp(0.060f, 0.010f, vertical);
        const float mix = response / (response + dtc);
        const float lag = 0.18f * (1.0f - vertical);
        const V3 back = shNow.y[4] * -1.0f;
        const V3 up = unitOr(cross(back, shNow.x[4]), V3{0, 0, 1});
        const float maxOffset = std::lerp(1.4f, 0.80f, vertical);
        if (!d.drawHistory) {
            std::copy(d.x.begin(), d.x.end(), d.drawnNodes.begin());
        } else {
            for (uint32_t c = 0; c < G; ++c) {
                const size_t b = size_t(c) * N;
                d.drawnNodes[b] = d.x[b];
                const float crest = d.ch[c].backFlow ? d.capeFlight : 0.0f;
                for (uint32_t k = 1; k < N; ++k) {
                    const size_t i = b + k;
                    V3 delta = (dTorso.point(d.drawnNodes[i]) - d.x[i]) * mix;

                    const float clearance = crest * std::min(1.0f, d.gK[k] * 1.8f);
                    delta = delta - back * std::min(dot(delta, back) + lag - 0.44f * clearance, 0.0f);
                    delta = delta - up * std::min(dot(delta, up) + lag - 0.32f * clearance, 0.0f);
                    const float dd = dot(delta, delta);
                    d.drawnNodes[i] = d.x[i] + delta * (dd > maxOffset * maxOffset ? maxOffset / std::sqrt(dd) : 1.0f);
                }
            }
        }
        d.drawHistory = true;
    } else {
        d.drawHistory = handDraw;
    }

    float fade = 1.0f;
    if (p.lodFar > p.lodNear && pose.cameraDist > p.lodNear)
        fade = 1.0f - 0.75f * smooth01((pose.cameraDist - p.lodNear) / (p.lodFar - p.lodNear));
    const float thr = fade * (1.0f + layers::kRankBand);
    const float fadeIn = smooth01(d.lengthNow / kFadeIn);
    const float thinK = clamp01(sp.wetThin);
    const float styling = clamp01(std::isfinite(in.curl) ? in.curl : 0.f);
    const bool looseLength = !d.helm && !sim.helmetActive() && !d.stats.tailBundle;
    const float layersDry = looseLength ?
        smooth01((d.lengthNow - .08f) / .24f) * (1.f - smooth01(styling / .91f)) : 0.f;
    const float loosen = clamp01(sp.flyaway * 10.f) * (.50f + .58f * clamp01(sp.messiness));
    const float separate = .58f + .42f * smooth01(float(G) / 36.f);

    const float dryFollowers = looseLength ? 1.f - smooth01(std::max(wetGlobal, greaseIn) / .42f) : 0.f;
    d.evFlyaways = 1.f + dryFollowers * (d.dryStyle.flyaways - 1.f);
    d.evWaves = 1.f + dryFollowers * layersDry * (d.dryStyle.waves - 1.f);
    float ownMax2 = 0.0f;
    V3 aLo = d.ch[0].root, aHi = aLo;
    for (uint32_t r = 0; r < K; ++r) {
        Impl::Rib& R = d.rib[r];
        float wf = 0.0f;
        if (R.parent >= 0 && (d.rOK[r] & 2) && R.Ltot >= kMinLength) wf = layers::widthFactor(R.rank, thr) * fadeIn;
        d.rWf[r] = wf;
        if (R.parent < 0) continue;
        R.dryWisp = R.dryLayer = R.dryMix = 0.f;
        if (!R.rev && dot(R.sweep.side, R.sweep.side) > .5f) {
            const auto& carrier = d.ch[R.c0];
            const float damp = std::max({wetGlobal, greaseIn, carrier.wetMean, carrier.clump});
            R.dryMix = 1.f - smooth01(damp / .42f);
            const float dry = layersDry * R.dryMix;
            R.dryLayer = dry * separate;
            if (dry > 0.f && loosen > 0.f && R.wetOk) {
                const float edge = sim.looseness(uint32_t(R.parent), sp);
                R.dryWisp = loosen * dry * clamp01(.91f * R.outerWisp + .76f * edge) * d.dryStyle.flyaways;
            }
        }
        d.rThin[r] = 1.0f - thinK * hs::wet::LookWet(std::max(wetGlobal, d.ch[R.c0].wetMean), greaseIn) * R.patch;
        if (d.rOK[r] & 1) {
            const V3* A = &d.anc[size_t(r) * kMaxOver];
            const V3 own = A[R.nO - 1] - d.ch[R.c0].root;
            ownMax2 = std::max(ownMax2, dot(own, own));
            aLo = vmin(aLo, A[0]);
            aHi = vmax(aHi, A[0]);
        }
    }

    d.evBed = bedOf(in.planes);
    d.evHead = pose.head;
    d.evDryOrigin = q.axisP;
    d.evDryAxis = q.axisD;
    d.evGuard = q.guard;
    d.evGuardAirX = q.guardAirX;
    d.evHeadIn = q.gIn;
    d.evWayOn = invertAffine(pose.head, d.evWayIn);
    d.evAir = wl * clamp01(p.wind);

    if (!bundle || fresh || teleport || !(p.wind > 0.0f))
        d.fanRelease = 0.0f;
    else if (running)
        d.fanRelease = std::lerp(q.looseAir, d.fanRelease, std::exp(-dtc * 10.0f));
    d.evWave = std::max(p.strandWave, 0.0f);
    const float relax = clamp01(d.evAir / 85.f) * (1.f - clamp01(sp.keepWaves));
    d.evShape = (d.helm || sim.helmetActive() || d.stats.tailBundle) ? 0.f :
        smooth01((d.lengthNow - .025f) / .135f);
    d.evSweep = (1.f - .46f * relax) * (1.f - smooth01(clamp01(std::isfinite(in.curl) ? in.curl : 0.f)));
    d.evCollapse = clamp01(sp.wetCollapse);
    d.evWetGrip = clamp01(sp.wetClump);
    d.evWetThin = d.stats.tailBundle ? 0.f : d.helm ? thinK * smooth01(styling / .82f) : thinK;
    const float lockJoin = clamp01(sp.wetLockClump);
    d.evWetLock = std::min(.975f, 1.24f * std::sqrt(d.evWetGrip) * lockJoin / (lockJoin + .065f));
    d.evCurl = std::clamp(sp.wetCurl, 0.0f, 3.0f);
    d.evMess = std::clamp(sp.wetMess, 0.0f, 3.0f);
    d.evCurlIn = clamp01(std::isfinite(in.curl) ? in.curl : 0.0f);
    d.evGrease = greaseIn;
    d.evCalmer = clamp01(sp.wetCalmer);
    d.evShRib = (sh || ng) && p.shellRibbon >= 0.0f;

    d.evShNeed = bundle && sh && p.shellRibbon >= 0.0f ? std::max(p.shellRibbon, 0.24f) : p.shellRibbon;
    d.evHeadC = q.headC;
    d.evHeadUp = q.headUp;
    d.evEase = carryOk ? (d.gearOnly ? 360.0f : kEaseRibbon) * dtc : 0.0f;
    d.evEasing = easing;
    d.evCarry = dHead;
    d.evBody = dTorso;
    {
        const float s = smooth01((d.stillT - kStillFrom) / (kStillLong - kStillFrom));
        d.evHold = !styleMoved && s > 0.01f ? kStillMove * std::min(dtAll, 0.02f) / (s * s) + 1.5f * stir : 0.0f;
    }
    d.evShSlack = d.gearOnly ? 0.0f : shLeft * (d.shHoldMax + 1.0f);
    d.evGearSlack = shLeft * (d.shHoldMax + 1.0f);

    {
        V3 lo = aLo, hi = aHi;
        for (const V3& v : d.x) { lo = vmin(lo, v); hi = vmax(hi, v); }
        const float pad = 2.5f + kWetLeanMax + 1.0f + (ownMax2 < 1e12f ? std::sqrt(ownMax2) : 0.0f) + (ng ? kGearRibbon : 0.0f);
        d.bLo = lo - V3{pad, pad, pad};
        d.bHi = hi + V3{pad, pad, pad};
        d.hasBounds = finite(d.bLo) && finite(d.bHi);
    }
    uint32_t bad = 0;
    float mp = 0.0f;
    for (const Impl::Chain& C : d.ch) { bad += C.bad; mp = std::max(mp, C.maxPush); }
    d.stats.nonFinite = bad;
    d.stats.maxPush = mp;
    d.stats.partnerPush = 0.0f;
    if (in.partnerHair)
        for (const Impl::Chain& C : d.ch) d.stats.partnerPush = std::max(d.stats.partnerPush, C.partnerPush);
    d.stats.asleep = nAsleep;
    d.stats.shellId = shId;
    d.stats.shellEase = sh ? d.shEase : 0.0f;
    d.stats.shellLookups = 0;
    if (!capeNow) {
        d.stats.capeTris = d.stats.capeHeld = d.stats.capeBehind = 0;
        d.stats.capeDeep = 0.0f;
    } else if ((d.frame & 3u) == 1u || capeTurn) {
        uint32_t behind = 0;
        float deep = 0.0f;
        for (size_t i = 0; i < d.x.size(); ++i) {
            uint8_t hint = d.shHint[i];
            const float dp = sh->overlayDepth(d.shFrame, d.x[i], hint);
            if (dp > 0.25f) {
                ++behind;
                deep = std::max(deep, dp);
            }
        }
        d.stats.capeTris = d.shFrame.ov->triangles();
        d.stats.capeHeld = d.shFrame.ov->held();
        d.stats.capeBehind = behind;
        d.stats.capeDeep = deep;
    }
    if (sh) {
        const uint32_t awake = G - nAsleep;
        d.stats.shellLookups = (dtc >= 1e-5f && !farSkip && !teleport) ? awake * uint32_t(n) * ((N - 1) * uint32_t(q.iters + 2) + 1) : 0;
        if ((d.frame & 127u) == 2u) {
            const auto ts = clk::now();
            float acc = 0.0f;
            for (size_t i = 0; i < d.x.size(); ++i) {
                V3 x = d.x[i], nv;
                uint8_t hint = d.shHint[i];
                bool cl;
                acc = std::max(acc, d.pushWorn(d.shFrame, x, 0.0f, (d.gearOnly ? 0.0f : shLeft * d.shHoldMax), nv, hint, cl));
            }
            d.stats.shellNs = std::chrono::duration<float, std::nano>(clk::now() - ts).count() / float(std::max<size_t>(d.x.size(), 1));
            d.stats.shellDeep = acc;
        }
    }
    d.shellId = shId;
    d.capeOn = capeNow;
    d.capeMove = capeMove;
    d.shPosePrev = shNow;
    d.shPrevOk = sh != nullptr;
    d.nGearPrev = ng;
    for (uint32_t i = 0; i < ng; ++i) {
        d.boxPrev[i] = d.boxNow[i];
        d.gearHalf[i] = gHalf[i];
        d.gearAt[i] = gAt[i];
    }
    d.stats.gearBoxes = ng;
    d.headPrev = pose.head;
    d.torsoPrev = torsoNow;
    d.colSig = sig;
    d.waterPrev = waterZ;
    d.wetPrev = wetGlobal;
    d.pPrev = p;
    d.pPrevSet = true;
    d.stepped = true;
    d.needDrape = false;
    ++d.frame;
    done();
}

void Hang::followTorso(const HangPose& solvedIn, const M34& shapeNow, const M34& torsoNow, float* dyn4, const V3* centre,
                       V3* move) const {
    const HangPose solved = drawnPose(solvedIn);
    const Impl& d = *d_;
    if (move) std::fill_n(move, size_t(d.K) * d.Q, V3{});
    if (!dyn4 || !d.ok || !d.stepped || !solved.hasTorso || d.helm) return;
    const trace::AtExit traced([&] {
        trace::Line("torso", trace::Sum(dyn4, size_t(d.K) * d.Q * 2 * 16));
        if (move) trace::Line("torsohand", trace::Sum(move, size_t(d.K) * d.Q * sizeof(V3)));
    });
    M34 invShape, invSpine, invHead;
    if (!invertAffine(shapeNow, invShape) || !invertAffine(solved.torso, invSpine) || !invertAffine(solved.head, invHead)) return;
    const M34 toHead = invHead * solved.shapeBone;
    M34 delta = (invShape * torsoNow) * (invSpine * solved.shapeBone);
    if (!finiteM(delta) || !finiteM(toHead)) return;
    float turn = 0.0f;
    for (int i = 0; i < 3; ++i) {
        delta.m[i][i] -= 1.0f;
        for (int j = 0; j < 3; ++j) turn += delta.m[i][j] * delta.m[i][j];
    }

    if (turn > 0.35f || (turn < 1e-7f && dot(trans(delta), trans(delta)) < 0.0004f)) return;
    const float scale = linScale(solved.shapeBone);
    if (!(scale > 1e-5f)) return;
    const float maxShift = 6.0f / scale;

    auto column = [&](int i) {
        return _mm_set_ps(-toHead.m[2][i], delta.m[2][i], delta.m[1][i], delta.m[0][i]);
    };
    const __m128 x = column(0), y = column(1), z = column(2), t = column(3);
    const __m128 xyz = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
    const __m128 half = _mm_set1_ps(0.5f);
    const uint32_t Q = d.Q;

    auto moveOf = [&](const __m128 c, bool atJoin, __m128& by) {
        const __m128 xy = _mm_add_ps(_mm_mul_ps(x, _mm_shuffle_ps(c,c,0x00)), _mm_mul_ps(y, _mm_shuffle_ps(c,c,0x55)));
        const __m128 v = _mm_add_ps(xy, _mm_add_ps(t, _mm_mul_ps(z, _mm_shuffle_ps(c,c,0xaa))));
        const float below = _mm_cvtss_f32(_mm_shuffle_ps(v,v,0xff));
        if (below <= 3.0f) return false;
        float w = smooth01((below - 3.0f) / 10.0f) * (atJoin ? 0.5f : 1.0f);
        const __m128 q = _mm_mul_ps(v, v);
        const float sq = _mm_cvtss_f32(q) + _mm_cvtss_f32(_mm_shuffle_ps(q,q,0x55)) + _mm_cvtss_f32(_mm_shuffle_ps(q,q,0xaa));
        if (sq > maxShift * maxShift) w *= maxShift / std::sqrt(sq);
        by = _mm_and_ps(_mm_mul_ps(v, _mm_set1_ps(w)), xyz);
        return true;
    };
    for (uint32_t r = 0; r < d.K; ++r) {
        if (!d.rShown[r]) continue;
        const uint32_t join = d.rib[r].nO;
        __m128 by;
        for (uint32_t i = join; centre && move && i < Q; ++i) {
            const V3& c = centre[size_t(r) * Q + i];
            if (moveOf(_mm_set_ps(0.0f, c.z, c.y, c.x), i == join, by))
                move[size_t(r) * Q + i] = {_mm_cvtss_f32(by), _mm_cvtss_f32(_mm_shuffle_ps(by,by,0x55)), _mm_cvtss_f32(_mm_shuffle_ps(by,by,0xaa))};
        }
        float* p = dyn4 + (size_t(r) * Q + join) * 8;
        for (uint32_t i = join; i < Q; ++i, p += 8) {
            const __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4);
            const __m128 ax = _mm_and_ps(a, xyz), bx = _mm_and_ps(b, xyz);
            if (!moveOf(_mm_mul_ps(_mm_add_ps(ax, bx), half), i == join, by)) continue;
            _mm_storeu_ps(p,     _mm_or_ps(_mm_andnot_ps(xyz, a), _mm_add_ps(ax, by)));
            _mm_storeu_ps(p + 4, _mm_or_ps(_mm_andnot_ps(xyz, b), _mm_add_ps(bx, by)));
        }
    }
}

void Hang::setFork(std::shared_ptr<const ForkTable> fork) { std::atomic_store(&d_->fork, std::move(fork)); }

void Hang::follow(const Hang& from, const SplitPart& part) {
    const Impl& m = *from.d_;
    const size_t K = m.K, G = m.G, N = m.N, Q = m.Q;
    std::shared_ptr<Impl::Split> split = d_->split;
    const bool missed = !split || split->open.size() != K || split->node.size() != G || d_->N != N || d_->Q != Q || d_->calls != m.calls;
    const bool whole = missed || d_->version != m.version;
    if (!split) split = std::make_shared<Impl::Split>();
    if (missed) {
        split->open.assign(K, 0);
        split->node.assign(G, 255);
    }
    std::unique_ptr<Impl> was;
    if (whole) {
        was = std::move(d_);
        d_ = std::make_unique<Impl>(m);
        d_->split = split;
    }
    Impl& d = *d_;
    Impl& old = was ? *was : d;
    d.needDrape = m.needDrape;

    std::vector<uint8_t> node(G, 255);
    for (size_t r = 0; r < K; ++r) {
        const Impl::Rib& R = d.rib[r];
        if (part.fork[r] == 255 || R.parent < 0) continue;
        const float arc = d.arcQ[r * Q + part.fork[r]] - R.lenOver;
        auto mark = [&](uint32_t c) {
            uint8_t k = 0;
            while (size_t(k) + 1 < N && d.gK[k + 1] * d.ch[c].L <= arc) ++k;
            node[c] = std::min(node[c], k);
        };
        uint32_t on[4];
        for (uint32_t i = 0, n = chainsOf(uint32_t(r), on); i < n; ++i) mark(on[i]);
    }
    auto rows = [&](auto Impl::* a, size_t first, size_t last, size_t each) {
        const auto& src = whole ? old.*a : m.*a;
        if ((d.*a).size() == src.size() && last * each <= src.size()) std::copy(src.begin() + first * each, src.begin() + last * each, (d.*a).begin() + first * each);
    };
    split->off.assign(G * N, V3{});
    for (size_t c = 0; c < G; ++c) {
        const bool stays = node[c] != 255 && split->node[c] != 255;
        const size_t b = c * N, e = b + N, below = stays ? b + node[c] + 1 : e;
        const V3 by = stays ? old.x[below - 1] - m.x[below - 1] : V3{};
        const size_t i0 = whole ? below : b, i1 = whole ? e : below;
        for (auto a : {&Impl::x, &Impl::xp, &Impl::nrm, &Impl::cd, &Impl::drawnNodes, &Impl::xq, &Impl::stAt, &Impl::stBy}) rows(a, i0, i1, 1);
        for (auto a : {&Impl::stN, &Impl::stHit, &Impl::shHint, &Impl::nClose, &Impl::hSide}) rows(a, i0, i1, 1);
        for (auto a : {&Impl::wet, &Impl::shHold}) rows(a, i0, i1, 1);
        rows(&Impl::gFace, i0, i1, kMaxGearBoxes);
        if (by.x != 0.0f || by.y != 0.0f || by.z != 0.0f)
            for (auto a : {&Impl::x, &Impl::xp, &Impl::xq, &Impl::stAt, &Impl::drawnNodes})
                for (size_t i = below; i < e; ++i) (d.*a)[i] -= by;
        for (size_t i = b; i < e; ++i) split->off[i] = d.x[i] - m.x[i];
        const Impl::Chain o = stays ? old.ch[c] : Impl::Chain{};
        Impl::Chain& C = d.ch[c];
        C = m.ch[c];
        if (stays) {
            C.quiet = o.quiet;
            C.beside = o.beside;
            C.asleep = o.asleep;
            C.sleepRoot = o.sleepRoot;
            C.bodyMask = o.bodyMask;
            C.shClose = o.shClose;
            C.maxPush = o.maxPush;
            C.handTime = o.handTime;
            C.partnerPush = o.partnerPush;
            C.capped = o.capped;
            C.touched = o.touched;
            C.ease = o.ease;
            C.helmWas = o.helmWas;
            C.wetMean = o.wetMean;
            C.clump = o.clump;
            C.bad = o.bad;
        }
    }
    std::vector<uint8_t> named(G, 0);
    for (size_t r = 0; r < K; ++r) {
        const bool open = part.fork[r] != 255, stays = open && split->open[r];
        split->open[r] = open;
        if (whole ? stays : open && !stays) {
            rows(&Impl::rLast, r, r + 1, Q);
            rows(&Impl::rPush, r, r + 1, Q);
            rows(&Impl::rimLoad, r, r + 1, Q);
            for (auto a : {&Impl::rHasLast, &Impl::rPushed, &Impl::rCut}) rows(a, r, r + 1, 1);
            for (auto a : {&Impl::rSeg, &Impl::rSegU}) rows(a, r, r + 1, 1);
            rows(&Impl::rHelm, r, r + 1, 3);
        }
        Impl::Rib& R = d.rib[r];
        R.wPh = m.rib[r].wPh;
        R.wF = m.rib[r].wF;
        if (!part.phase || R.parent < 0) continue;
        const float* ph = &part.phase[r * part.stride * 4];
        for (const uint32_t c : {R.c0, R.c1}) {
            if (named[c]) continue;
            named[c] = 1;
            if (node[c] == 255) continue;
            d.ch[c].part = true;
            d.ch[c].strandAsleep = m.ch[c].asleep;
            for (int a = 0; a < 4; ++a) {
                d.ch[c].strandPh[a] = m.ch[c].wavePh[a];
                d.ch[c].wavePh[a] = 6.2831853f * ph[a];
            }
        }
        if (!open) continue;
        R.wPh = 6.2831853f * ph[0];
        R.wF = 0.7f + 0.6f * part.iScale[r * part.stride];
    }
    split->node = std::move(node);
}

uint32_t Hang::chainsOf(uint32_t k, uint32_t* four) const {
    uint32_t n = 0;
    if (k >= d_->rib.size() || d_->rib[k].parent < 0) return n;
    const Impl::Rib& R = d_->rib[k];
    auto add = [&](uint32_t c) { if (std::find(four, four + n, c) == four + n) four[n++] = c; };
    add(R.c0);
    add(R.c1);
    if (R.wetOk) { add(R.wc0); add(R.wc1); }
    return n;
}
V3 Hang::chainEnd(uint32_t c) const { return chainNode(c, d_->N - 1); }
bool Hang::chainAsleep(uint32_t c) const { return c < d_->G && d_->ch[c].asleep; }
float Hang::partFree(uint32_t c) const { return c < d_->G ? kPartCalm * d_->ch[c].L : 0.0f; }

void Hang::drawnLines(const HangPose& poseNow, const uint8_t* fork, V3* centre, uint8_t* drawn) const {
    const Impl& d = *d_;
    std::fill_n(drawn, d.K, uint8_t(0));
    M34 inv;
    if (!d.ok || !d.stepped || !invertAffine(drawnPose(poseNow).shapeBone, inv)) return;
    auto one = [&](uint32_t r) {
        if (fork[r] == 255) return;
        V3 W[kMaxQ];
        bool fin = d.rib[r].parent >= 0 && (d.rOK[r] & 1) && d.rWf[r] > 0.0f && d.evalRibbon(r, W, true);
        for (uint32_t i = 0; i < d.Q && fin; ++i) {
            W[i] = inv.point(W[i]);
            fin = std::fabs(W[i].x) < 1e30f && std::fabs(W[i].y) < 1e30f && std::fabs(W[i].z) < 1e30f;
        }
        if (!fin) {
            d.rHasLast[r] = 0;
            d.rSeg[r] = d.rSegU[r] = 0.0f;
            d.rCut[r] = 0;
            return;
        }
        std::copy_n(W, d.Q, centre + size_t(r) * d.Q);
        drawn[r] = 1;
    };
    if (d.parallel && d.K >= 128) std::for_each(std::execution::par, d.order.begin(), d.order.end(), one);
    else for (uint32_t r = 0; r < d.K; ++r) one(r);
}

void Hang::write(const HangPose& poseNow, const layers::ShapeOut& out, const RibbonHand* hand) {
    const HangPose pose = drawnPose(poseNow);
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    Impl& d = *d_;
    d.stats.shown = 0;
    if (!d.ok || !out.dyn4) return;
    const uint32_t K = d.K, Q = d.Q;
    const trace::AtExit traced([&] {
        const size_t n = size_t(K) * Q * 2;
        trace::Line("ribbons", trace::Sum(out.dyn4, n * 16), trace::SumTangents(out.tan.bytes, out.tan.stride, n));
        if (hand) {
            const size_t rows = size_t(K) * Q * sizeof(V3);
            trace::Line("ribhand", trace::Sum(hand->own, rows), trace::Sum(hand->side, rows), trace::Sum(hand->centre, rows),
                        trace::Sum(hand->line, rows), trace::Sum(hand->curl, rows), trace::Sum(hand->turn, K * sizeof(RibbonTurn)));
        }
    });
    const std::shared_ptr<const ForkTable> forks = std::atomic_load(&d.fork);
    const uint8_t* const forkRow = forks && forks->row.size() == K ? forks->row.data() : nullptr;
    const float* const forkWidth = forks ? forks->factors(K, Q) : nullptr;
    M34 inv;

    if (!d.stepped || d.needDrape || !finiteM(pose.shapeBone) || !finiteM(pose.head) || !invertAffine(pose.shapeBone, inv)) {
        for (size_t v = 0; v < size_t(K) * Q * 2; ++v) out.dyn4[v * 4] = out.dyn4[v * 4 + 1] = out.dyn4[v * 4 + 2] = 0.0f;
        if (hand) {
            for (V3* rows : {hand->own, hand->side, hand->centre, hand->line, hand->curl})
                if (rows) std::fill_n(rows, size_t(K) * Q, V3{});
            if (hand->turn) std::fill_n(hand->turn, K, RibbonTurn{});
        }
        std::fill(d.rHasLast.begin(), d.rHasLast.end(), uint8_t(0));
        d.stats.segMax = d.stats.segLong = 0.0f;
        d.stats.segCut = 0;
        d.stats.msWrite = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
        return;
    }
    const float invScale = linScale(inv);
    const float widthScale = (std::isfinite(pose.widthScale) && pose.widthScale > 0.0f) ? pose.widthScale : 0.0f;

    float faceK = 0.0f, minHalfK = 0.0f;
    M34 boneRel = pose.shapeBone;
    M3 boneInv;
    bool okBone = false;
    V3 camRel{};
    if (pose.view && finite(pose.cam) && pose.focalPx > 1.0f && pose.focalPx < 1e6f) {
        faceK = pose.faceCamera > 0.0f ? std::min(pose.faceCamera, 1.0f) : 0.0f;
        minHalfK = (pose.minPixelWidth > 0.0f && pose.minPixelWidth < 64.0f) ? 0.5f * pose.minPixelWidth / pose.focalPx : 0.0f;
        camRel = pose.cam - trans(pose.shapeBone);
        boneRel.m[0][3] = boneRel.m[1][3] = boneRel.m[2][3] = 0.0f;
        okBone = invertLinear(boneRel, boneInv);
    }
    const bool viewOn = okBone && (faceK > 0.0f || minHalfK > 0.0f);
    const bool tanOn = out.tanRest && out.tan.bytes && out.tanRest->points == Q && out.tanRest->strands >= K;
    const V3 park = inv.point(d.ch[0].root);
    auto one = [&](uint32_t r) {
        const Impl::Rib& R = d.rib[r];
        V3 W[kMaxQ], C[kMaxQ], H[kMaxQ];
        V3 Hown[kMaxQ];
        bool haveOwn = false;
        V3 eyeDir[kMaxQ];
        bool haveEye = false;
        float wf = (R.parent >= 0 && (d.rOK[r] & 1)) ? d.rWf[r] : 0.0f;
        V3* const curl = hand && hand->curl ? hand->curl + size_t(r) * Q : nullptr;
        bool fin = wf > 0.0f && d.evalRibbon(r, W, true, curl);
        for (uint32_t i = 0; i < Q && fin; ++i) {
            C[i] = inv.point(W[i]);
            fin = std::fabs(C[i].x) < 1e30f && std::fabs(C[i].y) < 1e30f && std::fabs(C[i].z) < 1e30f;
        }
        if (!fin) {
            d.rHasLast[r] = 0;
            if (r < d.rWayOk.size()) d.rWayOk[r] = 0;
            d.rSeg[r] = d.rSegU[r] = 0.0f;
            d.rCut[r] = 0;
            V3 at = park, atW = d.ch[0].root;
            if (R.parent >= 0 && (d.rOK[r] & 1)) {
                const V3 a0 = inv.point(d.anc[size_t(r) * kMaxOver]);
                if (std::fabs(a0.x) < 1e30f && std::fabs(a0.y) < 1e30f && std::fabs(a0.z) < 1e30f) {
                    at = a0;
                    atW = d.anc[size_t(r) * kMaxOver];
                }
            }
            for (uint32_t i = 0; i < Q; ++i) { C[i] = at; W[i] = atW; }
            if (curl) std::fill_n(curl, Q, V3{});
            wf = 0.0f;
        }

        const uint32_t fork = forkRow && forkRow[r] < Q ? forkRow[r] : Q;
        RibbonTurn* const turn = hand && hand->turn ? hand->turn + r : nullptr;
        if (turn) {
            *turn = RibbonTurn{};
            turn->share = wf;
            turn->row = fork < Q ? fork : 255u;
            turn->close = R.wetOk ? d.evCollapse * hs::wet::LookWet(d.ch[R.c0].clump, d.evGrease) : 0.0f;
        }
        if (wf > 0.0f) {
            const V3 sd = unitOr(lin(inv, lin(pose.head, R.side0)), V3{1.0f, 0.0f, 0.0f});
            const float ws = d.rThin[r] * widthScale * invScale;
            const float water = R.wetOk && !R.rev ? d.ch[R.c0].clump : 0.f;
            const float thin = d.evWetThin * water * water;
            const float* hw = &d.halfW[size_t(r) * Q];
            const float dryShare = d.evShape * (1.f - .68f * smooth01(hs::wet::LookWet(d.ch[R.c0].clump, d.evGrease)));

            const float ends = 1.f + R.dryMix * (d.dryStyle.ends - 1.f);
            const float endShare = dryShare * (ends > 1.f ? 1.f + .25f * (ends - 1.f) : ends);
            const float lockShare = R.dryLayer * d.dryStyle.separation;
            const auto* taper = dryShare > .001f && !d.tabSweep.empty() && dot(R.sweep.side, R.sweep.side) > .5f
                ? &d.tabSweep[size_t(r) * Q] : nullptr;

            V3 tPrev{0.0f, 0.0f, 0.0f};
            V3 prev = sd;
            for (uint32_t i = 0; i < Q; ++i) {
                const V3 Traw = i == 0 ? C[1] - C[0] : (i + 1 == Q ? C[Q - 1] - C[Q - 2] : C[i + 1] - C[i - 1]);
                const float t2 = dot(Traw, Traw);
                V3 hd = prev;
                if (t2 > 1e-12f) {
                    const V3 T = Traw * (1.0f / std::sqrt(t2));
                    if (dot(tPrev, tPrev) > 0.5f) {
                        const float c = dot(tPrev, T);
                        if (c > -0.999f) hd = prev - (tPrev + T) * (dot(prev, T) / (1.0f + c));
                    }
                    hd = hd - T * dot(hd, T);
                    const float hl2 = dot(hd, hd);
                    if (hl2 > 1e-6f) {
                        hd *= 1.0f / std::sqrt(hl2);
                    } else {
                        const V3 alt = std::fabs(T.z) < 0.9f ? V3{0.0f, 0.0f, 1.0f} : V3{1.0f, 0.0f, 0.0f};
                        hd = unitOr(cross(T, alt), prev);
                    }
                    if (dot(hd, prev) < 0.0f) hd = hd * -1.0f;
                    tPrev = T;
                    prev = hd;
                }
                H[i] = hd * (hw[i] * ws);
                if (taper && i >= R.nO)
                    H[i] *= (1.f - endShare * taper[i].taper) * (1.f - std::min(.90f, R.dryWisp * taper[i].narrow)) *
                            (1.f - lockShare * taper[i].lockThin);
                if (thin > 0.f && R.L > 1e-4f) {
                    const float t = clamp01((d.arcQ[size_t(r) * Q + i] - R.lenOver) / R.L);
                    const float u = i < R.nO ? R.uJ * float(R.ja + i) / float(std::max(1u, uint32_t(R.jb))) :
                                    R.uJ + (1.f - R.uJ) * t;
                    const float cover = std::max(R.wetCrown, wet::Lock::cap(u)) *
                                        (1.f - smooth01(t * R.L / 9.f));
                    const float restore = (.88f * water * cover) * (1.f / std::max(.15f, d.rThin[r]) - 1.f);
                    H[i] *= (1.f + restore) * R.lock.width(u, thin * (1.f - cover));
                    if (R.wide > 1.f && i >= R.nO) {
                        const float wide = smooth01(float(i + 1 - R.nO) / 3.f) * smooth01((1.f - t) / .12f);
                        H[i] *= 1.f - (1.f - 1.f / R.wide) * wide * std::min(1.f, 2.f * thin);
                    }
                }
            }
            if (forkWidth)
                for (uint32_t i = 0; i < Q; ++i) H[i] *= forkWidth[size_t(r) * Q + i];
            if (hand && hand->own)
                for (uint32_t i = 0; i < Q; ++i) hand->own[size_t(r) * Q + i] = H[i] * wf;
            if (viewOn && faceK > 0.0f && tanOn && out.tan.ownSide) {
                std::copy(H, H + Q, Hown);
                haveOwn = true;
            }

            haveEye = viewOn && tanOn && out.tan.ownSide;
            if (viewOn) viewRibbon(Q, C, H, &boneRel, &boneInv, &okBone, 0, camRel, faceK, minHalfK, haveEye ? eyeDir : nullptr, turn);

            for (uint32_t i = 0; i < R.nO; ++i) H[i] *= 1.0f + R.crown[i];
            if (R.nO > 0 && R.nO < Q) H[R.nO] *= 1.0f + 0.35f * R.crown[R.nO - 1];
            if (wf < 1.0f) for (uint32_t i = 0; i < Q; ++i) H[i] *= wf;
            d.rShown[r] = 1;
        } else {
            for (uint32_t i = 0; i < Q; ++i) H[i] = {};
            if (hand && hand->own) std::fill_n(hand->own + size_t(r) * Q, Q, V3{});
            d.rShown[r] = 0;
        }
        if (hand && hand->side) std::copy_n(H, Q, hand->side + size_t(r) * Q);
        for (uint32_t i = fork + 1; i < Q; ++i) H[i] = {};
        if (hand && hand->centre) std::copy_n(C, Q, hand->centre + size_t(r) * Q);
        if (hand && hand->line) std::copy_n(W, Q, hand->line + size_t(r) * Q);
        float* dst = out.dyn4 + size_t(r) * Q * 2 * 4;
        for (uint32_t i = 0; i < Q; ++i) {
            const V3& c = i == fork + 1 ? C[fork] : C[i];
            const V3 v0 = c - H[i], v1 = c + H[i];
            float* o = dst + size_t(i) * 8;
            o[0] = v0.x; o[1] = v0.y; o[2] = v0.z;
            o[4] = v1.x; o[5] = v1.y; o[6] = v1.z;
        }
        if (tanOn) packStrandTangents(*out.tanRest, r, C, H, out.snap, out.tan, out.dyn4, haveOwn ? Hown : nullptr, haveEye ? eyeDir : nullptr);
    };
    if (d.parallel && K >= 128) std::for_each(std::execution::par, d.order.begin(), d.order.end(), one);
    else for (uint32_t r = 0; r < K; ++r) one(r);
    uint32_t nShown = 0;
    for (const uint8_t s : d.rShown) nShown += s;
    d.stats.shown = nShown;
    d.stats.helmUnder = d.stats.helmHeld = d.stats.helmThrough = 0;
    if (d.helm)
        for (uint32_t r = 0; r < K; ++r) {
            if (!d.rShown[r]) continue;
            d.stats.helmUnder += d.rHelm[size_t(r) * 3];
            d.stats.helmHeld += d.rHelm[size_t(r) * 3 + 1];
            d.stats.helmThrough += d.rHelm[size_t(r) * 3 + 2];
        }
    {
        float sm = 0.0f, su = 0.0f;
        uint32_t cut = 0;
        for (uint32_t r = 0; r < K; ++r) {
            sm = std::max(sm, d.rSeg[r]);
            su = std::max(su, d.rSegU[r]);
            cut += d.rCut[r];
        }
        d.stats.segMax = sm;
        d.stats.segLong = su;
        d.stats.segCut = cut;
    }
    if (!d.evReplay && d.evShRib && d.shell) d.stats.shellLookups += nShown * (Q > 3 ? Q - 3 : Q);
    d.stats.msWrite = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
}

void Hang::buildUV(std::vector<float>& uvOut) const {
    const Impl& d = *d_;
    uvOut.assign(size_t(vertexCount()) * 2, 0.0f);
    if (!d.ok || !d.hasUV) return;
    const uint32_t K = d.K, Q = d.Q, P = d.P;
    const float P1 = float(P - 1);
    for (uint32_t r = 0; r < K; ++r) {
        const Impl::Rib& R = d.rib[r];
        if (R.parent < 0) continue;
        const float* uc = &d.uvC[size_t(r) * P * 2];
        const float* aq = &d.arcQ[size_t(r) * Q];
        const uint32_t nO = std::max<uint32_t>(R.nO, 1u);
        const float Lp = std::max(R.Lp, 1e-3f);
        const uint32_t jaL = R.rev ? (P - 1u - R.ja) : R.ja;
        const float tA = float(jaL) / P1;
        const float sJ = aq[nO - 1], sT = std::max(aq[Q - 1], sJ + 1e-4f);

        const float tJ0 = float(jaL + nO - 1) / P1;
        const float hi = std::min(std::max(R.uvHi, std::min(tJ0, 0.9f) + 0.05f), 0.95f);
        const float tJ = std::min(tJ0, hi);
        const float lo = std::min(R.uvLo, hi - 0.2f), span = hi - lo;

        const float noTurn = std::max(kUvNoTurn, kUvNoTurnShare * (sT - sJ));
        const float sWant = std::max(sJ + noTurn, sJ + (hi - tJ) * Lp);
        uint32_t iT = Q;
        for (uint32_t i = nO; i + 1 < Q; ++i)
            if (aq[i] >= sWant - 1e-4f) { iT = i; break; }
        const float sTurn = iT < Q ? aq[iT] : sT;
        const int n = iT < Q ? std::max(0, 2 * int(std::lround(((sT - sTurn) / Lp - (1.0f - hi)) / (2.0f * span)))) : 0;
        for (uint32_t i = 0; i < Q; ++i) {
            float t;
            if (i < nO) {
                t = std::min(float(jaL + i) / P1, hi);
            } else if (iT >= Q) {
                t = tJ + (1.0f - tJ) * clamp01((aq[i] - sJ) / (sT - sJ));
            } else if (i <= iT) {
                t = tJ + (hi - tJ) * clamp01((aq[i] - sJ) / std::max(sTurn - sJ, 1e-4f));
            } else {
                const float f = clamp01((aq[i] - sTurn) / std::max(sT - sTurn, 1e-4f));
                t = foldUv(hi, hi, lo, n, f * (float(n) * span + (1.0f - hi)));
            }
            const float fj = clamp01(t) * P1;
            const uint32_t j = std::min(uint32_t(fj), P - 2);
            const float a = fj - float(j);
            const float cu = uc[j * 2] + (uc[(j + 1) * 2] - uc[j * 2]) * a;
            const float cv = uc[j * 2 + 1] + (uc[(j + 1) * 2 + 1] - uc[j * 2 + 1]) * a;
            const float e = R.uvDens * d.halfW[size_t(r) * Q + i];
            float* o = &uvOut[(size_t(r) * Q + i) * 4];
            o[0] = std::clamp(cu - R.uvDir[0] * e, R.uvBox[0], R.uvBox[2]);
            o[1] = std::clamp(cv - R.uvDir[1] * e, R.uvBox[1], R.uvBox[3]);
            o[2] = std::clamp(cu + R.uvDir[0] * e, R.uvBox[0], R.uvBox[2]);
            o[3] = std::clamp(cv + R.uvDir[1] * e, R.uvBox[1], R.uvBox[3]);
        }
    }
}

uint32_t Hang::strands() const { return d_->K; }
uint32_t Hang::points() const { return d_->Q; }
uint32_t Hang::uvVersion() const { return d_->uvVer; }
float Hang::lengthNow() const { return d_->lengthNow; }
float Hang::flyawayScale() const { return d_->evFlyaways; }
float Hang::waveScale() const { return d_->evWaves; }
bool Hang::anythingShown() const { return d_->stats.shown > 0; }
bool Hang::bounds(V3& lo, V3& hi) const {
    if (!d_->ok || !d_->stepped || !d_->hasBounds) return false;
    lo = d_->bLo;
    hi = d_->bHi;
    return true;
}
void Hang::reset() { d_->needDrape = true; }
bool Hang::saveWarmState(WarmState& out) const {
    if (!d_ || !d_->ok || !d_->stepped || d_->x.empty()) return false;
    const Impl& d = *d_;
    out.G = d.G;
    out.N = d.N;
    out.lengthNow = d.lengthNow;
    out.variationNow = d.variationNow;
    out.headPrev = d.headPrev;
    out.torsoPrev = d.torsoPrev;
    out.x = d.x;
    out.xp = d.xp;
    out.drawnNodes = d.drawnNodes;
    out.wet = d.wet;
    out.drawHistory = d.drawHistory;
    return true;
}
bool Hang::restoreWarmState(const WarmState& in) {
    if (!d_ || !d_->ok) return false;
    Impl& d = *d_;
    if (in.G != d.G || in.N != d.N || in.x.size() != d.x.size() || in.xp.size() != d.xp.size() || in.wet.size() != d.wet.size())
        return false;
    const bool lvChanged = in.lengthNow != d.lengthNow || in.variationNow != d.variationNow;
    d.x = in.x;
    d.xp = in.xp;
    d.wet = in.wet;
    d.stAt = in.x;
    d.xq = in.x;
    d.headPrev = in.headPrev;
    d.torsoPrev = in.torsoPrev;
    d.lengthNow = in.lengthNow;
    d.variationNow = in.variationNow;
    if (in.drawnNodes.size() == d.drawnNodes.size()) {
        d.drawnNodes = in.drawnNodes;
        d.drawHistory = in.drawHistory;
    }
    if (lvChanged && d.pPrevSet) d.rebuild(d.pPrev);
    d.changed();
    d.stepped = true;
    d.needDrape = false;
    return true;
}
const HangStats& Hang::stats() const { return d_->stats; }
V3 Hang::ribbonPoint(uint32_t k, uint32_t j) const {
    const Impl& d = *d_;
    if (!d.ok || !d.stepped || k >= d.K || j >= d.Q || d.rib[k].parent < 0 || !(d.rOK[k] & 1)) return {};
    V3 W[kMaxQ];
    if (!(d.rWf[k] > 0.0f) || !d.evalRibbon(k, W)) return d.anc[size_t(k) * kMaxOver];
    return W[j];
}
V3 Hang::chainNode(uint32_t c, uint32_t j) const {
    const size_t i = size_t(c) * d_->N + j;
    return (c < d_->G && j < d_->N && i < d_->x.size()) ? d_->x[i] : V3{};
}
float Hang::fallWeight(uint32_t mainStrand) const { return mainStrand < d_->fall.size() ? d_->fall[mainStrand] : 0.0f; }
uint8_t Hang::growState(uint32_t mainStrand) const { return mainStrand < d_->grow.size() ? d_->grow[mainStrand] : uint8_t(kGrowNotDrawn); }
const uint8_t* Hang::ribbonContact(uint32_t k) const {
    const auto& d = *d_;
    return d.ok && d.stepped && k < d.K && d.Q && d.rHasLast[k] ? &d.rimLoad[size_t(k) * d.Q] : nullptr;
}
bool Hang::ribbonDrawn(uint32_t k) const {
    return d_->ok && d_->stepped && k < d_->rib.size() && k < d_->rWf.size() && d_->rib[k].parent >= 0 && (d_->rOK[k] & 1) && d_->rWf[k] > 0.5f;
}
int32_t Hang::cutOf(uint32_t k) const { return k < d_->rib.size() && d_->rib[k].parent >= 0 ? int32_t(d_->rib[k].jb) : -1; }
int32_t Hang::startOf(uint32_t k) const { return k < d_->rib.size() && d_->rib[k].parent >= 0 ? int32_t(d_->rib[k].ja) : -1; }
int32_t Hang::parentOf(uint32_t k) const { return k < d_->rib.size() ? d_->rib[k].parent : -1; }
int32_t Hang::coverCutOf(uint32_t s) const {
    const Impl& d = *d_;
    if (s >= d.coverRib.size()) return -1;
    if (d.coverRib[s] >= 0) {
        if (s < d.coverAlways.size() && d.coverAlways[s]) return d.stepped ? int32_t(d.coverJa[s]) : -1;
        return ribbonDrawn(uint32_t(d.coverRib[s])) ? int32_t(d.coverJa[s]) : -1;
    }

    const int32_t k = s < d.ownRib.size() ? d.ownRib[s] : -1;
    if (k >= 0 && size_t(k) < d.rOK.size() && (d.rOK[size_t(k)] & 4) && d.stepped) return int32_t(d.rib[size_t(k)].ja);
    return -1;
}

bool Hang::ribbonRest(uint32_t k, RibbonRest& out) const {
    const Impl& d = *d_;
    if (!d.built || k >= d.rib.size() || d.rib[k].parent < 0) return false;
    out.arc = &d.arcQ[size_t(k) * d.Q];
    out.half = &d.halfW[size_t(k) * d.Q];
    out.own = d.rib[k].nO;
    out.joinArc = d.rib[k].lenOver;
    out.joinU = d.rib[k].uJ;
    out.free = d.rib[k].L;
    return true;
}
float Hang::ribbonShare(uint32_t k) const { return d_->ok && k < d_->rib.size() && k < d_->rWf.size() && d_->rib[k].parent >= 0 ? d_->rWf[k] : 0.0f; }

}
