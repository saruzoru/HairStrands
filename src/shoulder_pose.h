// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace hs::shoulder {
enum Kind : uint8_t { kNone = 0, kClavicle = 1, kArm = 2, kPauldron = 3 };

inline Kind Classify(const std::string& low, int& side) {
    side = -1;
    if (low.find("npc r ") != std::string::npos || low.find("[r") != std::string::npos) side = 0;
    else if (low.find("npc l ") != std::string::npos || low.find("[l") != std::string::npos) side = 1;
    else if (low.rfind("r ", 0) == 0 || low.find(" r ") != std::string::npos) side = 0;
    else if (low.rfind("l ", 0) == 0 || low.find(" l ") != std::string::npos) side = 1;
    if (side < 0) return kNone;
    if (low.find("clavicle") != std::string::npos) return kClavicle;
    if (low.find("pauldron") != std::string::npos) return kPauldron;
    for (const char* w : {"upperarm", "forearm", "hand", "finger", "thumb"})
        if (low.find(w) != std::string::npos) return kArm;
    return kNone;
}

struct Idle { float clav[2][4], arm[2][4], paul[2][4], paulTo[2][3]; };
inline constexpr Idle kIdleFemale{{{0.03784f, -0.00202f, 0.08212f, 0.99590f}, {0.04295f, 0.00371f, -0.07120f, 0.99653f}},
                                  {{-0.07470f, 0.20279f, -0.06247f, 0.97437f}, {-0.09672f, -0.20592f, 0.00431f, 0.97377f}},
                                  {{-0.06068f, 0.07330f, 0.09786f, 0.99064f}, {-0.02044f, 0.03408f, 0.02717f, 0.99884f}},
                                  {{10.863f, 2.627f, 14.972f}, {-12.157f, 1.135f, 14.380f}}};
inline constexpr Idle kIdleMale{{{0.00929f, 0.04068f, 0.11263f, 0.99276f}, {0.01399f, 0.03938f, 0.02138f, 0.99890f}},
                                {{-0.08295f, 0.08372f, 0.12061f, 0.98568f}, {0.03507f, -0.08726f, 0.00560f, 0.99555f}},
                                {{-0.01565f, 0.06937f, 0.05251f, 0.99609f}, {0.02032f, -0.02204f, -0.00513f, 0.99954f}},
                                {{12.037f, 3.767f, 12.796f}, {-11.080f, 0.639f, 14.554f}}};
inline constexpr float kClavJoint[3] = {1.695f, 5.887f, 19.454f};
inline constexpr float kArmJoint[3] = {12.969f, -1.344f, 15.231f};
inline constexpr float kPaulJoint[3] = {11.107f, 1.016f, 13.864f};
inline constexpr float kJointSlack = 8.0f;

struct Pose {
    V3 jc[2], ju[2], juTo[2];
    M3 rc[2], ra[2];
    V3 jp[2], jpTo[2];
    M3 rp[2];
    bool ok = false;
};

inline M3 FromQuat(const float* q) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    M3 r;
    r.m[0][0] = 1 - 2 * (y * y + z * z); r.m[0][1] = 2 * (x * y - z * w);     r.m[0][2] = 2 * (x * z + y * w);
    r.m[1][0] = 2 * (x * y + z * w);     r.m[1][1] = 1 - 2 * (x * x + z * z); r.m[1][2] = 2 * (y * z - x * w);
    r.m[2][0] = 2 * (x * z - y * w);     r.m[2][1] = 2 * (y * z + x * w);     r.m[2][2] = 1 - 2 * (x * x + y * y);
    return r;
}
inline M3 Mul(const M3& a, const M3& b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return r;
}
inline M3 Transposed(const M3& a) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
    return r;
}

struct Turns {
    M3 clav[2], arm[2];
    bool on = false;
};
inline float AngleBetween(const M3& a, const M3& b) {
    float t = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) t += a.m[i][j] * b.m[i][j];
    return std::acos(std::clamp(0.5f * (t - 1.0f), -1.0f, 1.0f)) * 57.29578f;
}
inline M3 Rotation(const M34& t) {
    M3 r;
    for (int c = 0; c < 3; ++c) {
        const float l = std::max(len(V3{t.m[0][c], t.m[1][c], t.m[2][c]}), 1e-6f);
        for (int i = 0; i < 3; ++i) r.m[i][c] = t.m[i][c] / l;
    }
    return r;
}

inline M3 TurnOf(const M34& restSpine, const M34& rest, const M34& spine, const M34& now) {
    const M3 from = Mul(Transposed(Rotation(restSpine)), Rotation(rest)), to = Mul(Transposed(Rotation(spine)), Rotation(now));
    return Mul(to, Transposed(from));
}

inline M3 Blend(const M3& a, const M3& b, float w) {
    V3 c[3];
    for (int k = 0; k < 3; ++k) c[k] = V3{a.m[0][k] + (b.m[0][k] - a.m[0][k]) * w, a.m[1][k] + (b.m[1][k] - a.m[1][k]) * w, a.m[2][k] + (b.m[2][k] - a.m[2][k]) * w};
    const float lx = len(c[0]);
    if (!(lx > 0.1f)) return b;
    const V3 x = c[0] * (1.0f / lx), y0 = c[1] - x * dot(c[1], x);
    const float ly = len(y0);
    if (!(ly > 0.1f)) return b;
    const V3 y = y0 * (1.0f / ly), z{x.y * y.z - x.z * y.y, x.z * y.x - x.x * y.z, x.x * y.y - x.y * y.x};
    M3 r;
    const V3 o[3] = {x, y, z};
    for (int k = 0; k < 3; ++k) { r.m[0][k] = o[k].x; r.m[1][k] = o[k].y; r.m[2][k] = o[k].z; }
    return r;
}

inline bool Make(const M34& spine2, bool female, const V3* const jc[2], const V3* const ju[2], Pose& out, const V3* const jp[2] = nullptr,
                 const Turns* turns = nullptr) {
    out.ok = false;
    M3 B;
    for (int c = 0; c < 3; ++c) {
        const float l = std::sqrt(spine2.m[0][c] * spine2.m[0][c] + spine2.m[1][c] * spine2.m[1][c] + spine2.m[2][c] * spine2.m[2][c]);
        if (!(l > 1e-6f) || !std::isfinite(l)) return false;
        for (int r = 0; r < 3; ++r) B.m[r][c] = spine2.m[r][c] / l;
    }
    const M3 Bt = Transposed(B);
    const Idle& id = female ? kIdleFemale : kIdleMale;
    for (int s = 0; s < 2; ++s) {
        const float sx = s == 0 ? 1.0f : -1.0f;
        const V3 dc = spine2.point(V3{sx * kClavJoint[0], kClavJoint[1], kClavJoint[2]});
        const V3 du = spine2.point(V3{sx * kArmJoint[0], kArmJoint[1], kArmJoint[2]});
        out.jc[s] = (jc && jc[s] && finite(*jc[s]) && len(*jc[s] - dc) < kJointSlack) ? *jc[s] : dc;
        out.ju[s] = (ju && ju[s] && finite(*ju[s]) && len(*ju[s] - du) < kJointSlack) ? *ju[s] : du;
        out.rc[s] = Mul(Mul(B, FromQuat(id.clav[s])), Bt);
        out.ra[s] = Mul(Mul(B, FromQuat(id.arm[s])), Bt);
        out.juTo[s] = out.jc[s] + out.rc[s].mul(out.ju[s] - out.jc[s]);
        const V3 dp = spine2.point(V3{sx * kPaulJoint[0], kPaulJoint[1], kPaulJoint[2]});
        out.jp[s] = (jp && jp[s] && finite(*jp[s]) && len(*jp[s] - dp) < kJointSlack) ? *jp[s] : dp;
        out.jpTo[s] = out.jp[s] + (spine2.point(V3{id.paulTo[s][0], id.paulTo[s][1], id.paulTo[s][2]}) - dp);
        out.rp[s] = Mul(Mul(B, FromQuat(id.paul[s])), Bt);
        if (turns && turns->on) {
            const M3 idle = out.rc[s];
            out.rc[s] = Mul(Mul(B, turns->clav[s]), Bt);
            out.ra[s] = Mul(Mul(B, turns->arm[s]), Bt);
            out.juTo[s] = out.jc[s] + out.rc[s].mul(out.ju[s] - out.jc[s]);
            const M3 on = Mul(out.rc[s], Transposed(idle));
            out.jpTo[s] = out.jc[s] + on.mul(out.jpTo[s] - out.jc[s]);
            out.rp[s] = Mul(on, out.rp[s]);
        }
    }
    out.ok = true;
    return true;
}

inline V3 Move(const Pose& P, const V3& p, const float wc[2], const float wa[2], const float* wp = nullptr) {
    if (!P.ok) return p;
    V3 d{};
    for (int s = 0; s < 2; ++s) {
        if (wc[s] > 0.0f) d += (P.jc[s] + P.rc[s].mul(p - P.jc[s]) - p) * wc[s];
        if (wa[s] > 0.0f) d += (P.juTo[s] + P.ra[s].mul(p - P.ju[s]) - p) * wa[s];
        if (wp && wp[s] > 0.0f) d += (P.jpTo[s] + P.rp[s].mul(p - P.jp[s]) - p) * wp[s];
    }
    return p + d;
}

struct SleeveFit {
    struct Band {
        float loX = 12, hiX = -12, loY = 12, hiY = -12;
        unsigned hits = 0;
    } band[2];

    void sample(V3 p) {
        if (!finite(p) || p.z < -2 || p.z > 19 || p.x * p.x + p.y * p.y > 121.0f) return;
        auto& b = band[p.z < 10 ? 0 : 1];
        b.loX = std::min(b.loX, p.x);
        b.hiX = std::max(b.hiX, p.x);
        b.loY = std::min(b.loY, p.y);
        b.hiY = std::max(b.hiY, p.y);
        ++b.hits;
    }

    unsigned append(const M34& bone, Capsule* dst) const {
        const float scale = len(V3{bone.m[0][2], bone.m[1][2], bone.m[2][2]});
        if (!(scale > 0.1f && scale < 5.0f)) return 0;
        unsigned count = 0;
        for (int i = 0; i < 2; ++i) {
            const auto& b = band[i];
            const float dx = b.hiX - b.loX, dy = b.hiY - b.loY;
            if (b.hits < 12 || dx < 7 || dy < 8 || std::max(dx, dy) < (i ? 11.5f : 12.5f)) continue;
            const float x = std::clamp(0.5f * (b.loX + b.hiX), -1.0f, 1.0f);
            const float y = std::clamp(0.5f * (b.loY + b.hiY), -0.7f, 0.7f);
            const float radius = std::min(0.5f * std::max(dx, dy) + 0.25f, i ? 7.25f : 8.6f);
            dst[count++] = {bone.point({x, y, i ? 11.5f : 3.5f}),
                            bone.point({x, y, i ? 16.0f : 7.5f}), radius * scale};
        }
        return count;
    }
};

struct Follow {
    V3 center{}, across{}, up{}, move[2]{};
    bool on = false, wornRim = false;

    void set(const V3 idle[2], const V3 live[2], V3 axis) {
        const float span = len(idle[0] - idle[1]);
        const float height = len(axis);
        if (!(span > 8 && span < 80 && height > 1 && height < 60)) return;
        center = (idle[0] + idle[1]) * 0.5f;
        across = (idle[0] - idle[1]) * (26.0f / (span * span));
        up = axis * (26.0f / (span * height));
        for (int i = 0; i < 2; ++i) {
            const V3 offset = live[i] - idle[i];
            const float l = len(offset);
            if (!(l < span * 0.5f)) continue;
            move[i] = offset * (l > span * 0.14f ? span * 0.14f / l : 1.0f);
            on = true;
        }
    }

    V3 shift(const V3& p, float& margin) const {
        const auto d = p - center;
        const float x = dot(d, across);
        const float z = dot(d, up);
        if (std::fabs(x) <= 4 || z > 12 || z < -18) return {};
        const float w = std::clamp(std::min((std::fabs(x) - 4.0f) / 6.0f,
                          std::min((12.0f - z) * 0.25f, (z + 18.0f) * 0.125f)), 0.0f, 1.0f);
        margin += 0.22f * w;
        return move[x < 0] * w;
    }
};

}
