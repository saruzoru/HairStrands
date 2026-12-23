// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hs {
struct ShellTri { V3 a, b, c; };

struct ShellOptions {
    int azBins = 288;
    int elBins = 73;
    float zStep = 0.125f;
    float clearance = 0.4f;
    float outClear = 0.3f;
    float layerGap = 4.0f;
    float headGap = 0.2f;
    float minHit = 1.0f;

    float sideGapMax = 120.0f;
    float faceHalf = 50.0f;
    float backHalf = 35.0f;

    bool smoothQuery = true;
};

inline ShellOptions shellOptionsFor(float fitMargin) {
    ShellOptions o;
    const float m = std::isfinite(fitMargin) ? fitMargin : 0.75f;
    o.clearance = std::min(std::max(0.5f * m, 0.25f), 1.0f) + 0.05f;
    return o;
}

struct ShellInfo {
    uint32_t tris = 0, headTris = 0;
    uint32_t rays = 0;
    uint32_t covered = 0;
    uint32_t hiddenOnly = 0;
    uint32_t closed = 0;
    uint32_t rows = 0;
    float ms = 0.0f;
    uint32_t threads = 1;
    V3 lo{}, hi{};
    std::string err;
};

class HelmetShell {
public:

    bool build(const std::vector<ShellTri>& helmet, const std::vector<ShellTri>& head, const V3& O, const ShellOptions& o,
               ShellInfo& info, int threads = 1);
    struct Q {
        V3 ro;
        float r = 0.0f;
        float lim = 0.0f;
        float out = 0.0f;
        float dip = 0.0f;

        float flr = 0.0f;
        bool open = false;
    };

    inline bool query(const V3& x, Q& q) const;

    bool rayExact(const V3& ro, const V3& dir, float& lim, float& out) const;
    const V3& origin() const { return O_; }
    float outClear() const { return opt_.outClear; }
    float clearance() const { return opt_.clearance; }

    bool entersUnder(const Q& q) const { return q.r <= q.out - opt_.outClear + 0.15f; }

    bool inFace(const V3& x) const {
        const float dx = x.x - O_.x, dy = x.y - O_.y;
        return dy > 0.0f && dy * dy > (dx * dx + dy * dy) * faceCos2_;
    }
    const V3& lo() const { return lo_; }
    const V3& hi() const { return hi_; }
    float zBottom() const { return zLo_; }
    size_t bytes() const { return cell_.size() * sizeof(Cell); }

private:
    struct Node { V3 lo, hi; uint32_t left = 0, right = 0, first = 0, count = 0; };
    struct Bvh {
        std::vector<ShellTri> tris;
        std::vector<Node> nodes;
        void build();
        uint32_t buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth);

        int hits(const V3& o, const V3& d, float tMin, float tMax, float* out, int cap) const;
        bool farthest(const V3& o, const V3& d, float tMax, float& t) const;
    };
    void cellValue(const V3& ro, const V3& dir, float& lim, float& out, float& flr, int& kind) const;
    void closeSideOpenings(std::vector<uint8_t>& kinds);
    inline bool sample(size_t base, int n, float u, float v, Q& q) const;

    struct Cell { float lim, out, dip, flr, limN; uint32_t open; };
    void neighbourValues();
    Bvh helmet_, head_;
    ShellOptions opt_;
    V3 O_{}, lo_{}, hi_{};
    float zLo_ = 0.0f, uScale_ = 0.0f, vScaleEl_ = 0.0f, vScaleZ_ = 0.0f;
    float faceCos2_ = 0.413f;
    int nAz_ = 0, nEl_ = 0, nZ_ = 0;
    std::vector<Cell> cell_;
};

namespace shell_detail {
inline float fastAtan2(float y, float x) {
    const float ax = std::fabs(x), ay = std::fabs(y);
    const float mx = ax > ay ? ax : ay, mn = ax > ay ? ay : ax;
    if (!(mx > 1e-30f)) return 0.0f;
    const float a = mn / mx, s = a * a;
    float r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
    if (ay > ax) r = 1.57079637f - r;
    if (x < 0.0f) r = 3.14159274f - r;
    return y < 0.0f ? -r : r;
}
}

inline bool HelmetShell::sample(size_t base, int n, float u, float v, Q& q) const {
    constexpr float kFree = 1e29f;
    int a0 = int(u);
    const float fu = u - float(a0);
    if (a0 >= nAz_) a0 -= nAz_;
    if (a0 < 0 || a0 >= nAz_) a0 = 0;
    const int a1 = a0 + 1 == nAz_ ? 0 : a0 + 1;
    v = v < 0.0f ? 0.0f : (v > float(n - 1) ? float(n - 1) : v);
    const int r0 = int(v), r1 = r0 + 1 < n ? r0 + 1 : r0;
    const float fv = v - float(r0);
    const Cell* row0 = &cell_[base + size_t(r0) * nAz_];
    const Cell* row1 = &cell_[base + size_t(r1) * nAz_];
    const Cell c0 = row0[a0], c1 = row0[a1], c2 = row1[a0], c3 = row1[a1];
    const float lmin = std::min(std::min(c0.lim, c1.lim), std::min(c2.lim, c3.lim));
    if (!(lmin < kFree)) return false;
    const float lmax = std::max(std::max(c0.lim, c1.lim), std::max(c2.lim, c3.lim));
    const float omin = std::min(std::min(c0.out, c1.out), std::min(c2.out, c3.out));
    const float omax = std::max(std::max(c0.out, c1.out), std::max(c2.out, c3.out));
    (void)fu; (void)fv; (void)omin;

    float dp = 0.0f;
    uint32_t op = 0;
    for (const Cell* cc : {&c0, &c1, &c2, &c3})
        if (cc->lim < kFree) { dp = std::max(dp, cc->dip); op |= cc->open; }
    q.open = op != 0;
    q.dip = std::max(dp, lmax < kFree ? lmax - lmin : 0.0f);
    if (opt_.smoothQuery) {
        const float w0 = (1.0f - fu) * (1.0f - fv), w1 = fu * (1.0f - fv), w2 = (1.0f - fu) * fv, w3 = fu * fv;
        const float fN = c0.flr * w0 + c1.flr * w1 + c2.flr * w2 + c3.flr * w3;
        q.lim = std::max(c0.limN * w0 + c1.limN * w1 + c2.limN * w2 + c3.limN * w3, fN);
        q.flr = fN;
        q.out = c0.out * w0 + c1.out * w1 + c2.out * w2 + c3.out * w3;
        return true;
    }
    float o = -1.0f, fl = 0.0f;
    for (const Cell* cc : {&c0, &c1, &c2, &c3})
        if (cc->lim < kFree) { o = std::max(o, cc->out); fl = std::max(fl, cc->flr); }

    q.lim = std::max(lmin, fl);
    q.flr = fl;
    q.out = o;
    return true;
}

inline bool HelmetShell::query(const V3& x, Q& q) const {
    if (cell_.empty() || !(x.x == x.x && x.y == x.y && x.z == x.z)) return false;
    const float dx = x.x - O_.x, dy = x.y - O_.y;
    const float h = std::sqrt(dx * dx + dy * dy);
    const float u = (shell_detail::fastAtan2(dy, dx) + 3.14159265f) * uScale_;
    if (x.z >= O_.z) {
        const float dz = x.z - O_.z;
        q.ro = O_;
        q.r = std::sqrt(h * h + dz * dz);
        return sample(0, nEl_, u, shell_detail::fastAtan2(dz, h) * vScaleEl_, q);
    }
    if (x.z < zLo_) return false;
    q.ro = {O_.x, O_.y, x.z};
    q.r = h;
    return sample(size_t(nEl_) * nAz_, nZ_, u, (x.z - zLo_) * vScaleZ_, q);
}

struct ShellJob {
    std::atomic<bool> done{false};
    std::shared_ptr<const HelmetShell> shell;
    ShellInfo info;
};
std::shared_ptr<ShellJob> buildHelmetShellAsync(std::vector<ShellTri> helmet, std::vector<ShellTri> head, V3 O,
                                                ShellOptions o = {});

}
