// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "pad_field.h"
#include "strand_sim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hs {
struct TorsoTri { V3 a, b, c; };

struct GearBox {
    V3 c;
    V3 ax[3];
    V3 half;
};
constexpr uint32_t kMaxGearBoxes = 8;

class TorsoBvh {
public:
    void build(std::vector<TorsoTri> tris);

    bool farthest(const V3& o, const V3& d, float tMin, float tMax, float& t) const { return cast(o, d, tMin, tMax, true, t); }
    bool nearest(const V3& o, const V3& d, float tMin, float tMax, float& t) const { return cast(o, d, tMin, tMax, false, t); }
    size_t size() const { return tris_.size(); }
    const std::vector<TorsoTri>& tris() const { return tris_; }

private:
    struct Node { V3 lo, hi; uint32_t left = 0, right = 0, first = 0, count = 0; };
    uint32_t buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth);
    friend class TorsoShell;
    void farthestRow(const V3& o, const float* cs, const float* sn, int rays, int sub,
                     float tMin, float tMax, float* row) const;
    bool cast(const V3& o, const V3& d, float tMin, float tMax, bool wantFar, float& t) const;
    std::vector<TorsoTri> tris_;
    std::vector<Node> nodes_;
};

struct TorsoShellInput {
    static constexpr int kBones = 6;
    M34 bind[kBones];
    std::vector<TorsoTri> body;
    std::vector<TorsoTri> gear;

    std::vector<TorsoTri> padOnly;
    bool turned = false;
};

struct TorsoShellOptions {
    int az = 256;
    float dh = 0.25f;
    int sub = 2;

    float below = 12.0f;
    float maxRadius = 40.0f;
    float minRadius = 0.75f;

    float above = 28.0f;
    float fillGap = 1.6f;

    float lidBall = 0.75f;
    float lidDr = 0.5f;
    float lidBelow = 2.0f;
    float lidPushMax = 1.0f;
    float thin = 1.5f;

    float padCell = 0.25f;
    float padBand = 1.25f;
    float padMoveMax = -1.0f;
    float padUpMax = 2.0f;
};

struct TorsoShellInfo {
    uint32_t bodyTris = 0, gearTris = 0;
    uint32_t rows = 0, az = 0, rays = 0;
    uint32_t covered = 0, filled = 0;
    uint32_t ledge = 0;
    uint32_t gearCells = 0;
    float msBody = 0.0f, msGear = 0.0f, ms = 0.0f;
    bool reusedBody = false;
    uint32_t lidCols = 0, lidSamples = 0;
    float msLid = 0.0f;
    uint32_t thinCells = 0, thinCols = 0;
    float msThin = 0.0f;
    uint32_t padTris = 0, padBlocks = 0;
    size_t padBytes = 0;
    float msPad = 0.0f;
    float maxR = 0.0f;
    size_t bytes = 0;
    std::string err;
};

class TorsoShell {
public:
    static constexpr int kBones = TorsoShellInput::kBones;
    static constexpr int kMaxNodes = 10;
    static constexpr float kUnit = 1.0f / 1024.0f;
    static constexpr int kWin = 6;
    static constexpr float kLedge = 1.0f;
    static constexpr float kNear = 1.0f;
    static constexpr float kLidSideIn = 4.5f, kLidSideOut = 7.0f;

    static constexpr float kLidPushMax = 1.0f;

    static constexpr float kPadSideIn = 5.5f;
    static constexpr float kPadTol = 0.1f;

    struct Pose {
        V3 o[kMaxNodes], n[kMaxNodes], x[kMaxNodes], y[kMaxNodes];
        float s = 1.0f;
        bool ok = false;
    };
    struct Seg {
        V3 o, e, up;

        V3 m0, m1;
        V3 x0, dx, y0, dy;
        float h0 = 0.0f, dh = 0.0f;
    };
    class Overlay;
    struct Frame {
        Seg seg[kMaxNodes - 1];
        V3 lo, hi;
        float s = 1.0f;
        bool ok = false;

        const Overlay* ov = nullptr;

        bool pads = true;
    };
    struct Q {
        float h = 0.0f, th = 0.0f;
        float r = 0.0f;
        float R = 0.0f;
        V3 c;
        V3 dir;
        int seg = 0;

        float above = -1e30f;
    };

    bool build(const TorsoShellInput& in, const TorsoShellOptions& opt, TorsoShellInfo& info);
    bool ok() const { return ok_; }
    bool turned() const { return turned_; }
    uint32_t id() const { return id_; }

    void pose(const M34* bones, Pose& out) const;
    static void blend(const Pose& a, const Pose& b, float t, Pose& out);
    void frame(const Pose& p, Frame& out) const;

    inline bool query(const Frame& f, const V3& p, Q& q, uint8_t& hint) const;

    inline float push(const Frame& f, V3& p, float need, float slack, V3& n, uint8_t& hint, bool& close, bool* ledge = nullptr,
                      float* height = nullptr, float up = 0.0f) const;

    void overlayBegin(Overlay& ov, float hLow) const;

    void overlayAdd(Overlay& ov, const Frame& f, const M34& toWorld, const float* pos, uint32_t nPos, const float* prev, float lead,
                    const uint32_t* idx, uint32_t nIdx, float pad) const;

    void overlayEnd(Overlay& ov, float rise) const;

    float overlayDepth(const Frame& f, const V3& p, uint8_t& hint) const;
    static constexpr float kLeadMax = 3.0f;
    static constexpr float kCapeStill = 0.1f;

    static constexpr float kCapeThin = 3.6f, kCapeThick = 6.0f;

    V3 toWorld(const Frame& f, float h, float th, float r) const;

    void chartRay(float h, float th, V3& o, V3& d) const;
    float table(float h, float th) const;
    bool ledge(float h, float th) const;

    float lid(float th, float r) const;

    float lidAbove(float h, float th, float r) const;
    bool hasLid() const { return !lid_.empty(); }
    bool hasPads() const { return pad_[0].on() || pad_[1].on(); }

    bool padDistance(float h, float th, float r, float& d) const;

    float chestTop() const { return zTop_; }
    float headNode() const { return zHeadNode_; }
    float hBottom() const { return hBase_; }
    float hTop() const { return hBase_ + float(rows_ - 1) * dh_; }
    int rows() const { return rows_; }
    int az() const { return nAz_; }
    float maxRadius() const { return maxR_; }
    const M34* bind() const { return bind_; }
    size_t bytes() const { return tab_.size() * sizeof(Cell) + rowMax_.size() * 4 + lid_.size() * 4 + pad_[0].bytes() + pad_[1].bytes(); }

private:
    struct Node { int bone = 0; float h = 0.0f; V3 off, nL, xL, yL; V3 o; };

    inline float lidAt(int i, int i1, float fu, float rb) const;

    struct Loc { float t = 0.0f; V3 rel; bool ok = false; };

    inline float pushShell(const Frame& f, V3& p, float need, float slack, V3& n, uint8_t& hint, bool& close, bool* ledge, float* height,
                           float* capeSlack = nullptr, Loc* loc = nullptr, float up = 0.0f) const;
    inline bool padPush(const Frame& f, V3& p, float need, uint8_t& hint, bool& close, bool* ledge, const Loc* loc, float up) const;
    void dropThin(std::vector<float>& cell, float hLo, TorsoShellInfo& info);
    void bakePads(const TorsoShellInput& in, TorsoShellInfo& info);
    void bakeLid(const std::vector<TorsoTri>& tris, float hLo, TorsoShellInfo& info);
    void blendLid();

    struct Cell { uint16_t body = 0, hi = 0; };
    inline bool locate(const Frame& f, const V3& p, uint8_t& hint, float& t, V3& rel) const;
    inline V3 axisAt(float h) const;
    bool ok_ = false;
    bool turned_ = false;
    uint32_t id_ = 0;
    int nNodes_ = 0, nAz_ = 0, rows_ = 0;
    float hBase_ = 0.0f, dh_ = 0.5f, invDh_ = 2.0f, azScale_ = 0.0f, maxR_ = 0.0f;
    float zTop_ = 0.0f, zHeadNode_ = 0.0f;

    V3 axO_[kMaxNodes];
    float axH_[kMaxNodes] = {};
    int nAx_ = 0;
    Node node_[kMaxNodes];
    M34 bind_[kBones];
    std::vector<Cell> tab_;
    std::vector<float> rowMax_;

    std::vector<float> lid_;
    int lidNr_ = 0;
    float lidInvDr_ = 2.0f;
    PadField pad_[2];
    float padMaxR_ = 0.0f;
    float padZLo_ = 1e30f, padZHi_ = -1e30f;
    TorsoShellOptions opt_;
};

class TorsoShell::Overlay {
public:

    bool on(uint32_t shellId) const { return shellId != 0 && shellId_ == shellId && tris_ > 0; }
    uint32_t triangles() const { return tris_; }
    uint32_t moveSerial() const { return moveSerial_; }
    uint32_t held() const { return held_; }
    uint32_t draws() const { return draws_; }
    float maxRadius() const { return maxR_; }

    const std::vector<V3>& points() const { return world_; }
    const std::vector<V3>& previousPoints() const { return previousWorld_; }
    const std::vector<uint32_t>& indices() const { return idx_; }
    void clear() {
        shellId_ = 0;
        tris_ = 0;
        drawn_ = false;
        world_.clear();
        previousWorld_.clear();
        idx_.clear();
    }

private:
    friend class TorsoShell;
    struct CV { float u, v, r; };
    uint32_t shellId_ = 0;
    std::vector<Cell> tab_;
    std::vector<float> rowMax_;
    std::vector<uint16_t> cap_;
    std::vector<uint16_t> rawC_;
    std::vector<int16_t> capLo_, capHi_;
    std::vector<int16_t> rcLo_, rcHi_;
    std::vector<CV> cur_, ref_, last_;
    std::vector<V3> world_, previousWorld_, predicted_, lastRaw_;
    std::vector<uint32_t> idx_;
    std::vector<uint16_t> prof_;
    std::vector<int16_t> body_, m8_, top_;
    std::vector<uint32_t> cnt_;
    int jLow_ = 0, jLowDrawn_ = 0;
    uint32_t tris_ = 0, moveSerial_ = 0, held_ = 0, draws_ = 0;
    float maxR_ = 0.0f, pad_ = 0.0f;
    bool drawn_ = false;
};

namespace torso_detail {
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

inline bool TorsoShell::locate(const Frame& f, const V3& p, uint8_t& hint, float& t, V3& rel) const {
    const int nSeg = nNodes_ - 1;
    int s = hint < nSeg ? int(hint) : nSeg / 2;
    float D0 = 0.0f, D1 = 0.0f;
    V3 q;
    for (int guard = 0;; ++guard) {
        const Seg& g = f.seg[s];
        q = p - g.o;
        D0 = dot(q, g.m0);
        D1 = dot(q, g.m1) - 1.0f;
        if (D0 < 0.0f) {
            if (s == 0 || guard > nSeg) return false;
            --s;
        } else if (D1 >= 0.0f) {
            if (s + 1 == nSeg || guard > nSeg) return false;
            ++s;
        } else {
            break;
        }
    }
    hint = uint8_t(s);
    t = D0 / (D0 - D1);
    rel = q - f.seg[s].e * t;
    return true;
}

inline float TorsoShell::pushShell(const Frame& f, V3& p, float need, float slack, V3& n, uint8_t& hint, bool& close, bool* ledge, float* height,
                                   float* capeSlack, Loc* loc, float up) const {
    close = false;
    if (capeSlack) *capeSlack = 0.0f;
    if (ledge) *ledge = false;
    if (height) *height = -1e30f;
    if (!((p.x >= f.lo.x) & (p.x <= f.hi.x) & (p.y >= f.lo.y) & (p.y <= f.hi.y) & (p.z >= f.lo.z) & (p.z <= f.hi.z))) return 0.0f;
    float t;
    V3 rel;
    if (!locate(f, p, hint, t, rel)) return 0.0f;
    if (loc) { loc->t = t; loc->rel = rel; loc->ok = true; }

    const bool over = f.ov && f.ov->shellId_ == id_;
    const Cell* const tab = over ? f.ov->tab_.data() : tab_.data();
    const float* const rowMax = over ? f.ov->rowMax_.data() : rowMax_.data();
    const Seg& g = f.seg[hint];
    const float r2 = dot(rel, rel);
    if (height) *height = g.h0 + g.dh * t;
    float v = (g.h0 + g.dh * t - hBase_) * invDh_;
    v = v < 0.0f ? 0.0f : v;
    int j = int(v);
    if (j > rows_ - 2) j = rows_ - 2;
    const float want = (need > 0.0f ? need : 0.0f) + kNear;
    {
        const float reach = rowMax[size_t(j)] * f.s + want;
        if (r2 >= reach * reach) return 0.0f;
    }
    const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
    const float u = (torso_detail::fastAtan2(dot(rel, Y), dot(rel, X)) + 3.14159274f) * azScale_;
    int i = int(u);
    const float fu = u - float(i);
    if (i >= nAz_) i -= nAz_;
    if (i < 0 || i >= nAz_) i = 0;
    const int i1 = i + 1 == nAz_ ? 0 : i + 1;
    const Cell* a = &tab[size_t(i) * size_t(rows_) + size_t(j)];
    const Cell* b = &tab[size_t(i1) * size_t(rows_) + size_t(j)];
    int foldRows = 0;
    bool capeOut = false;
    if (over) {
        const Cell* oa = &tab_[size_t(i) * size_t(rows_) + size_t(j)];
        const Cell* ob = &tab_[size_t(i1) * size_t(rows_) + size_t(j)];
        float fw = v - float(j);
        fw = fw > 1.0f ? 1.0f : fw;
        const float gu = 1.0f - fu, gw = 1.0f - fw;
        const float Rc = (float(a[0].body) * gu + float(b[0].body) * fu) * gw + (float(a[1].body) * gu + float(b[1].body) * fu) * fw;
        const float Rb = (float(oa[0].body) * gu + float(ob[0].body) * fu) * gw + (float(oa[1].body) * gu + float(ob[1].body) * fu) * fw;
        if (Rc > Rb + 16.0f) {
            capeOut = true;
            const float radius = std::sqrt(r2);
            const float under = Rc * kUnit * f.s - radius;

            if (under > kCapeThin * f.s) {
                const int up = std::min(int(kCapeThin * invDh_ + 1.0f), rows_ - 1 - j);
                if (up > 1 && (float(a[up].body) * gu + float(b[up].body) * fu) * kUnit * f.s < radius)
                    foldRows = up;
            }
            if (!foldRows && under >= kCapeThick * f.s) {
                a = oa;
                b = ob;
            } else if (!foldRows && under > kCapeThin * f.s) {
                const float fade = under * (under - kCapeThin * f.s) / ((kCapeThick - kCapeThin) * f.s);
                if (fade >= (Rc - Rb) * kUnit * f.s) {
                    a = oa;
                    b = ob;
                } else {
                    slack = std::max(slack, fade);
                    if (capeSlack) *capeSlack = fade;
                }
            }
        }
    }
    const uint32_t hq = std::max(std::max(a[0].hi, a[1].hi), std::max(b[0].hi, b[1].hi));
    if (ledge) *ledge = foldRows || ((a[0].hi | a[1].hi | b[0].hi | b[1].hi) & 1u) != 0;
    const float r = std::sqrt(r2);
    const float top = float(hq >> 1) * (2.0f * kUnit) * f.s;
    if (r >= top + want) return 0.0f;
    close = true;
    if (r >= top + need) return 0.0f;
    float fv = v - float(j);
    fv = fv > 1.0f ? 1.0f : fv;
    const float R0 = (float(a[0].body) * (1.0f - fu) + float(b[0].body) * fu) * kUnit;
    const float R1 = (float(a[1].body) * (1.0f - fu) + float(b[1].body) * fu) * kUnit;
    const float R = R0 + (R1 - R0) * fv;
    V3 dir;
    if (r > 1e-4f) {
        dir = rel * (1.0f / r);
    } else {
        const float xl = len(X);
        dir = xl > 1e-6f ? X * (1.0f / xl) : V3{1.0f, 0.0f, 0.0f};
    }

    bool lidOn = false;
    float above = 0.0f, lidMv = -1.0f;
    if (!lid_.empty() && !foldRows && !capeOut) {
        const float L = lidAt(i, i1, fu, r * (1.0f / f.s));
        if (L > -1e29f) {
            lidOn = true;
            above = (g.h0 + g.dh * t - L) * f.s;
            if (above >= need) {
                if (r < R * f.s) {
                    close = above < need + kNear;
                    return 0.0f;
                }
            } else if (need - above <= std::max(opt_.lidPushMax, up) || opt_.lidPushMax < 0.0f) {
                lidMv = need - above;
            }
        }
    }

    auto finish = [&](const V3& nvA, float mvA) -> float {
        V3 nv = nvA;
        float mv = mvA;
        if (lidOn && above >= need && dot(nvA, g.up) > 0.5f) {
            close = above < need + kNear;
            return 0.0f;
        }
        if (lidMv >= 0.0f && lidMv < mv) {
            nv = g.up;
            mv = lidMv;
        }
        if (!(mv > slack)) return 0.0f;
        p += nv * (mv - slack);
        n = nv;
        return mv - slack;
    };
    if (!foldRows && !((a[0].hi | a[1].hi | b[0].hi | b[1].hi) & 1u)) {
        const float floorR = R > 0.0f ? R * f.s + need : 0.0f;
        if (!(r < floorR)) return 0.0f;
        const float sv = (R1 - R0) * invDh_;
        const float nl = std::sqrt(1.0f + sv * sv);
        const float dn = (floorR - r) / nl;
        if (!(dn > slack)) return 0.0f;
        const V3 nv = (dir - g.up * sv) * (1.0f / nl);
        return finish(nv, dn);
    }

    const float inv = 1.0f / f.s;
    const float rb = r * inv, nb = need * inv;
    const bool inside = rb < R;
    const float span = inside ? (R - rb) + (nb > 0.0f ? nb : 0.0f) : nb;
    int nr = int(span * invDh_) + 2;
    nr = nr > kWin ? kWin : nr;
    int k0 = 1 - nr, k1 = std::max(nr, foldRows);
    if (j + k0 < 0) k0 = -j;
    if (j + k1 > rows_ - 1) k1 = rows_ - 1 - j;
    float best = 1e30f, bx = 0.0f, bz = 0.0f, bex = 0.0f;
    const float nb2 = inside || nb <= 0.0f ? 0.0f : nb * nb;
    float up2 = nb2, upx = 0.0f, upz = 0.0f, dn2 = nb2, dnx = 0.0f, dnz = 0.0f;
    float Ra = (float(a[k0].body) * (1.0f - fu) + float(b[k0].body) * fu) * kUnit;
    float za = (float(k0) - fv) * dh_;
    const float dh2 = dh_ * dh_;
    for (int k = k0; k < k1; ++k) {
        const float Rb = (float(a[k + 1].body) * (1.0f - fu) + float(b[k + 1].body) * fu) * kUnit;
        const float ex = Rb - Ra;
        float tt = ((rb - Ra) * ex - za * dh_) / (ex * ex + dh2);
        tt = tt < 0.0f ? 0.0f : (tt > 1.0f ? 1.0f : tt);
        const float cx = Ra + ex * tt, cz = za + dh_ * tt;
        const float d2 = (rb - cx) * (rb - cx) + cz * cz;
        if (d2 < best) { best = d2; bx = cx; bz = cz; bex = ex; }
        if (cz > 0.0f) { if (d2 < up2) { up2 = d2; upx = cx; upz = cz; } }
        else if (d2 < dn2) { dn2 = d2; dnx = cx; dnz = cz; }
        Ra = Rb;
        za += dh_;
    }
    const float d = std::sqrt(best);
    const float mv = (nb - (inside ? -d : d)) * f.s;
    if (!(mv > slack)) return 0.0f;
    if (up2 < nb2 && dn2 < nb2 && up2 > 1e-8f && dn2 > 1e-8f) {
        const float du = std::sqrt(up2), dd = std::sqrt(dn2);
        const float ur = (rb - upx) / du, uz = -upz / du, lr = (rb - dnx) / dd, lz = -dnz / dd;
        float wgt = -2.0f * (ur * lr + uz * lz);
        if (wgt > 0.0f) {
            wgt = wgt > 1.0f ? 1.0f : wgt;
            const float mu = (nb - du) * (du <= dd ? 1.0f : wgt), ml = (nb - dd) * (du <= dd ? wgt : 1.0f);
            const float vr = ur * mu + lr * ml, vz = uz * mu + lz * ml;
            const float vl = std::sqrt(vr * vr + vz * vz);
            if (!(vl * f.s > slack) || !(vl > 1e-6f)) return 0.0f;
            const V3 nv2 = dir * (vr / vl) + g.up * (vz / vl);
            return finish(nv2, vl * f.s);
        }
    }
    float dr, dz;
    if (d > 1e-4f) {
        const float k = (inside ? -1.0f : 1.0f) / d;
        dr = (rb - bx) * k;
        dz = -bz * k;
    } else {
        const float k = 1.0f / std::sqrt(bex * bex + dh2);
        dr = dh_ * k;
        dz = -bex * k;
    }
    const V3 nv = dir * dr + g.up * dz;
    return finish(nv, mv);
}

inline float TorsoShell::push(const Frame& f, V3& p, float need, float slack, V3& n, uint8_t& hint, bool& close, bool* ledge, float* height,
                              float up) const {
    if (!(pad_[0].on() || pad_[1].on())) return pushShell(f, p, need, slack, n, hint, close, ledge, height, nullptr, nullptr, up);
    V3 q = p, nv;
    float cape = 0.0f;
    Loc loc;
    const bool moved = pushShell(f, q, need, 0.0f, nv, hint, close, ledge, height, &cape, &loc, up) > 0.0f;
    if (padPush(f, q, need, hint, close, ledge, moved ? nullptr : &loc, up)) {
        bool cl2 = false;
        pushShell(f, q, need, 0.0f, nv, hint, cl2, nullptr, nullptr, nullptr, nullptr, up);
        close = true;
    } else if (!moved) {
        return 0.0f;
    }

    const float off = std::max(std::max(slack, 0.0f) - cape, 0.0f);
    const V3 tot = q - p;
    const float m = len(tot);
    if (!(m > 1e-7f) || !(m > off)) return 0.0f;
    n = tot * (1.0f / m);
    p += n * (m - off);
    return m - off;
}

inline bool TorsoShell::padPush(const Frame& f, V3& p, float need, uint8_t& hint, bool& close, bool* ledge, const Loc* loc, float up) const {
    if (!f.pads) return false;
    float t;
    V3 rel;
    if (loc && loc->ok) {
        t = loc->t;
        rel = loc->rel;
    } else {
        if (!((p.x >= f.lo.x) & (p.x <= f.hi.x) & (p.y >= f.lo.y) & (p.y <= f.hi.y) & (p.z >= f.lo.z) & (p.z <= f.hi.z))) return false;
        if (!locate(f, p, hint, t, rel)) return false;
    }
    const Seg& g = f.seg[hint];
    const float h = g.h0 + g.dh * t;
    if (!(h >= padZLo_) || !(h <= padZHi_)) return false;
    const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
    const float cx = dot(rel, X);
    if (std::fabs(cx) < (kPadSideIn - 0.5f) * f.s) return false;
    const float cy = dot(rel, Y), cl = std::sqrt(cx * cx + cy * cy);
    const float r = len(rel);
    if (!(cl > 1e-4f) || !(r > 1e-4f)) return false;
    const float inv = 1.0f / f.s, c = cx / cl, sn = cy / cl, rb = r * inv;
    const float lat = c * rb;
    if (std::fabs(lat) < kPadSideIn) return false;
    const V3 o = axisAt(h);
    float d;
    V3 gr;
    if (!pad_[lat >= 0.0f ? 0 : 1].sample(V3{o.x + c * rb, o.y + sn * rb, h}, d, gr)) return false;

    const float target = need > 0.0f ? std::max(need * inv - kPadTol, 0.5f * need * inv) : need * inv - kPadTol;
    float mv = target - d;
    const float gl = len(gr);
    if (!(mv > 0.0f) || !(gl > 0.2f)) return false;
    const V3 u = gr * (1.0f / gl);

    if (u.z > 0.0f && opt_.lidPushMax >= 0.0f && mv * u.z > std::max(opt_.lidPushMax, up) * inv) return false;
    if (opt_.padMoveMax >= 0.0f && mv * f.s > opt_.padMoveMax) return false;
    if (u.z > opt_.padUpMax) return false;

    close = true;
    if (ledge) *ledge = true;
    const V3 dir = rel * (1.0f / r);
    V3 tg{g.up.y * dir.z - g.up.z * dir.y, g.up.z * dir.x - g.up.x * dir.z, g.up.x * dir.y - g.up.y * dir.x};
    tg = tg * (1.0f / std::max(len(tg), 1e-6f));
    const float ur = u.x * c + u.y * sn, ut = u.y * c - u.x * sn;
    p += (dir * ur + tg * ut + g.up * u.z) * (mv * f.s);
    return true;
}

inline V3 TorsoShell::axisAt(float h) const {
    int s = 0;
    while (s + 2 < nAx_ && h > axH_[s + 1]) ++s;
    const float dh = axH_[s + 1] - axH_[s];
    const float t = dh > 1e-6f ? (h - axH_[s]) / dh : 0.0f;
    return axO_[s] + (axO_[s + 1] - axO_[s]) * t;
}

inline float TorsoShell::lidAt(int i, int i1, float fu, float rb) const {
    const float kr = rb * lidInvDr_;
    const int k = int(kr);
    if (!(kr >= 1.0f) || k + 1 >= lidNr_) return -1e30f;
    const float fk = kr - float(k);
    const float* a = &lid_[size_t(i) * size_t(lidNr_) + size_t(k)];
    const float* b = &lid_[size_t(i1) * size_t(lidNr_) + size_t(k)];
    if (!(a[0] > -1e29f) || !(a[1] > -1e29f) || !(b[0] > -1e29f) || !(b[1] > -1e29f)) return -1e30f;
    return (a[0] * (1.0f - fu) + b[0] * fu) * (1.0f - fk) + (a[1] * (1.0f - fu) + b[1] * fu) * fk;
}

inline bool TorsoShell::query(const Frame& f, const V3& p, Q& q, uint8_t& hint) const {
    float t;
    V3 rel;
    if (!f.ok || !locate(f, p, hint, t, rel)) return false;
    const Seg& g = f.seg[hint];
    q.seg = int(hint);
    q.c = g.o + g.e * t;
    q.r = len(rel);
    q.h = g.h0 + g.dh * t;
    const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
    q.th = torso_detail::fastAtan2(dot(rel, Y), dot(rel, X));
    const float xl = len(X);
    q.dir = q.r > 1e-4f ? rel * (1.0f / q.r) : (xl > 1e-6f ? X * (1.0f / xl) : V3{1.0f, 0.0f, 0.0f});
    q.R = table(q.h, q.th) * f.s;
    const float ab = lidAbove(q.h, q.th, q.r / f.s);
    q.above = ab > -1e29f ? ab * f.s : -1e30f;
    return true;
}

}
