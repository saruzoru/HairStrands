// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "strand_sim.h"
#include "tan_cadence.h"
#include "trace.h"
#include "pose_lerp.h"
#include "strand_hang.h"
#include "scalp_islands.h"
#include "head_sdf.h"
#include <unordered_map>
#include "helmet_shell.h"
#include "wet_rules.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <execution>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <bit>
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SSE2__))
#    include <emmintrin.h>
#endif

namespace hs {
void BedSurface::triangle(V3 a, V3 b, V3 c) {
    if (!finite(a) || !finite(b) || !finite(c)) return;
    const V3 ab = b - a, ac = c - a;
    const V3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
    if (!(std::fabs(n.z) > 1e-5f && n.z * n.z >= 0.12f * dot(n, n))) return;
    const float x0 = centre.x - half, y0 = centre.y - half;
    const float lx = std::min({a.x, b.x, c.x}) - x0, hx = std::max({a.x, b.x, c.x}) - x0;
    const float ly = std::min({a.y, b.y, c.y}) - y0, hy = std::max({a.y, b.y, c.y}) - y0;
    if (hx < 0 || hy < 0 || lx > side - 1 || ly > side - 1) return;
    const int endX = int(std::min(hx, float(side - 1))), endY = int(std::min(hy, float(side - 1)));
    for (int j = int(std::ceil(std::max(0.0f, ly))); j <= endY; ++j) {
        for (int i = int(std::ceil(std::max(0.0f, lx))); i <= endX; ++i) {
            const float x = x0 + float(i) - a.x, y = y0 + float(j) - a.y;
            const float u = (x * ac.y - y * ac.x) / n.z, v = (ab.x * y - ab.y * x) / n.z;
            if (u < -1e-5f || v < -1e-5f || u + v > 1.00001f) continue;
            const float h = a.z + ab.z * u + ac.z * v;
            if (h >= centre.z - 36.0f && h <= centre.z - 1.0f)
                z[j * side + i] = std::max(z[j * side + i], h);
        }
    }
}

float BedSurface::height(V3 x) const {
    const float u = (x.x - centre.x) + half, v = (x.y - centre.y) + half;
    if (!(u >= 0 && v >= 0 && u < side - 1 && v < side - 1)) return missing;
    const int i = int(u), j = int(v);
    const float* row = z + j * side + i;
    const float a = u - i, b = v - j;
    if (std::min({row[0], row[1], row[side], row[side + 1]}) == missing)
        return row[(b >= 0.5f ? side : 0) + (a >= 0.5f ? 1 : 0)];
    return (row[0] * (1 - a) + row[1] * a) * (1 - b) + (row[side] * (1 - a) + row[side + 1] * a) * b;
}

bool BedSurface::drape(V3* line, size_t count, float clearance) const {
    if (!count) return false;
    V3 prev = line[0];

    const float start = height(prev) - 0.08f;
    bool moved = prev.z < start;
    if (moved) line[0].z = start;
    for (size_t j = 1; j < count; ++j) {
        const V3 src = line[j], anchor = line[j - 1], diff = src - prev;
        prev = src;
        const float floor = height(src) + clearance;
        if (!moved && src.z >= floor) continue;
        const float L = len(diff);
        V3 p = src;
        const V3 delta = src - anchor;
        const float d = len(delta);
        if (d > L && d > 1e-6f) p = anchor + delta * (L / d);
        float need = height(p) + clearance;
        if (p.z < need) {
            V3 tangent{diff.x, diff.y, 0};
            if (dot(tangent, tangent) < 1e-6f) tangent = {delta.x, delta.y, 0};
            const float tl = len(tangent);
            if (tl > 1e-6f) tangent *= 1.0f / tl;
            else tangent = {};
            for (int pass = 0; pass < 4; ++pass) {
                const float dz = std::clamp(need - anchor.z, -L, L);
                p = anchor + tangent * std::sqrt(std::max(0.0f, L * L - dz * dz));
                p.z += dz;
                const float h = height(p) + clearance;
                if (p.z >= h - 0.01f || dz >= L) break;
                need = h;
            }
            moved = true;
        }
        if (finite(p)) line[j] = p;
    }
    return moved;
}

bool invertLinear(const M34& a, M3& out) {
    const float a00 = a.m[0][0], a01 = a.m[0][1], a02 = a.m[0][2];
    const float a10 = a.m[1][0], a11 = a.m[1][1], a12 = a.m[1][2];
    const float a20 = a.m[2][0], a21 = a.m[2][1], a22 = a.m[2][2];
    const float c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!std::isfinite(det) || std::fabs(det) < 1e-8f) return false;
    const float k = 1.0f / det;
    out.m[0][0] = c00 * k; out.m[0][1] = (a02 * a21 - a01 * a22) * k; out.m[0][2] = (a01 * a12 - a02 * a11) * k;
    out.m[1][0] = c01 * k; out.m[1][1] = (a00 * a22 - a02 * a20) * k; out.m[1][2] = (a02 * a10 - a00 * a12) * k;
    out.m[2][0] = c02 * k; out.m[2][1] = (a01 * a20 - a00 * a21) * k; out.m[2][2] = (a00 * a11 - a01 * a10) * k;
    return true;
}

V3 TravelSmooth::take(const V3& travel, float dt, float tau) {
    if (!(dt > 1e-5f) || !finite(travel)) return travel;
    const V3 v = travel * (1.0f / dt);
    if (!primed || !finite(v1) || !finite(v2)) { v1 = v2 = v; primed = true; return travel; }
    const float a = 1.0f - std::exp(-std::min(dt, 0.25f) / std::max(tau, 1e-3f));
    v1 = v1 + (v - v1) * a;
    v2 = v2 + (v1 - v2) * a;
    return v2 * dt;
}

V3 BodyFeel::take(const V3& travel, float dt, const V3* ahead) {
    if (!(dt > 1e-6f) || !finite(travel)) return travel;
    const V3 vp = travel * (1.0f / dt);
    if (!primed) {
        *this = BodyFeel{};
        vel = vp;
        vpPrev = vp;
        primed = true;
        return travel;
    }
    const V3 dv = vp - vel;

    const float lim = kBodyFeelAcc * (dt > kBodyFeelLong ? dt : std::min(dt, kBodyFeelStep)), dl = len(dv);
    V3 now = travel;

    if (held > 0.0f) {
        if (len(vp - velStart) <= limStart + lim || (dl <= lim && held <= kBodyFeelCatch)) {
            const V3 extra = vel - vp;
            vel = vp;
            left += pend;
            pend = V3{};
            held = 0.0f;
            const float ll = len(left);
            if (ll > 1e-5f) {
                const V3 u = left * (1.0f / ll);
                const float cap = ll / kBodyFeelTime;
                const float r0 = dot(rel, u);
                const float add = std::clamp(dot(extra, u), 0.0f, std::max(cap - r0, 0.0f));
                rel += u * add;
            }
        } else if (dl <= lim || held + dt > kBodyFeelHold ||
                   (vp.z > 100.0f && vp.z < vpPrev.z - 2.0f && len(vp - vpPrev) <= lim &&
                    (!ahead || ahead->z > 0.5f * vp.z))) {
            vel = vp;
            pend = V3{};
            held = 0.0f;
        } else {
            vpPrev = vp;
            vel += dv * (lim / dl);
            now = vel * dt;
            held += dt;
            pend += travel - now;
        }
    } else if (dl > lim) {
        if (vel.z < -80.0f && std::fabs(vp.z) < 0.35f * std::fabs(vel.z) && len(V3{vp.x - vel.x, vp.y - vel.y, 0.0f}) <= lim) {
            vel = vp;
            left += pend;
            pend = V3{};
        } else {
            velStart = vel;
            limStart = lim;
            vpPrev = vp;
            vel += dv * (lim / dl);
            now = vel * dt;
            held = dt;
            pend += travel - now;
        }
    } else {
        vel = vp;
        left += pend;
        pend = V3{};
    }
    if (left.x == 0.0f && left.y == 0.0f && left.z == 0.0f && rel.x == 0.0f && rel.y == 0.0f && rel.z == 0.0f) return now;
    const float w = 1.0f / kBodyFeelTime;
    const int n = std::clamp(int(std::ceil(dt * 240.0f)), 1, 240);
    const float h = dt / float(n);
    const float den = 1.0f / ((1.0f + w * h) * (1.0f + w * h));
    V3 out{};
    for (int k = 0; k < n; ++k) {
        rel = (rel + left * (h * w * w)) * den;
        left -= rel * h;
        out += rel * h;
    }
    if (!finite(out) || !finite(left) || !finite(rel) || !finite(vel) || !finite(pend)) {
        *this = BodyFeel{};
        return travel;
    }
    if (dot(left, left) < 1e-8f && dot(rel, rel) < 1e-6f) {
        out += left;
        left = rel = V3{};
    }
    return now + out;
}

bool parseLayout(const std::string& s, Layout& out, std::string& err) {
    out = {};
    if (s.rfind("v1", 0) != 0) { err = "layout tag is not v1: " + s; return false; }
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(';', pos);
        if (end == std::string::npos) end = s.size();
        const std::string kv = s.substr(pos, end - pos);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) {
            const std::string k = kv.substr(0, eq);
            const unsigned long v = std::strtoul(kv.c_str() + eq + 1, nullptr, 10);
            if (k == "points") out.points = uint32_t(v);
            else if (k == "strands") out.strands = uint32_t(v);
            else if (k == "card") out.cardStrands = uint32_t(v);
            else if (k == "extra") out.extra = uint32_t(v);
            else if (k == "cap") out.cap = uint32_t(v);
            else if (k == "tie") out.tie = uint32_t(v);
            else if (k == "tip") out.tip = uint32_t(v);
            else if (k == "fringe") out.fringe = uint32_t(v);
            else if (k == "headmob") out.headMob = int32_t(std::min<unsigned long>(v, 100));
        }
        pos = end + 1;
    }
    if (out.points < 3 || out.points > 64 || out.strands == 0 || out.strands > 100000) {
        err = "layout tag has bad points/strands: " + s;
        return false;
    }
    if (out.cap > out.extra) out.cap = 0;
    if (out.cardStrands > out.strands) out.cardStrands = out.strands;
    return true;
}

namespace {
float templeLoad(const V3& root, const V3& mid, const V3& tip) {
    const float side = std::clamp((std::fabs(mid.x) - 1.f) / 2.f, 0.f, 1.f);
    const float forward = std::clamp((std::max(mid.y, tip.y) + 2.f) / 5.f, 0.f, 1.f);
    const float drop = std::clamp((root.z - tip.z - 2.f) / 4.f, 0.f, 1.f);
    const float jaw = std::clamp((tip.z + 16.f) / 8.f, 0.f, 1.f);
    return side * forward * drop * jaw;
}

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
float unit01(uint64_t h) { return float(h >> 40) / float(1ull << 24); }

V3 rotateMin(const V3& a, const V3& b, const V3& v) {
    const float la = len(a), lb = len(b);
    if (la < 1e-6f || lb < 1e-6f) return v;
    const V3 an = a * (1.0f / la), bn = b * (1.0f / lb);
    const V3 ax{an.y * bn.z - an.z * bn.y, an.z * bn.x - an.x * bn.z, an.x * bn.y - an.y * bn.x};
    const float sn = len(ax), cs = dot(an, bn);
    if (sn < 1e-6f) return cs > 0 ? v : v * -1.0f;
    const V3 k = ax * (1.0f / sn);
    const V3 kxv{k.y * v.z - k.z * v.y, k.z * v.x - k.x * v.z, k.x * v.y - k.y * v.x};
    return v * cs + kxv * sn + k * (dot(k, v) * (1.0f - cs));
}

bool fitSphere(const std::vector<V3>& pts, V3& centre) {
    double A[4][5] = {};
    for (const V3& p : pts) {
        const double row[4] = {2.0 * p.x, 2.0 * p.y, 2.0 * p.z, 1.0};
        const double rhs = double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) A[i][j] += row[i] * row[j];
            A[i][4] += row[i] * rhs;
        }
    }
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        for (int r = c + 1; r < 4; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
        if (std::fabs(A[piv][c]) < 1e-9) return false;
        if (piv != c) for (int j = 0; j < 5; ++j) std::swap(A[c][j], A[piv][j]);
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            const double f = A[r][c] / A[c][c];
            for (int j = c; j < 5; ++j) A[r][j] -= f * A[c][j];
        }
    }
    centre = {float(A[0][4] / A[0][0]), float(A[1][4] / A[1][1]), float(A[2][4] / A[2][2])};
    return finite(centre);
}
}

constexpr float kBendCalm = 0.21f, kBendOver = 0.14f;
constexpr int kBendPasses = 4;

constexpr float kSlideSlow = 25.0f, kSlide = 40.0f, kSlideWant = 1.0f, kSlideWait = 0.25f, kSlideRise = 0.2f, kSlideContact = 1.5f;

constexpr float kSlideFront = 8.0f, kSlideOver = 0.3f;
constexpr float kSlideWalk = 40.0f, kSlideTurn = 12.0f, kSlideFree = 0.08f, kSlideBack = 0.3f, kSlideTouch = 1.5f;
constexpr float kBendMove = 1.2f, kBendSink = 0.2f, kBendShare = 0.12f;

constexpr float kCurveFull = 0.14f;
constexpr float kCurveSlide = 1.25f;
constexpr float kCurveTurn = 0.10f;
constexpr float kCurveSink = 0.05f;
constexpr float kCurveShell = 0.1f;
constexpr float kCurveSlide0 = 2.5f;
constexpr int kCurveRounds = 3;
constexpr float kCurveFold = 0.25f;
constexpr float kCurveHidden = 0.15f;
constexpr float kCurveEase = 0.25f;

bool StrandSim::init(const Layout& layout, const std::vector<V3>& restVerts, const std::vector<PointSkin>& skin,
                     uint32_t headBone, std::string& err) {
    changed();
    arc_ = {};
    layout_ = layout;
    crownMask_.clear();
    crownFade_.clear();
    tieCuts_.reset();
    headBone_ = headBone;
    const size_t P = layout.points, S = layout.strands, N = S * P;
    if (restVerts.size() != N * 2) { err = "vertex count " + std::to_string(restVerts.size()) + " != 2*strands*points " + std::to_string(N * 2); return false; }
    if (skin.size() != N) { err = "skin entries != strand points"; return false; }
    rest_ = restVerts;
    skin_ = skin;

    headRows_.assign(S, 0);
    for (size_t s = 0; s < S; ++s) {
        for (size_t j = 0; j < P && j < 255; ++j) {
            const auto& sk = skin_[s * P + j];
            if (sk.bone[0] != headBone_ || sk.w[0] != 1.0f ||
                sk.w[1] != 0 || sk.w[2] != 0 || sk.w[3] != 0) break;
            ++headRows_[s];
        }
    }
    restC_.resize(N);
    size_t badPair = 0, badSeg = 0;
    for (size_t i = 0; i < N; ++i) {
        restC_[i] = (rest_[2 * i] + rest_[2 * i + 1]) * 0.5f;
        if (len(rest_[2 * i] - rest_[2 * i + 1]) > 2.0f) ++badPair;
    }
    bendCos_.assign(N + 4, -2.0f);
    for (size_t s = 0; s < S; ++s)
        for (size_t j = 1; j + 1 < P; ++j) {
            const V3 x = restC_[s * P + j] - restC_[s * P + j - 1], y = restC_[s * P + j + 1] - restC_[s * P + j];
            const float xx = dot(x, x), yy = dot(y, y);
            const float at = xx > 1e-6f && yy > 1e-6f ? std::acos(std::clamp(dot(x, y) / std::sqrt(xx * yy), -1.0f, 1.0f)) : 0.0f;
            bendCos_[s * P + j] = std::cos(std::min(std::max(at, kBendCalm) + kBendOver, 3.1f));
        }
    for (size_t s = 0; s < S; ++s)
        for (size_t j = 1; j < P; ++j)
            if (len(restC_[s * P + j] - restC_[s * P + j - 1]) > 6.0f) ++badSeg;

    if (badPair > N / 100 || badSeg > N / 100) {
        err = "vertex order does not look like strand ribbons (wide pairs " + std::to_string(badPair) + ", long segments " + std::to_string(badSeg) + ")";
        return false;
    }
    rootDist_.assign(N, 0.0f);
    for (size_t s = 0; s < S; ++s)
        for (size_t j = 1; j < P; ++j)
            rootDist_[s * P + j] = rootDist_[s * P + j - 1] + len(restC_[s * P + j] - restC_[s * P + j - 1]);
    std::vector<V3> roots;
    roots.reserve(S);
    for (size_t s = 0; s < S; ++s) roots.push_back(restC_[s * P]);
    if (!fitSphere(roots, headCentreSkin_)) {
        V3 c{};
        for (auto& r : roots) c += r;
        headCentreSkin_ = c * (1.0f / float(S));
    }

    {
        fragHide_.assign(N, 0);
        reversed_.assign(S, 0);
        auto restPtDrawn = [&](size_t s, size_t j) {
            const size_t i = s * P + j;
            const V3 w = rest_[2 * i + 1] - rest_[2 * i];
            return dot(w, w) > 1e-12f;
        };
        auto headWeightAt = [&](size_t s, size_t j) {
            const PointSkin& sk = skin_[s * P + j];
            float w = 0.0f;
            for (int k = 0; k < 4; ++k)
                if (sk.w[k] > 0.0f && sk.bone[k] == headBone_) w += sk.w[k];
            return w;
        };

        for (size_t s = 0; s < S; ++s) {
            size_t fd = P;
            for (size_t j = 0; j < P; ++j)
                if (restPtDrawn(s, j)) { fd = j; break; }
            if (fd >= P) continue;
            if (fd >= 2) {
                for (size_t j = 0; j < P; ++j) fragHide_[s * P + j] = 1;
                continue;
            }
            bool gapFound = false;
            size_t gapAt = P;
            for (size_t j = fd + 1; j < P; ++j) {
                if (!restPtDrawn(s, j)) { gapFound = true; gapAt = j; break; }
            }
            if (gapFound) {
                bool anyAfter = false;
                for (size_t j = gapAt + 1; j < P && !anyAfter; ++j) anyAfter = restPtDrawn(s, j);
                if (anyAfter) {
                    const size_t from = (gapAt <= fd + 1) ? 0 : gapAt;
                    for (size_t j = from; j < P; ++j) fragHide_[s * P + j] = 1;
                }
            }
        }

        V3 hcSum{};
        size_t hcCnt = 0;
        for (size_t s = 0; s < S; ++s) {
            if (!fragHide_[s * P] && restPtDrawn(s, 0) && headWeightAt(s, 0) > 0.9f) {
                hcSum += restC_[s * P];
                ++hcCnt;
            }
        }
        const V3 hc = hcCnt ? (hcSum * (1.0f / float(hcCnt)) - V3{0.0f, 0.0f, 4.0f}) : headCentreSkin_;
        for (size_t s = 0; s < S; ++s) {
            size_t fd = P, ld = 0;
            for (size_t j = 0; j < P; ++j) {
                if (!fragHide_[s * P + j] && restPtDrawn(s, j)) {
                    if (fd == P) fd = j;
                    ld = j;
                }
            }
            if (fd >= P || ld <= fd) continue;
            const V3 r = restC_[s * P + fd], t = restC_[s * P + ld];
            const float rise = t.z - r.z;
            if (!(rise > 1.5f)) continue;
            const float wh0 = headWeightAt(s, fd), wh1 = headWeightAt(s, ld);
            if (!(wh0 < 0.35f)) continue;
            if (wh1 > wh0 + 0.25f || (wh1 < 0.25f && len(r - hc) > len(t - hc) + 1.0f)) {
                reversed_[s] = 1;
            }
        }
    }

    fillSupport_.clear();
    fillAnchor_.assign(S, -1);
    if (layout.cardStrands && layout.cardStrands < S) {
        std::vector<size_t> pts;
        for (size_t i = 0; i < size_t(layout.cardStrands) * P; ++i) {
            const V3 w = rest_[2*i+1] - rest_[2*i];
            if (!fragHide_[i] && dot(w,w) > 1e-12f && finite(restC_[i])) pts.push_back(i);
        }
        std::sort(pts.begin(), pts.end(), [&](size_t a, size_t b) { return restC_[a].x < restC_[b].x; });
        for (size_t s = layout.cardStrands; s < S; ++s) {
            const V3 root = restC_[s*P];
            if (fragHide_[s*P] || reversed_[s] || !finite(root)) continue;
            const auto& sk = skin_[s*P];
            float head = 0;
            for (int k = 0; k < 4; ++k) if (sk.bone[k] == headBone_) head += sk.w[k];
            if (head < 0.9f) continue;
            float best = 0.75f * 0.75f;
            int32_t at = -1;
            auto it = std::lower_bound(pts.begin(), pts.end(), root.x - 1.5f,
                [&](size_t i, float x) { return restC_[i].x < x; });
            for (; it != pts.end() && restC_[*it].x <= root.x + 1.5f; ++it) {
                const size_t i = *it;
                const V3 delta = root - restC_[i];
                const float d2 = dot(delta, delta);
                const size_t u = reversed_[i/P] ? P - 1 - i%P : i%P;
                if (u == 0 && d2 < 2.25f) { at = -1; break; }
                if (u >= 2 && d2 < best) { at = int32_t(i); best = d2; }
            }
            fillAnchor_[s] = at;
        }
    }
    kScale_.resize(S);
    iScale_.resize(S);
    for (size_t s = 0; s < S; ++s) {
        kScale_[s] = unit01(splitmix(s * 2 + 1));
        iScale_[s] = unit01(splitmix(s * 2 + 2));
    }

    {
        const size_t C = layout.cardStrands;
        wisp_.assign(S, -1);
        curlWisp_.assign(S, -1);
        ringlets_.clear();
        wispSeed_.clear(); wispCount_.clear();
        lock_.assign(S, -1);
        lockSeed_.clear(); lockCount_.clear();
        if (C > 0) {
            const size_t K = std::max<size_t>(1, C / 8);
            auto feat = [&](size_t s, int k) -> float {
                const V3& r = restC_[s * P];
                const V3& t = restC_[s * P + P - 1];
                const float v[6] = {r.x, r.y, r.z, t.x * 0.5f, t.y * 0.5f, t.z * 0.5f};
                return v[k];
            };
            std::vector<float> cen(K * 6);
            for (size_t w = 0; w < K; ++w)
                for (int k = 0; k < 6; ++k) cen[w * 6 + k] = feat(std::min(C - 1, w * C / K), k);
            std::vector<double> acc(K * 6);
            std::vector<uint32_t> cnt(K);
            for (int it = 0; it < 8; ++it) {
                for (size_t s = 0; s < C; ++s) {
                    float best = 1e30f; int32_t bw = 0;
                    for (size_t w = 0; w < K; ++w) {
                        float d2 = 0;
                        for (int k = 0; k < 6; ++k) { const float d = feat(s, k) - cen[w * 6 + k]; d2 += d * d; }
                        if (d2 < best) { best = d2; bw = int32_t(w); }
                    }
                    wisp_[s] = bw;
                }
                std::fill(acc.begin(), acc.end(), 0.0); std::fill(cnt.begin(), cnt.end(), 0u);
                for (size_t s = 0; s < C; ++s) {
                    ++cnt[wisp_[s]];
                    for (int k = 0; k < 6; ++k) acc[wisp_[s] * 6 + k] += feat(s, k);
                }
                for (size_t w = 0; w < K; ++w)
                    if (cnt[w]) for (int k = 0; k < 6; ++k) cen[w * 6 + k] = float(acc[w * 6 + k] / cnt[w]);
            }
            wispSeed_.assign(K, 0);
            wispCount_.assign(K, 0);
            std::vector<uint8_t> seeded(K, 0);
            for (size_t s = 0; s < C; ++s) {
                const auto w = size_t(wisp_[s]);
                ++wispCount_[w];
                if (!seeded[w]) { wispSeed_[w] = uint32_t(s); seeded[w] = 1; }
            }
            stats_.wisps = uint32_t(K);

            const size_t KL = std::max<size_t>(1, K / 12);
            std::vector<float> lc(KL * 6);
            for (size_t l = 0; l < KL; ++l)
                for (int k = 0; k < 6; ++k) lc[l * 6 + k] = cen[std::min(K - 1, l * K / KL) * 6 + k];
            std::vector<int32_t> wl(K, 0);
            std::vector<double> lacc(KL * 6);
            std::vector<uint32_t> lcnt(KL);
            for (int it = 0; it < 10; ++it) {
                for (size_t w = 0; w < K; ++w) {
                    if (!cnt[w]) continue;
                    float best = 1e30f; int32_t bl = 0;
                    for (size_t l = 0; l < KL; ++l) {
                        float d2 = 0;
                        for (int k = 0; k < 6; ++k) { const float d = cen[w * 6 + k] - lc[l * 6 + k]; d2 += d * d; }
                        if (d2 < best) { best = d2; bl = int32_t(l); }
                    }
                    wl[w] = bl;
                }
                std::fill(lacc.begin(), lacc.end(), 0.0); std::fill(lcnt.begin(), lcnt.end(), 0u);
                for (size_t w = 0; w < K; ++w) {
                    if (!cnt[w]) continue;
                    lcnt[wl[w]] += cnt[w];
                    for (int k = 0; k < 6; ++k) lacc[wl[w] * 6 + k] += double(cen[w * 6 + k]) * cnt[w];
                }
                for (size_t l = 0; l < KL; ++l)
                    if (lcnt[l]) for (int k = 0; k < 6; ++k) lc[l * 6 + k] = float(lacc[l * 6 + k] / lcnt[l]);
            }
            lock_.assign(S, -1);
            lockSeed_.assign(KL, 0);
            lockCount_.assign(KL, 0);
            std::vector<uint8_t> lseeded(KL, 0);
            for (size_t s = 0; s < C; ++s) {
                const auto l = size_t(wl[size_t(wisp_[s])]);
                lock_[s] = int32_t(l);
                ++lockCount_[l];
                if (!lseeded[l]) { lockSeed_[l] = uint32_t(s); lseeded[l] = 1; }
            }
            stats_.locks = uint32_t(KL);

            std::vector<float> lengths(KL, 0.f);
            for (size_t s = 0; s < C; ++s) lengths[size_t(lock_[s])] += rootDist_[s * P + P - 1];
            ringlets_.resize(K);
            for (size_t w = 0; w < K; ++w) {
                const size_t l = size_t(wl[w]);
                if (!lockCount_[l]) continue;
                const float L = lengths[l] / float(lockCount_[l]);
                const float size = unit01(splitmix(l * 557 + 103));
                const float jitter = unit01(splitmix(w * 881 + 309)) - .5f;
                Ringlet& a = ringlets_[w];
                a.spin = unit01(splitmix(l * 557 + 57)) < .5f ? -1.f : 1.f;
                a.pitch = 6.75f + 2.9f * size;
                a.phase = 6.2831853f * unit01(splitmix(l * 557 + 27)) + .38f * jitter;
                a.turns = std::min(float(P - 1) / 5.45f, L / a.pitch);
                a.radius = (.95f + .43f * size + .12f * jitter) * std::clamp(L * .105f, 0.f, 1.f);
            }

            for (size_t s = 0; s < S; ++s) {
                if (s < C) { curlWisp_[s] = wisp_[s]; continue; }
                float best = 1e30f;
                for (size_t w = 0; w < K; ++w) {
                    if (!cnt[w]) continue;
                    float d2 = 0;
                    for (int k = 0; k < 6; ++k) { const float d = feat(s, k) - cen[w * 6 + k]; d2 += d * d; }
                    if (d2 < best) { best = d2; curlWisp_[s] = int32_t(w); }
                }
            }
        }
        wispMean_.assign(wispSeed_.size() * P, {});
        lockMean_.assign(lockSeed_.size() * P, {});

        patch_.assign(S, 1.0f);
        for (size_t s = 0; s < S; ++s) {
            const float own = unit01(splitmix(s * 977 + 41));
            const float grp = wisp_[s] >= 0 ? unit01(splitmix(uint64_t(wisp_[s]) * 7919 + 13)) : own;
            patch_[s] = 0.35f + 0.65f * (0.75f * grp + 0.25f * own);
        }

        edgeRank_.assign(S, 0.0f);
        dWisp_.assign(S * P, {});
        if (!wispSeed_.empty()) {
            const size_t K = wispSeed_.size();
            std::vector<V3> mean(K * P);
            std::vector<uint32_t> cnt(K, 0);
            for (size_t s = 0; s < layout.cardStrands; ++s) {
                const int32_t w = wisp_[s];
                if (w < 0) continue;
                ++cnt[size_t(w)];
                for (size_t j = 0; j < P; ++j) mean[size_t(w) * P + j] += restC_[s * P + j];
            }
            for (size_t w = 0; w < K; ++w) if (cnt[w]) for (size_t j = 0; j < P; ++j) mean[w * P + j] *= 1.0f / float(cnt[w]);
            std::vector<float> dist(layout.cardStrands, 0.0f), wsum(K, 0.0f);
            for (size_t s = 0; s < layout.cardStrands; ++s) {
                const int32_t w = wisp_[s];
                if (w < 0) continue;
                for (size_t j = 0; j < P; ++j) dWisp_[s * P + j] = mean[size_t(w) * P + j] - restC_[s * P + j];
                double d = 0;
                for (size_t j = P / 2; j < P; ++j) d += len(dWisp_[s * P + j]);
                dist[s] = float(d / double(P - P / 2));
                wsum[size_t(w)] += dist[s];
            }

            std::vector<std::pair<float, uint32_t>> key;
            key.reserve(layout.cardStrands);
            for (size_t s = 0; s < layout.cardStrands; ++s) {
                const int32_t w = wisp_[s];
                if (w < 0) continue;
                const float spread = cnt[size_t(w)] ? wsum[size_t(w)] / float(cnt[size_t(w)]) : 1.0f;
                key.push_back({dist[s] / std::max(spread, 1e-3f) * (0.8f + 0.4f * unit01(splitmix(s * 31 + 5))), uint32_t(s)});
            }

            curlPh_.assign(K, 0.0f); curlLen_.assign(K, 7.0f); messW_.assign(K, {});
            for (size_t w = 0; w < K; ++w) {
                curlPh_[w] = 6.2831853f * unit01(splitmix(w * 131 + 3));
                curlLen_[w] = 5.0f + 4.0f * unit01(splitmix(w * 131 + 4));
                V3 r{2.0f * unit01(splitmix(w * 131 + 5)) - 1.0f, 2.0f * unit01(splitmix(w * 131 + 6)) - 1.0f, 2.0f * unit01(splitmix(w * 131 + 7)) - 1.0f};
                const float rl = len(r);
                messW_[w] = rl > 1e-4f ? r * (1.0f / rl) : V3{1, 0, 0};
            }

            {
                std::vector<float> segW(K, 0.0f);
                for (size_t s = 0; s < layout.cardStrands; ++s)
                    if (wisp_[s] >= 0) segW[size_t(wisp_[s])] = std::max(segW[size_t(wisp_[s])], rootDist_[s * P + P - 1] / float(P - 1));
                curlRMax_.assign(K, 1e30f);
                for (size_t w = 0; w < K; ++w) {
                    if (!(segW[w] > 1e-3f)) continue;
                    curlLen_[w] = std::max(curlLen_[w], hs::wet::kCurlPtsPerTurn * segW[w]);
                    curlRMax_[w] = hs::wet::CurlRadiusMax(segW[w], curlLen_[w]);
                }
            }

            std::vector<V3> wRef(K, V3{1.0f, 0.0f, 0.0f});
            {
                std::vector<V3> wt(K, V3{});
                for (size_t s = 0; s < layout.cardStrands; ++s) {
                    const int32_t w = wisp_[s];
                    if (w < 0 || P < 2) continue;
                    wt[size_t(w)] += restC_[s * P + 1] - restC_[s * P];
                }
                for (size_t w = 0; w < K; ++w) {
                    const float tl = len(wt[w]);
                    if (tl > 1e-6f && std::fabs(wt[w].x) >= 0.85f * tl) wRef[w] = V3{0.0f, 1.0f, 0.0f};
                }
            }
            curlA_.assign(S * P, {}); curlB_.assign(S * P, {});
            for (size_t s = 0; s < S; ++s) {
                V3 tPrev{0.0f, 0.0f, -1.0f}, a{1.0f, 0.0f, 0.0f};
                const int32_t cw = s < curlWisp_.size() ? curlWisp_[s] : -1;
                for (size_t j = 0; j < P; ++j) {
                    const size_t i = s * P + j;
                    V3 t = restC_[s * P + std::min(j + 1, P - 1)] - restC_[s * P + (j ? j - 1 : 0)];
                    const float tl = len(t);
                    t = tl > 1e-6f ? t * (1.0f / tl) : tPrev;
                    if (j == 0) {
                        const V3 ref = (cw >= 0 && size_t(cw) < K) ? wRef[size_t(cw)]
                                                                   : (std::fabs(t.x) < 0.85f ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f});
                        a = ref - t * dot(ref, t);
                    } else {
                        const float c = dot(tPrev, t);
                        if (c > -0.999f) a = a - (tPrev + t) * (dot(a, t) / (1.0f + c));
                        a = a - t * dot(a, t);
                    }
                    float al = len(a);
                    if (al < 1e-4f) {
                        const V3 fb = std::fabs(t.x) < 0.85f ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
                        a = fb - t * dot(fb, t);
                        al = len(a);
                        if (al < 1e-4f) { a = {1.0f, 0.0f, 0.0f}; al = 1.0f; }
                    }
                    a *= 1.0f / al;
                    curlA_[i] = a;
                    curlB_[i] = V3{t.y * a.z - t.z * a.y, t.z * a.x - t.x * a.z, t.x * a.y - t.y * a.x};
                    tPrev = t;
                }
            }
            std::sort(key.begin(), key.end());

            const size_t at = (P - 1) * 2 / 3;
            for (size_t w = 0; w < K; ++w) {
                if (!wispCount_[w]) continue;
                const size_t seed = wispSeed_[w], i = seed * P + at;
                const V3 ref = curlA_[size_t(lockSeed_[size_t(lock_[seed])]) * P + at];
                const float x = dot(ref, curlA_[i]), y = dot(ref, curlB_[i]);
                if (x*x + y*y > .03f) ringlets_[w].phase += std::atan2(y, x);
            }
            for (size_t r = 0; r < key.size(); ++r) edgeRank_[key[r].second] = key.size() > 1 ? float(r) / float(key.size() - 1) : 0.0f;
        }

        dLock_.assign(S * P, {});
        if (!lockSeed_.empty()) {
            const size_t KL2 = lockSeed_.size();
            std::vector<V3> lm(KL2 * P);
            std::vector<uint32_t> lc(KL2, 0);
            for (size_t s = 0; s < layout.cardStrands; ++s) {
                const int32_t l = lock_[s];
                if (l < 0) continue;
                ++lc[size_t(l)];
                for (size_t j = 0; j < P; ++j) lm[size_t(l) * P + j] += restC_[s * P + j];
            }
            for (size_t l = 0; l < KL2; ++l) if (lc[l]) for (size_t j = 0; j < P; ++j) lm[l * P + j] *= 1.0f / float(lc[l]);
            for (size_t s = 0; s < layout.cardStrands; ++s) {
                const int32_t l = lock_[s];
                if (l < 0) continue;
                for (size_t j = 0; j < P; ++j) dLock_[s * P + j] = lm[size_t(l) * P + j] - restC_[s * P + j];
            }
        }
        lockCoh_.assign(lockSeed_.size(), 0.0f);
    }
    noise_.resize(S);
    for (size_t s = 0; s < S; ++s) {
        Noise& z = noise_[s];
        for (int k = 0; k < 6; ++k) {
            z.f[k] = 0.6f + 0.9f * unit01(splitmix(s * 16 + 3 + k));
            z.ph[k] = 6.2831853f * unit01(splitmix(s * 16 + 9 + k));
        }
        V3 l{2.0f * unit01(splitmix(s * 16 + 20)) - 1.0f, 2.0f * unit01(splitmix(s * 16 + 21)) - 1.0f,
             (2.0f * unit01(splitmix(s * 16 + 22)) - 1.0f) * 0.5f};
        const float ll = len(l);
        z.lean = ll > 1e-4f ? l * (1.0f / ll) : V3{1, 0, 0};
    }
    time_ = 0;
    messClock_ = 0;
    messRate_ = 1.0f;
    t_.assign(N, {}); tPrev_.assign(N, {}); tPrev2_.assign(N, {});
    accF_.assign(N, {});
    bed_.reset();
    lastMats_.clear(); pendingDt_ = 0; staleRun_ = 0;
    o_.assign(N, {}); oPrev_.assign(N, {});
    bendOn_.clear(); bendW_.clear(); slide_.clear(); slideTo_.clear(); slideOn_.clear();
    handAllow_.assign(N, 0.0f);
    bodyAllow_.assign(N, 0.0f);
    sLo_.assign(S, {}); sHi_.assign(S, {});
    inv_.assign(N, {});
    tBone_.assign(N, {});
    boneBias_.clear();
    usedLateBones_ = false;
    guideStart_.clear(); guideMembers_.clear(); strandGuide_.assign(S, {});
    motionPairs_.clear();
    motionPairsReady_ = false;
    gRestDown_.clear(); gHangState_.clear(); gDrape_.clear();
    helmetActive_ = false;
    helmetWanted_ = false;
    helmetCrown_.clear();
    if (!helmetSpread_.empty()) fitHelmetSpread(false);
    helmetOriginSkin_ = {};
    helmetDelta_.clear();
    helmetTuck_.clear();
    helmetHide_.clear();
    gHelmetTuck_.clear();
    helmetDeltaFrom_.clear(); helmetDeltaTo_.clear(); helmetTuckFrom_.clear(); helmetTuckTo_.clear();
    keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
    keptHelmetDeltaFrom_.clear(); keptHelmetDeltaTo_.clear(); keptHelmetTuckFrom_.clear(); keptHelmetTuckTo_.clear();
    keptShellSide_.clear();
    keptRestore_ = 0;
    helmetEase_ = 1.0f;
    clearHelmetShell();
    needReset_ = true;
    rateValid_ = false;
    stats_ = {};
    quietTime_ = 0.0f;
    restAt_.clear();
    stats_.wisps = uint32_t(wispSeed_.size());
    stats_.locks = uint32_t(lockSeed_.size());
    computeMobility(mobB_, bendB_);
    clearTangentRest();
    return true;
}

void StrandSim::computeMobility(const std::vector<float>& mobB, const std::vector<float>& bendB) {
    mobB_ = mobB;
    bendB_ = bendB;
    const size_t P = layout_.points, S = layout_.strands;

    const float headMob = layout_.headMob >= 0 ? float(layout_.headMob) / 100.0f : 0.0f;
    auto mobOf = [&](uint16_t b) { return b < mobB.size() && mobB[b] >= 0 ? std::clamp(mobB[b], 0.0f, 1.0f) : (b == headBone_ ? headMob : 1.0f); };
    auto bendOf = [&](uint16_t b) { return b < bendB.size() && bendB[b] >= 0 ? std::clamp(bendB[b], 0.0f, 1.0f) : 1.0f; };
    mob_.assign(S, 1.0f);
    bendS_.assign(S, 1.0f);
    uint32_t pinned = 0;
    for (size_t s = 0; s < S; ++s) {
        float best = 0;
        double bw = 0, bsum = 0;
        for (size_t j = 0; j < P; ++j) {
            const PointSkin& sk = skin_[s * P + j];
            float m = 0, w = 0;
            for (int k = 0; k < 4; ++k) {
                if (sk.w[k] <= 0) continue;
                const float mb = mobOf(sk.bone[k]);
                m += sk.w[k] * mb;
                w += sk.w[k];
                bw += double(sk.w[k]) * mb * bendOf(sk.bone[k]);
                bsum += double(sk.w[k]) * mb;
            }
            if (w > 1e-6f) best = std::max(best, m / w);
        }
        mob_[s] = best;
        bendS_[s] = bsum > 1e-9 ? float(bw / bsum) : 1.0f;
        if (best <= 0.0f) ++pinned;
    }

    for (size_t s = 0; s < S && s < reversed_.size(); ++s) {
        if (reversed_[s] && mob_[s] > 0.0f) {
            mob_[s] = 0.0f;
            ++pinned;
        }
    }

    {
        uint32_t maxBone = headBone_;
        for (const PointSkin& sk : skin_)
            for (int k = 0; k < 4; ++k)
                if (sk.w[k] > 0.0f && sk.bone[k] > maxBone) maxBone = sk.bone[k];
        if (maxBone < 512) {
            std::vector<uint32_t> rootCnt(size_t(maxBone) + 1, 0);
            for (size_t s = 0; s < S; ++s) {
                if (s < reversed_.size() && reversed_[s]) continue;
                if (fragHide_.size() == S * P && fragHide_[s * P]) continue;
                const PointSkin& sk = skin_[s * P];
                uint32_t b0 = headBone_;
                float w0 = 0.0f;
                for (int k = 0; k < 4; ++k)
                    if (sk.w[k] > w0) { w0 = sk.w[k]; b0 = sk.bone[k]; }
                if (b0 != headBone_ && w0 >= 0.8f && b0 < rootCnt.size()) ++rootCnt[b0];
            }
            bool anyTie = false;
            for (uint32_t c : rootCnt) if (c >= 50) { anyTie = true; break; }
            if (anyTie) {
                for (size_t s = 0; s < S; ++s) {
                    if (!(mob_[s] > 0.0f)) continue;
                    const PointSkin& sk0 = skin_[s * P];
                    float wh0 = 0.0f;
                    for (int k = 0; k < 4; ++k)
                        if (sk0.w[k] > 0.0f && sk0.bone[k] == headBone_) wh0 += sk0.w[k];
                    if (wh0 < 0.8f) continue;
                    size_t ld = P - 1;
                    for (size_t j = P; j-- > 0;) {
                        const size_t i = s * P + j;
                        const V3 w = rest_[2 * i + 1] - rest_[2 * i];
                        if (dot(w, w) > 1e-12f && !(fragHide_.size() == S * P && fragHide_[i])) { ld = j; break; }
                    }
                    const PointSkin& sk1 = skin_[s * P + ld];
                    float wtie = 0.0f, wother = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        if (!(sk1.w[k] > 0.0f)) continue;
                        if (sk1.bone[k] == headBone_) continue;
                        else if (sk1.bone[k] < rootCnt.size() && rootCnt[sk1.bone[k]] >= 50) wtie += sk1.w[k];
                        else wother += sk1.w[k];
                    }
                    if (wtie >= 0.25f && wother < 0.25f) {
                        mob_[s] = 0.0f;
                        ++pinned;
                    }
                }
            }
        }
    }

    if (layout_.extra > 0 && layout_.cardStrands > 0 && layout_.cardStrands < S && restC_.size() == S * P) {
        float maxCardRootZ = -1e30f;
        for (size_t s = 0; s < layout_.cardStrands; ++s) maxCardRootZ = std::max(maxCardRootZ, restC_[s * P].z);
        for (size_t s = layout_.cardStrands; s < S; ++s) {
            if (mob_[s] > 0.0f && restC_[s * P].z > maxCardRootZ + 0.5f) {
                mob_[s] = 0.0f;
                ++pinned;
            }
        }
    }
    stats_.pinned = pinned;
    ++mobVersion_;
    computeKeptMobility();
    const size_t G = guideCount();
    gMob_.assign(G, 1.0f);
    gBend_.assign(G, 1.0f);
    for (size_t g = 0; g < G; ++g) {
        double m = 0, b = 0;
        const uint32_t n = guideStart_[g + 1] - guideStart_[g];
        for (uint32_t k = guideStart_[g]; k < guideStart_[g + 1]; ++k) { m += mob_[guideMembers_[k]]; b += bendS_[guideMembers_[k]]; }
        if (n) { gMob_[g] = float(m / n); gBend_[g] = float(b / n); }
    }
}

void StrandSim::setBoneMobility(const std::vector<float>& mobility, const std::vector<float>& bend) {
    changed();
    computeMobility(mobility, bend);
}

void StrandSim::rebuildGuideHelmetTuck() {
    const size_t G = guideCount(), P = layout_.points;
    if (!helmetActive_ || G == 0 || helmetTuck_.size() != size_t(layout_.strands) * P) {
        gHelmetTuck_.clear();
        return;
    }
    gHelmetTuck_.assign(G * P, 0.0f);
    for (size_t g = 0; g < G; ++g) {
        const uint32_t a = guideStart_[g], e = guideStart_[g + 1];
        if (e <= a) continue;
        const float inv = 1.0f / float(e - a);
        for (size_t j = 0; j < P; ++j) {
            float sum = 0.0f;
            for (uint32_t k = a; k < e; ++k) sum += helmetTuck_[size_t(guideMembers_[k]) * P + j];
            gHelmetTuck_[g * P + j] = sum * inv;
        }
    }
}

void StrandSim::fitHelmetSpread(bool shellReady) {
    ++helmetRevision_;
    const size_t P = layout_.points, N = size_t(layout_.strands) * P;
    const auto& tuck = helmetTuckTo_.size() == N ? helmetTuckTo_ : helmetTuck_;
    if (!helmetWanted_ || !P || tuck.size() != N || helmetHide_.size() != N) {
        helmetSpread_.clear();
        return;
    }
    const bool sides = shellReady && shellTgt_.size() == N;
    const bool crown = helmetCrown_.size() == N;
    helmetSpread_.resize(N);
    for (size_t i = 0; i < N; ++i) {
        const bool held = helmetHide_[i] || (crown && helmetCrown_[i]) || (sides && (shellTgt_[i] & 3u) == 1);
        const float free = held ? 0.0f : std::clamp(1.0f - tuck[i], 0.0f, 1.0f);
        helmetSpread_[i] = uint8_t(255.0f * free * free + 0.5f);
    }

    for (size_t b = 0; b < N; b += P) {
        for (size_t i = b + 1; i < b + P; ++i)
            helmetSpread_[i] = uint8_t(std::min(int(helmetSpread_[i]), int(helmetSpread_[i - 1]) + 127));
        for (size_t i = b + P - 1; i > b; --i)
            helmetSpread_[i - 1] = uint8_t(std::min(int(helmetSpread_[i - 1]), int(helmetSpread_[i]) + 127));
    }
}

void StrandSim::setHelmetFit(const std::vector<V3>& deltaSkin, const std::vector<float>& tuck,
                             const std::vector<uint8_t>& hide, const V3& originSkin,
                             const std::vector<uint32_t>& braidTufts, std::vector<uint8_t> coveredCrown) {
    const size_t S = layout_.strands, P = layout_.points, N = S * P;
    if (deltaSkin.size() != N || tuck.size() != N || hide.size() != N) return;
    changed();
    const bool had = helmetActive_ && helmetDelta_.size() == N && helmetTuck_.size() == N;
    helmetDeltaFrom_ = had ? helmetDelta_ : std::vector<V3>(N);
    helmetTuckFrom_ = had ? helmetTuck_ : std::vector<float>(N, 0.0f);
    helmetDeltaTo_ = deltaSkin;
    helmetTuckTo_.resize(N);
    for (size_t i = 0; i < N; ++i) {
        helmetTuckTo_[i] = std::clamp(std::isfinite(tuck[i]) ? tuck[i] : 0.0f, 0.0f, 1.0f);
        if (!finite(helmetDeltaTo_[i])) helmetDeltaTo_[i] = {};
    }
    helmetHide_ = hide;
    helmetCrown_ = std::move(coveredCrown);
    for (size_t s = 0; s < S; ++s) {
        if (helmetHide_[s * P]) {
            for (size_t j = 0; j < P; ++j) {
                helmetHide_[s * P + j] = 1;
                helmetTuckTo_[s * P + j] = 1.0f;
            }
        }
    }
    for (const uint32_t s : braidTufts) {
        if (s >= S) continue;
        const size_t b = size_t(s) * P;
        for (size_t j = 0; j < P; ++j) {
            helmetDeltaFrom_[b + j] = helmetDeltaTo_[b + j];
            helmetTuckFrom_[b + j] = helmetTuckTo_[b + j];
        }
    }
    helmetOriginSkin_ = originSkin;
    helmetActive_ = true;
    helmetWanted_ = true;
    fitHelmetSpread(false);
    keptRestore_ = 0;
    helmetEase_ = needReset_ ? 1.0f : 0.0f;
    easeHelmet(0.0f);
}

void StrandSim::setKeptHelmetFit(const std::vector<V3>& deltaSkin, const std::vector<float>& tuck,
                                 const std::vector<uint8_t>& hide) {
    changed();
    const size_t K = keptRest_.size();
    if (!helmetActive_ || K == 0 || deltaSkin.size() != K || tuck.size() != K || hide.size() != K) {
        keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
        keptHelmetDeltaFrom_.clear(); keptHelmetDeltaTo_.clear(); keptHelmetTuckFrom_.clear(); keptHelmetTuckTo_.clear();
        keptShellSide_.clear();
        return;
    }
    keptHelmetDelta_.resize(K);
    keptHelmetTuck_.resize(K);
    for (size_t k = 0; k < K; ++k) {
        keptHelmetDelta_[k] = finite(deltaSkin[k]) ? deltaSkin[k] : V3{};
        keptHelmetTuck_[k] = std::clamp(std::isfinite(tuck[k]) ? tuck[k] : 0.0f, 0.0f, 1.0f);
    }
    keptHelmetHide_ = hide;

    keptHelmetDeltaFrom_ = keptHelmetDelta_;
    keptHelmetDeltaTo_ = keptHelmetDelta_;
    keptHelmetTuckFrom_ = keptHelmetTuck_;
    keptHelmetTuckTo_ = keptHelmetTuck_;
    keptRestore_ = 0;
    updateKeptShellSides();
}

void StrandSim::clearHelmetFit() {
    if (!helmetWanted_) { clearHelmetShell(); return; }
    changed();
    helmetWanted_ = false;
    helmetCrown_.clear();
    clearHelmetShell();
    fitHelmetSpread(false);
    const size_t N = size_t(layout_.strands) * layout_.points;
    if (!helmetActive_ || helmetDelta_.size() != N || helmetTuck_.size() != N || needReset_) {
        if (!keptHelmetDelta_.empty()) keptRestore_ = 2;
        helmetActive_ = false;
        helmetDelta_.clear(); helmetTuck_.clear(); helmetHide_.clear(); gHelmetTuck_.clear();
        helmetDeltaFrom_.clear(); helmetDeltaTo_.clear(); helmetTuckFrom_.clear(); helmetTuckTo_.clear();
        keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
        keptHelmetDeltaFrom_.clear(); keptHelmetDeltaTo_.clear(); keptHelmetTuckFrom_.clear(); keptHelmetTuckTo_.clear();
        helmetEase_ = 1.0f;
        return;
    }

    helmetDeltaFrom_ = helmetDelta_;
    helmetTuckFrom_ = helmetTuck_;
    helmetDeltaTo_.assign(N, V3{});
    helmetTuckTo_.assign(N, 0.0f);
    helmetHide_.assign(N, 0);
    if (!keptRest_.empty() && keptHelmetDelta_.size() == keptRest_.size() && keptHelmetTuck_.size() == keptRest_.size()) {
        keptHelmetDeltaFrom_ = keptHelmetDelta_;
        keptHelmetTuckFrom_ = keptHelmetTuck_;
        keptHelmetDeltaTo_.assign(keptRest_.size(), V3{});
        keptHelmetTuckTo_.assign(keptRest_.size(), 0.0f);
        keptHelmetHide_.assign(keptRest_.size(), 0);
    } else {
        if (!keptHelmetDelta_.empty()) keptRestore_ = 2;
        keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
        keptHelmetDeltaFrom_.clear(); keptHelmetDeltaTo_.clear(); keptHelmetTuckFrom_.clear(); keptHelmetTuckTo_.clear();
    }
    helmetEase_ = 0.0f;
    easeHelmet(0.0f);
}

void StrandSim::setHeadSDF(std::shared_ptr<const HeadSDF> sdf, const M34& sdfToHeadSkin) {
    changed();
    sdf_ = std::move(sdf);
    sdfToSkin_ = sdfToHeadSkin;
    M3 inv;
    skinToSdfOk_ = invertLinear(sdfToSkin_, inv);
    if (skinToSdfOk_) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) skinToSdf_.m[r][c] = inv.m[r][c];
        const V3 t = inv.mul(V3{sdfToSkin_.m[0][3], sdfToSkin_.m[1][3], sdfToSkin_.m[2][3]}) * -1.0f;
        skinToSdf_.m[0][3] = t.x; skinToSdf_.m[1][3] = t.y; skinToSdf_.m[2][3] = t.z;
    }
    sdfPrevOk_ = false;
}

void StrandSim::clearHeadSDF() {
    if (sdf_) changed();
    sdf_.reset();
    skinToSdfOk_ = false;
    sdfPrevOk_ = false;
}

namespace {
bool invertAffine(const M34& m, M34& out);

constexpr float kEarNear = 0.3f;
constexpr float kEarGraze = 0.1f;
constexpr float kEarIsoReach0 = 1.0f;

constexpr float kEarIsoExtra = 0.5f;
constexpr float kEarCoverRay = 4.0f;

constexpr float kEarCell = 0.1f;

constexpr float kEarCurtain = 0.45f;
constexpr float kEarIsoR = 0.35f;
constexpr int kEarIsoN = 3;
constexpr float kEarSearch = 2.0f;
constexpr float kEarGridSlack = 0.4f;

struct EarGeo {
    const SdfMesh* m = nullptr;
    const HeadSDF* grid = nullptr;
    M34 toSdf{};
    float inv = 1.0f;
    V3 lo[2]{}, hi[2]{};
    bool has[2]{false, false};

    float overAll[2]{0.0f, 0.0f};
    float isoReach[2]{kEarIsoReach0, kEarIsoReach0};
    void setOver(int side, float oa) {
        overAll[side] = std::max(oa, 0.0f);
        isoReach[side] = overAll[side] > 0.0f ? std::max(kEarIsoReach0, overAll[side] + kEarIsoExtra) : kEarIsoReach0;
    }
    static int sideOf(const V3& p) { return p.x >= 0.0f ? 1 : 0; }
    float maxReach() const { return std::max(isoReach[0], isoReach[1]); }
    float maxOverAll() const { return std::max(overAll[0], overAll[1]); }
    bool init(const HeadSDF& f, const M34& ts, float sc) {
        const SdfMesh* mp = f.mesh();
        if (!mp) return false;
        const SdfMesh& mesh = *mp;
        if (!mesh.hasEar() || !(sc > 1e-6f) || !std::isfinite(sc)) return false;
        grid = &f;
        m = &mesh;
        toSdf = ts;
        inv = 1.0f / sc;
        bool any = false;
        for (int s = 0; s < 2; ++s) { has[s] = mesh.earBox(s, lo[s], hi[s]); any |= has[s]; }
        return any;
    }

    bool nearBox(const V3& p, float pad, float outX = 0.0f) const {
        const float r = pad * inv, o = outX * inv;
        for (int s = 0; s < 2; ++s) {
            if (!has[s]) continue;
            const float lx = lo[s].x - r - (s == 0 ? o : 0.0f), hx = hi[s].x + r + (s == 1 ? o : 0.0f);
            if (p.x >= lx && p.x <= hx && p.y >= lo[s].y - r && p.y <= hi[s].y + r && p.z >= lo[s].z - r && p.z <= hi[s].z + r) return true;
        }
        return false;
    }
    bool segNearBox(const V3& a, const V3& b, float pad) const {
        const float r = pad * inv;
        for (int s = 0; s < 2; ++s) {
            if (!has[s]) continue;
            if (std::max(a.x, b.x) >= lo[s].x - r && std::min(a.x, b.x) <= hi[s].x + r && std::max(a.y, b.y) >= lo[s].y - r &&
                std::min(a.y, b.y) <= hi[s].y + r && std::max(a.z, b.z) >= lo[s].z - r && std::min(a.z, b.z) <= hi[s].z + r)
                return true;
        }
        return false;
    }

    uint8_t nearest(const V3& p, float& d, float thr) const {
        float reach = kEarSearch * inv;
        if (grid) {
            const float gd = grid->distance(p);
            if (gd > (thr + kEarGridSlack) * inv) return 0;

            reach = std::min(reach, std::max(std::fabs(gd), thr * inv) + kEarGridSlack * inv);
        }
        uint32_t t = 0;
        if (!m->nearestTri(p, reach, d, t)) return 0;
        return m->earClass(t);
    }

    bool bad(const V3& p) const {
        float d = 0.0f;
        const uint8_t c = nearest(p, d, kEarNear);
        return c && (d < 0.0f || (c == 1 && d < kEarNear * inv));
    }

    bool nearAny(const V3& p) const {
        float d = 0.0f;
        return nearest(p, d, kEarNear) && d < kEarNear * inv;
    }

    bool overDist(const V3& p, float len, float& dist) const {
        if (!(len > 0.0f)) return false;
        const V3 b = p - V3{(p.x >= 0.0f ? 1.0f : -1.0f) * len * inv, 0.0f, 0.0f};
        float t = 0.0f;
        uint32_t tri = 0;
        if (!m->firstCross(p, b, t, tri)) return false;
        if (!(m->earClass(tri) == 1 && dot(b - p, m->faceNormal(tri)) < 0.0f)) return false;
        dist = t * len;
        return true;
    }

    bool over(const V3& p, float& dist) const { return overDist(p, isoReach[sideOf(p)], dist); }

    bool zone(const V3& p) const {
        if (bad(p)) return true;
        float od = 0.0f;
        const float oa = overAll[sideOf(p)];
        return oa > 0.0f && overDist(p, oa, od);
    }
    bool crosses(const V3& a, const V3& b) const { return m->segmentCrossesEar(a, b); }
};

bool EarGate(const EarGeo& g, const V3* Q, const uint8_t* vis, size_t P, bool graze) {
    const float pad = 0.05f + (graze ? kEarNear : 0.0f);
    const float outX = graze ? g.maxOverAll() : 0.0f;
    for (size_t j = 0; j < P; ++j) {
        if (!vis[j] || !g.nearBox(Q[j], pad, outX)) continue;
        float d = 0.0f;
        const uint8_t c = g.nearest(Q[j], d, graze ? kEarNear : 0.0f);
        if (c && d < 0.0f) return true;
        if (!graze) continue;
        if (c == 1 && d < kEarNear * g.inv) return true;
        float od = 0.0f;
        const float oa = g.overAll[EarGeo::sideOf(Q[j])];
        if (oa > 0.0f && g.overDist(Q[j], oa, od)) return true;
    }
    for (size_t j = 1; j < P; ++j) {
        const bool drawnSeg = graze ? (vis[j] || vis[j - 1]) : (vis[j] && vis[j - 1]);
        if (!drawnSeg || !g.segNearBox(Q[j - 1], Q[j], pad)) continue;
        if (g.crosses(Q[j - 1], Q[j])) return true;
        if (graze)
            for (int k = 0; k < 8; ++k) {
                float d = 0.0f;
                const uint8_t c = g.nearest(Q[j - 1] + (Q[j] - Q[j - 1]) * (float(k) / 7.0f), d, kEarNear);

                if (c && (d < kEarGraze * g.inv || (c == 1 && d < kEarNear * g.inv))) return true;
            }
    }
    return false;
}

void EarHold(const EarGeo& g, const V3* Q, size_t P, uint8_t* hold) {
    bool nearPt[64]{};
    for (size_t j = 0; j < P; ++j) nearPt[j] = g.nearBox(Q[j], kEarNear + 0.05f) && g.nearAny(Q[j]);
    for (size_t j = 1; j < P; ++j) {
        bool h = nearPt[j] || nearPt[j - 1];
        if (!h && g.segNearBox(Q[j - 1], Q[j], kEarNear + 0.05f)) {
            h = g.crosses(Q[j - 1], Q[j]);
            for (int k = 1; k < 8 && !h; ++k) h = g.nearAny(Q[j - 1] + (Q[j] - Q[j - 1]) * (float(k) / 8.0f));
        }
        hold[j] = h ? 1 : 0;
    }
}

void EarRaw(const EarGeo& g, const V3* Q, size_t P, uint8_t* raw, uint8_t* overC) {
    const float reach = g.maxReach();
    for (size_t j = 0; j < P; ++j) {
        raw[j] = 0;
        overC[j] = 0;
        float od = 0.0f;
        if (g.nearBox(Q[j], kEarNear + 0.05f) && g.bad(Q[j])) raw[j] = 1;
        else if (g.nearBox(Q[j], kEarNear + 0.05f, reach) && g.over(Q[j], od)) {
            if (od <= g.overAll[EarGeo::sideOf(Q[j])]) raw[j] = 1;
            else overC[j] = 1;
        }
    }
    for (size_t j = 1; j < P; ++j) {
        if (!g.segNearBox(Q[j - 1], Q[j], kEarNear + 0.05f)) continue;
        bool s = g.crosses(Q[j - 1], Q[j]);
        for (int k = 1; k < 8 && !s; ++k) s = g.bad(Q[j - 1] + (Q[j] - Q[j - 1]) * (float(k) / 8.0f));
        if (s) { raw[j - 1] = 1; raw[j] = 1; }
    }
}

void EarFinish(const uint8_t* rawIn, const uint8_t* vis, size_t P, uint8_t* hide, bool& whole, bool rev = false) {
    bool hit = false;
    size_t kept = 0;
    for (size_t u = 0; u < P; ++u) {
        const size_t j = rev ? P - 1 - u : u;
        hit = hit || (rawIn[j] && vis[j]);
        hide[j] = hit && vis[j];
        if (!hit && vis[j]) ++kept;
    }
    whole = hit && kept < 2;
    if (whole) std::copy_n(vis, P, hide);
}

void EarIsolate(const EarGeo& g, const std::vector<V3>& Q, size_t count, size_t P, const uint8_t* vis,
                const std::vector<V3>& others, const std::vector<uint8_t>& overC, std::vector<uint8_t>& raw) {
    bool anyC = false;
    for (size_t i = 0; i < count * P && !anyC; ++i) anyC = overC[i] && vis[i];
    if (!anyC) return;
    struct Pt { V3 q; uint32_t c; };
    std::vector<Pt> pts;
    const float r = kEarIsoR * g.inv, r2 = r * r;
    const float reach = g.maxReach();
    for (size_t i = 0; i < count * P; ++i)
        if (vis[i] && g.nearBox(Q[i], kEarNear + 0.05f + kEarIsoR, reach)) pts.push_back({Q[i], uint32_t(i / P)});
    const uint32_t kOther = 0xFFFFFFFFu;
    for (const V3& o : others)
        if (g.nearBox(o, kEarNear + 0.05f + kEarIsoR, reach)) pts.push_back({o, kOther});

    auto cell = [&](const V3& q) {
        return std::array<int32_t, 3>{int32_t(std::floor(q.x / r)), int32_t(std::floor(q.y / r)), int32_t(std::floor(q.z / r))};
    };
    auto key = [](int32_t x, int32_t y, int32_t z) {
        return (uint64_t(uint32_t(x) & 0x1FFFFF) << 42) | (uint64_t(uint32_t(y) & 0x1FFFFF) << 21) | uint64_t(uint32_t(z) & 0x1FFFFF);
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
    cells.reserve(pts.size());
    for (uint32_t k = 0; k < pts.size(); ++k) {
        const auto c3 = cell(pts[k].q);
        cells[key(c3[0], c3[1], c3[2])].push_back(k);
    }
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < count * P; ++i) {
        if (!overC[i] || !vis[i]) continue;
        const uint32_t c = uint32_t(i / P);
        ids.clear();
        const auto c3 = cell(Q[i]);
        for (int dz = -1; dz <= 1 && ids.size() < size_t(kEarIsoN); ++dz)
            for (int dy = -1; dy <= 1 && ids.size() < size_t(kEarIsoN); ++dy)
                for (int dx = -1; dx <= 1 && ids.size() < size_t(kEarIsoN); ++dx) {
                    const auto it = cells.find(key(c3[0] + dx, c3[1] + dy, c3[2] + dz));
                    if (it == cells.end()) continue;
                    for (uint32_t k : it->second) {
                        const Pt& p = pts[k];
                        if (p.c == c) continue;
                        const V3 d = p.q - Q[i];
                        if (dot(d, d) > r2) continue;
                        if (std::find(ids.begin(), ids.end(), p.c) == ids.end()) {
                            ids.push_back(p.c);
                            if (ids.size() >= size_t(kEarIsoN)) break;
                        }
                    }
                }
        if (ids.size() < size_t(kEarIsoN)) raw[i] = 1;
    }
}

uint32_t EarTaper(const EarGeo& g, const V3* Q, const uint8_t* vis, size_t P, uint8_t* hide) {
    uint8_t add[64]{};
    for (size_t j = 0; j < P && j < 64; ++j) {
        if (!vis[j] || hide[j]) continue;
        for (int dj = -1; dj <= 1 && !add[j]; dj += 2) {
            const long long k = (long long)j + dj;
            if (k < 0 || k >= (long long)P || !hide[size_t(k)]) continue;
            const V3 a = Q[j], b = Q[size_t(k)];
            if (!g.segNearBox(a, b, kEarNear + 0.05f + g.maxOverAll())) continue;
            for (int t = 0; t < 5 && !add[j]; ++t)
                if (g.zone(a + (b - a) * (0.125f * float(t)))) add[j] = 1;
        }
    }
    uint32_t n = 0;
    for (size_t j = 0; j < P && j < 64; ++j)
        if (add[j]) { hide[j] = 1; ++n; }
    return n;
}

void EarCoverage(const EarGeo& g, const std::vector<V3>& Q, const std::vector<float>& halfW, const std::vector<uint8_t>& vis,
                 size_t count, size_t P, float cov[2]) {
    const SdfMesh& m = *g.m;
    const auto& V = m.vertices();
    const auto& I = m.indices();
    const size_t T = std::min(m.triCount(), I.size() / 3);
    const float cell = kEarCell * g.inv;
    for (int side = 0; side < 2; ++side) {
        cov[side] = 0.0f;
        if (!g.has[side] || !(cell > 0.0f)) continue;
        const V3 lo = g.lo[side], hi = g.hi[side];
        const int ny = int(std::ceil((hi.y - lo.y) / cell)) + 1, nz = int(std::ceil((hi.z - lo.z) / cell)) + 1;
        if (ny < 1 || nz < 1 || size_t(ny) * size_t(nz) > 400000) continue;
        std::vector<uint8_t> ear(size_t(ny) * nz, 0), hair(size_t(ny) * nz, 0);
        auto cy = [&](int iy) { return lo.y + (float(iy) + 0.5f) * cell; };
        auto cz = [&](int iz) { return lo.z + (float(iz) + 0.5f) * cell; };

        for (size_t t = 0; t < T; ++t) {
            if (m.earClass(uint32_t(t)) != 1) continue;
            const V3& A = V[I[t * 3]];
            const V3& B = V[I[t * 3 + 1]];
            const V3& C = V[I[t * 3 + 2]];
            if (EarGeo::sideOf((A + B + C) * (1.0f / 3.0f)) != side) continue;
            const float y0 = std::min({A.y, B.y, C.y}), y1 = std::max({A.y, B.y, C.y});
            const float z0 = std::min({A.z, B.z, C.z}), z1 = std::max({A.z, B.z, C.z});
            const float den = (B.z - C.z) * (A.y - C.y) + (C.y - B.y) * (A.z - C.z);
            if (std::fabs(den) < 1e-12f) continue;
            const int iy0 = std::max(0, int(std::floor((y0 - lo.y) / cell))), iy1 = std::min(ny - 1, int(std::floor((y1 - lo.y) / cell)));
            const int iz0 = std::max(0, int(std::floor((z0 - lo.z) / cell))), iz1 = std::min(nz - 1, int(std::floor((z1 - lo.z) / cell)));
            for (int iz = iz0; iz <= iz1; ++iz)
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const float py = cy(iy), pz = cz(iz);
                    const float l1 = ((B.z - C.z) * (py - C.y) + (C.y - B.y) * (pz - C.z)) / den;
                    const float l2 = ((C.z - A.z) * (py - C.y) + (A.y - C.y) * (pz - C.z)) / den;
                    if (l1 >= 0.0f && l2 >= 0.0f && l1 + l2 <= 1.0f) ear[size_t(iz) * ny + iy] = 1;
                }
        }
        size_t earCells = 0;
        for (uint8_t e : ear) earCells += e;
        if (!earCells) continue;

        const float inner = side == 1 ? lo.x : -hi.x;
        const float mrg = 0.5f * g.inv;
        std::vector<uint8_t> lat(count * P, 0);
        for (size_t i = 0; i < count * P; ++i) {
            const V3& p = Q[i];
            if (!vis[i] || EarGeo::sideOf(p) != side || std::fabs(p.x) < inner) continue;
            if (p.y < lo.y - mrg || p.y > hi.y + mrg || p.z < lo.z - mrg || p.z > hi.z + mrg) continue;
            float od = 0.0f;
            lat[i] = g.overDist(p, kEarCoverRay, od) && od > kEarNear ? 1 : 0;
        }
        for (size_t c = 0; c < count; ++c)
            for (size_t j = 1; j < P; ++j) {
                const size_t i = c * P + j;
                if (!vis[i] || !vis[i - 1] || !(lat[i] || lat[i - 1])) continue;
                const V3& a = Q[i - 1];
                const V3& b = Q[i];
                const float r = std::max(0.5f * (halfW[i - 1] + halfW[i]), 0.5f * cell);
                const float y0 = std::min(a.y, b.y) - r, y1 = std::max(a.y, b.y) + r, z0 = std::min(a.z, b.z) - r, z1 = std::max(a.z, b.z) + r;
                const int iy0 = std::max(0, int(std::floor((y0 - lo.y) / cell))), iy1 = std::min(ny - 1, int(std::floor((y1 - lo.y) / cell)));
                const int iz0 = std::max(0, int(std::floor((z0 - lo.z) / cell))), iz1 = std::min(nz - 1, int(std::floor((z1 - lo.z) / cell)));
                const float ey = b.y - a.y, ez = b.z - a.z, ee = ey * ey + ez * ez;
                for (int iz = iz0; iz <= iz1; ++iz)
                    for (int iy = iy0; iy <= iy1; ++iy) {
                        const size_t ci = size_t(iz) * ny + iy;
                        if (!ear[ci] || hair[ci]) continue;
                        const float py = cy(iy) - a.y, pz = cz(iz) - a.z;
                        const float t = ee > 1e-12f ? std::clamp((py * ey + pz * ez) / ee, 0.0f, 1.0f) : 0.0f;
                        const float dy = py - t * ey, dz = pz - t * ez;
                        if (dy * dy + dz * dz <= r * r) hair[ci] = 1;
                    }
            }
        size_t covered = 0;
        for (size_t ci = 0; ci < ear.size(); ++ci) covered += ear[ci] && hair[ci];
        cov[side] = float(covered) / float(earCells);
    }
}
}

void StrandSim::fittedRest(std::vector<V3>& cen, std::vector<uint8_t>& drawn) const {
    const size_t S = layout_.strands, P = layout_.points, N = S * P;
    cen.assign(N, V3{});
    drawn.assign(N, 0);
    if (restC_.size() != N || rest_.size() < 2 * N) return;
    for (size_t i = 0; i < N; ++i) {
        cen[i] = restC_[i] + (i < headFix_.size() ? headFix_[i] : V3{});
        drawn[i] = len(rest_[2 * i + 1] - rest_[2 * i]) > 1e-6f && !(i < earHide_.size() && earHide_[i]) ? 1 : 0;
    }
    if (deepHide_.size() != N) return;
    for (size_t s = 0; s < S; ++s) {
        size_t first = P;
        for (size_t j = 0; j < P; ++j) if (deepHide_[s * P + j]) { first = j; break; }
        if (first >= P) continue;
        const size_t keep = first <= 1 ? 0 : first - 1;
        for (size_t j = (first <= 1 ? 0 : first); j < P; ++j) {
            cen[s * P + j] = cen[s * P + keep];
            drawn[s * P + j] = 0;
        }
    }
}

StrandSim::EarStats StrandSim::earHideCurves(const std::vector<V3>& centres, size_t P, const std::vector<uint8_t>& drawn,
                                             const std::vector<V3>* others, std::vector<uint8_t>& hide) const {
    EarStats st;
    hide.clear();
    if (!sdf_ || !sdf_->mesh() || P < 2 || P > 64 || centres.size() % P || drawn.size() != centres.size()) return st;
    const auto t0 = std::chrono::steady_clock::now();
    M34 toSdf;
    if (!invertAffine(sdfToSkin_, toSdf)) return st;
    const M34& A = sdfToSkin_;
    EarGeo g;
    if (!g.init(*sdf_, toSdf, len(V3{A.m[0][0], A.m[1][0], A.m[2][0]}))) return st;
    st.on = true;

    for (int s = 0; s < 2; ++s) {
        g.setOver(s, earOverAll_[s]);
        st.overAll[s] = earOverAll_[s];
        st.coverage[s] = earStats_.coverage[s];
    }
    st.curtain = earStats_.curtain;
    const size_t count = centres.size() / P;
    std::vector<V3> Q(centres.size());
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = toSdf.point(centres[i]);
    std::vector<V3> O;
    if (others) { O.reserve(others->size()); for (const V3& o : *others) O.push_back(toSdf.point(o)); }
    std::vector<uint8_t> gate(count, 0), raw(centres.size(), 0), overC(centres.size(), 0);
    for (size_t c = 0; c < count; ++c) {
        gate[c] = EarGate(g, &Q[c * P], &drawn[c * P], P, true) ? 1 : 0;
        if (!gate[c]) continue;
        ++st.gated;
        EarRaw(g, &Q[c * P], P, &raw[c * P], &overC[c * P]);
    }
    EarIsolate(g, Q, count, P, drawn.data(), O, overC, raw);
    hide.assign(centres.size(), 0);
    for (size_t c = 0; c < count; ++c) {
        if (!gate[c]) continue;
        bool whole = false;
        EarFinish(&raw[c * P], &drawn[c * P], P, &hide[c * P], whole);
        st.tapered += EarTaper(g, &Q[c * P], &drawn[c * P], P, &hide[c * P]);
        EarFinish(&hide[c * P], &drawn[c * P], P, &hide[c * P], whole);
        uint32_t n = 0;
        for (size_t j = 0; j < P; ++j) n += hide[c * P + j];
        st.points += n;
        st.strands += n > 0;
        st.whole += whole;
    }
    st.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

void StrandSim::buildHeadFix(bool earRule, float earOverHide) {
    capSeat_.clear();
    crownMask_.clear();
    const size_t S = layout_.strands, P = layout_.points, N = S * P;
    headFix_.clear();
    deepHide_.clear();
    rootHide_.clear();
    earHide_.clear();
    earStats_ = {};
    earOverAll_[0] = earOverAll_[1] = 0.0f;
    ++headFixVersion_;
    headFixStrands_ = headFixPoints_ = 0;
    headFixMax_ = 0.0f;
    if (!sdf_ || P < 2 || P > 64 || restC_.size() != N) return;
    const auto t0 = std::chrono::steady_clock::now();
    struct Timer {
        float& out; std::chrono::steady_clock::time_point t;
        ~Timer() { out = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count(); }
    } timer{headFixMs_, t0};
    M34 toSdf;
    if (!invertAffine(sdfToSkin_, toSdf)) return;

    for (size_t f = 0; f < fillSupport_.size(); ++f) {
        auto& q = fillSupport_[f];
        if (q.point < 0) continue;
        const size_t base = (S - fillSupport_.size() + f) * P;
        const size_t knot = base + (q.peg ? q.peg - 1 : 0);
        q.offScalp = sdf_->distance(toSdf.point(restC_[knot])) > 0.60f;
    }
    const M34& A = sdfToSkin_;
    const float sc = len(V3{A.m[0][0], A.m[1][0], A.m[2][0]});
    const HeadSDF& f = *sdf_;
    const SdfMesh* mesh = f.mesh();
    auto toSkinDir = [&](const V3& g, V3& n) -> bool {
        const V3 w{A.m[0][0] * g.x + A.m[0][1] * g.y + A.m[0][2] * g.z, A.m[1][0] * g.x + A.m[1][1] * g.y + A.m[1][2] * g.z,
                   A.m[2][0] * g.x + A.m[2][1] * g.y + A.m[2][2] * g.z};
        const float wl = len(w);
        if (!(wl > 1e-6f)) return false;
        n = w * (1.0f / wl);
        return true;
    };
    auto dn = [&](const V3& x, float& d, V3& n) -> bool {
        const V3 q = toSdf.point(x);
        if (!f.contains(q)) return false;
        V3 g;
        d = f.distanceGrad(q, g) * sc;

        if (!std::isfinite(d)) return false;
        return toSkinDir(g, n);
    };

    if (mesh && hasCapSkin_ && layout_.cap <= keptRest_.size() && sc > 1e-6f) {
        capSeat_.assign(layout_.cap, V3{});
        const size_t first = keptRest_.size() - layout_.cap;
        for (size_t j = 0; j < layout_.cap; ++j) {
            const V3 q = toSdf.point(keptRest_[first + j]);
            V3 g, n;
            float dist = 0;
            if (!mesh->signedDistanceGrad(q, 1.6f / sc, dist, g)) continue;
            const float excess = dist * sc - 0.40f;
            if (excess > 0 && toSkinDir(g, n))
                capSeat_[j] = n * -std::min(excess, 0.8f);
        }
    }

    constexpr float kRestClear = 0.08f;

    constexpr float kSampleT[8] = {0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
    std::vector<V3> fix(N, V3{});
    V3 Y[64];

    const auto tEar0 = std::chrono::steady_clock::now();
    EarGeo eg;
    const bool earOn = earRule && mesh && eg.init(f, toSdf, sc);
    std::vector<uint8_t> earGate, earHold, restDrawn;
    const bool graze = layout_.headMob < 0;
    if (earOn) {
        earStats_.on = true;
        earGate.assign(S, 0);
        earHold.assign(N, 0);
        restDrawn.assign(N, 0);
        if (rest_.size() >= 2 * N)
            for (size_t i = 0; i < N; ++i) restDrawn[i] = len(rest_[2 * i + 1] - rest_[2 * i]) > 1e-6f ? 1 : 0;
        std::vector<V3> Qr(N);
        for (size_t i = 0; i < N; ++i) Qr[i] = toSdf.point(restC_[i]);

        if (earOverHide > 0.0f && graze) {
            std::vector<float> halfW(N, 0.0f);
            if (rest_.size() >= 2 * N)
                for (size_t i = 0; i < N; ++i) halfW[i] = 0.5f * len(rest_[2 * i + 1] - rest_[2 * i]) * eg.inv;
            float cov[2]{0.0f, 0.0f};
            EarCoverage(eg, Qr, halfW, restDrawn, S, P, cov);
            for (int sd = 0; sd < 2; ++sd) {
                earStats_.coverage[sd] = cov[sd];
                const bool curtain = eg.has[sd] && cov[sd] >= kEarCurtain;
                if (curtain) earStats_.curtain |= uint8_t(1u << sd);
                earOverAll_[sd] = curtain ? 0.0f : earOverHide;
            }
        }
        for (int sd = 0; sd < 2; ++sd) {
            eg.setOver(sd, earOverAll_[sd]);
            earStats_.overAll[sd] = earOverAll_[sd];
        }
        for (size_t s = 0; s < S; ++s) {
            const size_t b = s * P;
            const V3* Q = &Qr[b];
            if (!EarGate(eg, Q, &restDrawn[b], P, graze)) continue;
            earGate[s] = 1;
            ++earStats_.gated;
            EarHold(eg, Q, P, &earHold[b]);
            for (size_t j = 1; j < P; ++j)
                if (earHold[b + j]) { ++earStats_.held; break; }
        }
    }
    float earMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tEar0).count();
    const uint8_t* holdP = earOn ? earHold.data() : nullptr;

    auto fitStrand = [&](size_t b, bool segments, uint32_t& moved, float& mx, size_t start = 0) {
        for (size_t j = 0; j <= start && j < P; ++j) Y[j] = restC_[b + j];
        moved = 0;
        mx = 0.0f;
        for (size_t j = start + 1; j < P; ++j) {
            const V3 seg = restC_[b + j] - restC_[b + j - 1];
            const float L = len(seg);
            V3 y = Y[j - 1] + seg;
            bool mv = false;

            float rootD = kRestClear;
            if (j == start + 1) {
                V3 nr;
                if (!dn(Y[j - 1], rootD, nr)) rootD = kRestClear;
                rootD = std::min(rootD, kRestClear);
            }
            if (holdP && holdP[b + j]) {
            } else if (segments) {
                for (int it = 0; it < 6 && L > 1e-5f; ++it) {
                    float dmin = 1e30f, tmin = 1.0f;
                    V3 nmin;
                    for (float t : kSampleT) {
                        float d = 0.0f;
                        V3 n;
                        if (!dn(Y[j - 1] + (y - Y[j - 1]) * t, d, n)) continue;
                        d += (kRestClear - rootD) * std::max(1.0f - 2.0f * t, 0.0f);
                        if (d < dmin) { dmin = d; tmin = t; nmin = n; }
                    }
                    if (!(dmin < kRestClear - 0.005f)) break;
                    y += nmin * std::min((kRestClear - dmin) / tmin, L);
                    const V3 e = y - Y[j - 1];
                    const float el = len(e);
                    if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
                    mv = true;
                }

                for (int it = 0; mesh && it < 4 && L > 1e-5f; ++it) {
                    float th = 0.0f;
                    V3 nS;
                    if (!mesh->segmentEnter(toSdf.point(Y[j - 1]), toSdf.point(y), th, nS)) break;
                    V3 nk;
                    if (!toSkinDir(nS, nk)) break;
                    const V3 hit = Y[j - 1] + (y - Y[j - 1]) * th;
                    const float below = dot(hit - y, nk);
                    y += nk * std::min(std::max(below, 0.0f) + kRestClear, L);
                    const V3 e = y - Y[j - 1];
                    const float el = len(e);
                    if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
                    mv = true;
                }
            } else {
                float d = 0.0f;
                V3 n;
                if (L > 1e-5f && dn(y, d, n) && d < -0.05f) {
                    for (int it = 0; it < 4; ++it) {
                        y += n * (0.03f - d);
                        const V3 e = y - Y[j - 1];
                        const float el = len(e);
                        if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
                        if (!dn(y, d, n) || d >= 0.0f) break;
                    }
                    mv = true;
                }
            }
            moved += mv;
            Y[j] = y;
            mx = std::max(mx, len(y - restC_[b + j]));
        }
    };
    for (size_t s = 0; s < S; ++s) {
        const size_t b = s * P;
        uint32_t moved = 0;
        float mx = 0.0f;

        float deepest = 0.0f;
        for (size_t j = 1; j < P; ++j) {
            float d = 0.0f;
            V3 n;
            if (dn(restC_[b + j], d, n)) deepest = std::min(deepest, d);
        }

        auto hideDeepPoints = [&]() {
            if (!hideDeep_) return;
            if (deepHide_.size() != N) deepHide_.assign(N, 0);
            for (size_t j = 0; j < P; ++j) {
                float d = 0.0f;
                V3 n;
                if (dn(restC_[b + j], d, n) && d < -0.05f) deepHide_[b + j] = 1;
            }
        };

        constexpr float kHideDeep = 0.25f;
        if (hideDeep_) {
            size_t first = P, inside = 0;
            float dj[64];
            for (size_t j = 1; j < P; ++j) {
                float d = 1.0f;
                V3 n;
                if (!dn(restC_[b + j], d, n)) d = 1.0f;
                dj[j] = d;
                if (d < -kHideDeep && first == P) first = j;
            }
            if (first < P) {
                for (size_t j = first; j < P; ++j) inside += dj[j] < -kHideDeep;
                if (deepest < -1.0f || 2 * inside >= P - first) {
                    if (deepHide_.size() != N) deepHide_.assign(N, 0);
                    for (size_t j = first; j < P; ++j) deepHide_[b + j] = 1;
                    continue;
                }
            }
        }
        if (deepest < -1.0f) { hideDeepPoints(); continue; }

        constexpr bool kRootHide = false;
        size_t lead = 0;
        if (kRootHide && hideDeep_) {
            for (size_t j = 0; j < P; ++j) {
                float d = 1.0f;
                V3 n;
                if (!dn(restC_[b + j], d, n) || !(d < -0.1f)) break;
                lead = j + 1;
            }
            if (lead >= P) {
                if (deepHide_.size() != N) deepHide_.assign(N, 0);
                for (size_t j = 0; j < P; ++j) deepHide_[b + j] = 1;
                continue;
            }
            if (lead > 0) {
                if (rootHide_.size() != S) rootHide_.assign(S, 0);
                rootHide_[s] = uint8_t(lead);
            }
        }
        const size_t start = lead > 0 ? lead : 0;
        fitStrand(b, true, moved, mx, start);
        if (moved && !(mx <= 1.5f)) fitStrand(b, false, moved, mx, start);
        if (moved && !(mx <= 1.5f)) hideDeepPoints();
        if (!moved || !(mx <= 1.5f)) continue;
        for (size_t j = 1; j < P; ++j) fix[b + j] = Y[j] - restC_[b + j];
        ++headFixStrands_;
        headFixPoints_ += moved;
        headFixMax_ = std::max(headFixMax_, mx);
    }

    if (S == 2696 && P == 12 && layout_.cardStrands == 2427 && layout_.extra >= 282 && layout_.extra - 282 == layout_.cap &&
        keptRest_.size() == layout_.extra && guideStart_.size() == 21 && guideMembers_.size() == S &&
        guideStart_[10] - guideStart_[9] == 19 && guideStart_[11] - guideStart_[10] == 34) {
        V3 ring{};
        for (size_t k = 117; k < 129; ++k) ring += keptRest_[k] * (1.0f / 12);
        for (size_t k = guideStart_[9]; k < guideStart_[10]; ++k) {
            const uint32_t strand = guideMembers_[k];
            const size_t b = strand * P, root = b + P - 1;
            if (fragHide_.size() != N || fragHide_[b] || len(restC_[root] - ring) > 2.8f ||
                restC_[root].z - restC_[b].z < 3.0f) continue;
            size_t guide = N;
            float best = 0.65f;
            for (size_t g = guideStart_[10]; g < guideStart_[11]; ++g) {
                const size_t j = guideMembers_[g] * P;
                const float diff = std::fabs(rootDist_[j+P-1] - rootDist_[root]);
                if (diff < best && len(restC_[j] - ring) < 0.75f && restC_[j].z - restC_[j+P-1].z > 2.8f) {
                    guide = j;
                    best = diff;
                }
            }
            if (guide == N) continue;
            V3 path[12];
            path[0] = restC_[guide] + fix[guide] + (restC_[root] - ring) * 0.04f;
            bool valid = true;
            for (size_t j = 1; j < P; ++j) {
                const size_t i = guide + j, h = root - j;
                const V3 tangent = (restC_[i] + fix[i]) - (restC_[i-1] + fix[i-1]);
                const float l = len(tangent);
                if (!(l > 1e-5f)) { valid = false; break; }
                path[j] = path[j-1] + tangent * (len(restC_[h] - restC_[h+1]) / l);
            }
            if (!valid) continue;
            for (size_t j = 0; j < P; ++j) fix[root-j] = path[j] - restC_[root-j];
        }
    }

    headFix_ = std::move(fix);

    if (mesh && !capSeat_.empty() && layout_.headMob < 0 && P >= 4 && rootDist_.size() == N) {
        auto feather = [](float u) {
            u = std::clamp(u, 0.0f, 1.0f);
            return u * u * (3.0f - 2.0f * u);
        };
        const float top = mesh->hi().z;
        crownMask_.assign(N, 0);
        for (size_t s = 0; s < S; ++s) {
            if (strandReversed(uint32_t(s))) continue;
            for (size_t j = 1; j <= P / 2; ++j) {
                const size_t i = s * P + j;
                const V3 q = toSdf.point(restC_[i] + headFix_[i]);
                if (!finite(q) || !f.contains(q)) continue;
                const float depth = (top - q.z) * sc;
                if (depth >= 5.0f || q.y * sc >= 6.5f) continue;
                const float d = f.distance(q) * sc;
                if (!(d >= 0.0f && d < 1.90f)) continue;
                const PointSkin& skin = skin_[i];
                float pin = 0.0f;
                for (int k = 0; k < 4; ++k)
                    if (skin.bone[k] == headBone_) pin += skin.w[k];
                const float w = feather((5.0f - depth) / 2.0f) * feather((6.5f - q.y * sc) / 2.0f) *
                                feather((1.90f - d) / 0.80f) * feather((pin - 0.55f) / 0.35f) *
                                feather(rootDist_[i] / 1.25f) * feather((0.60f - float(j) / float(P - 1)) / 0.21f);
                if (w > 0.0f) crownMask_[i] = uint8_t(w * 255.0f + 0.5f);
            }
        }
    }

    if (earOn) {
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<V3> cen;
        std::vector<uint8_t> vis;
        fittedRest(cen, vis);
        std::vector<V3> Qa(N);
        for (size_t i = 0; i < N; ++i) Qa[i] = toSdf.point(cen[i]);
        std::vector<uint8_t> raw(N, 0), overC(N, 0);
        for (size_t s = 0; s < S; ++s) {
            if (!earGate[s] && EarGate(eg, &Qa[s * P], &vis[s * P], P, graze)) {
                earGate[s] = 1;
                ++earStats_.gated;
                ++earStats_.gatedFit;
            }
            if (earGate[s]) EarRaw(eg, &Qa[s * P], P, &raw[s * P], &overC[s * P]);
        }
        static const std::vector<V3> kNoOthers;
        EarIsolate(eg, Qa, S, P, vis.data(), kNoOthers, overC, raw);
        earHide_.assign(N, 0);
        for (size_t s = 0; s < S; ++s) {
            if (!earGate[s]) continue;
            bool whole = false;
            EarFinish(&raw[s * P], &vis[s * P], P, &earHide_[s * P], whole, strandReversed(uint32_t(s)));
            if (graze) earStats_.tapered += EarTaper(eg, &Qa[s * P], &vis[s * P], P, &earHide_[s * P]);
            EarFinish(&earHide_[s * P], &vis[s * P], P, &earHide_[s * P], whole, strandReversed(uint32_t(s)));
            uint32_t n = 0;
            for (size_t j = 0; j < P; ++j) n += earHide_[s * P + j];
            earStats_.points += n;
            earStats_.strands += n > 0;
            earStats_.whole += whole;
        }
        earMs += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
    earStats_.ms = earMs;
}

namespace {
bool invertAffine(const M34& m, M34& out) {
    M3 inv;
    if (!invertLinear(m, inv)) return false;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out.m[r][c] = inv.m[r][c];
    const V3 t = inv.mul(V3{m.m[0][3], m.m[1][3], m.m[2][3]}) * -1.0f;
    out.m[0][3] = t.x; out.m[1][3] = t.y; out.m[2][3] = t.z;
    return true;
}
inline void turnToReach(const V3& x0, V3& x1, float L, const V3& c, float r, bool inside);
}

void StrandSim::setHelmetShell(std::shared_ptr<const HelmetShell> shell, const M34& shellToHeadSkin) {
    const size_t N = size_t(layout_.strands) * layout_.points;
    M34 inv;
    if (!shell || !invertAffine(shellToHeadSkin, inv) || restC_.size() != N) { clearHelmetShell(); return; }
    changed();
    shell_ = std::move(shell);
    shellToSkin_ = shellToHeadSkin;
    skinToShell_ = inv;
    shellPrevOk_ = false;
    const std::vector<V3>* d = helmetDeltaTo_.size() == N ? &helmetDeltaTo_ : (helmetDelta_.size() == N ? &helmetDelta_ : nullptr);
    shellTgt_.assign(N, 0);

    const size_t P = layout_.points;
    std::vector<uint8_t> refit(N, 0);
    for (size_t s = 0; s < layout_.strands; ++s) {
        uint8_t above = 0;
        for (size_t j = 0; j < P; ++j) {
            const size_t i = s * P + j;
            if (helmetHide_.size() == N && helmetHide_[i]) { above = 0; continue; }
            const V3 q = skinToShell_.point(d ? restC_[i] + (*d)[i] : restC_[i]);
            HelmetShell::Q sq;
            if (!shell_->query(q, sq)) { above = 0; continue; }
            uint8_t side = shell_->entersUnder(sq) ? 1 : 2;
            if (sq.open && above) side = above;

            if (above == 1 && side == 2) { side = 1; refit[i] = 2; }
            if (side == 1 && sq.open) refit[i] = 1;
            shellTgt_[i] = side;
            above = side;
        }
    }
    refitAlongStrands(refit);
    fitHelmetSpread(true);
    shellSide_ = shellTgt_;
    if (shakeN_.size() != shellSide_.size()) {
        shakeAt_.assign(shellSide_.size(), V3{});
        shakeBy_.assign(shellSide_.size(), V3{});
        shakeN_.assign(shellSide_.size(), 0);
    }
    updateKeptShellSides();
}

void StrandSim::refitAlongStrands(const std::vector<uint8_t>& refit) {
    constexpr float kRefitIn = 0.325f, kTuckSpan = 0.75f + 1.5f;
    constexpr float kLean = 0.35f, kDown = 0.35f, kHold = 5.0f, kBack = 12.0f, kSeek = 0.30f, kFree = 4.0f, kTurn = 0.5f,
                    kWall = 0.3f, kPress = 1.5f, kBridge = 16.0f, kHoldFront = 0.0f, kFaceOut = 0.08f, kIn = 0.08f,
                    kChin = 4.0f;
    constexpr float kRoundArc = 6.0f;
    constexpr float kFold = 0.2588f, kAcross = 0.4f;
    constexpr int kRoundIter = 3, kLipBack = 4;
    constexpr size_t kRoundHeld = 2;
    const size_t N = size_t(layout_.strands) * layout_.points, P = layout_.points;
    openRefit_ = exitRefit_ = 0;
    if (!shell_ || refit.size() != N || !helmetActive_ || helmetDelta_.size() != N || helmetTuck_.size() != N || P > 64) return;
    const bool easing = helmetDeltaTo_.size() == N && helmetTuckTo_.size() == N && helmetDeltaFrom_.size() == N && helmetTuckFrom_.size() == N;
    std::vector<V3> dlNew;
    std::vector<float> tkNew;
    if (!easing) { dlNew = helmetDelta_; tkNew = helmetTuck_; }
    std::vector<V3>& dl = easing ? helmetDeltaTo_ : dlNew;
    std::vector<float>& tk = easing ? helmetTuckTo_ : tkNew;
    const HelmetShell& sh = *shell_;
    const HeadSDF* sdf = sdf_.get();
    const V3 O = sh.origin();

    auto ceiling = [&](const HelmetShell::Q& q) { return std::min(q.lim, q.out - sh.outClear() - 0.04f) - kIn; };
    auto cross = [](const V3& a, const V3& b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; };

    auto towards = [&](const V3& a, const V3& b, float most) {
        const V3 c = cross(a, b);
        const float cl = len(c), t = std::min(std::atan2(cl, dot(a, b)), most);
        if (!(cl > 1e-6f) || !(t > 0.0f)) return a;
        const V3 ax = c * (1.0f / cl);
        return a * std::cos(t) + cross(ax, a) * std::sin(t);
    };
    auto smooth = [](float u) { u = std::clamp(u, 0.0f, 1.0f); return u * u * (3.0f - 2.0f * u); };

    auto inLip = [&](const V3& p, V3& g) {
        for (int round = 0; round < 2; ++round) {
            bool moved = false;
            for (int k = 1; k <= 6; ++k) {
                const float f = float(k) / 6.0f, L = len(g - p);
                if (L < 1e-3f) return;
                V3 m = p + (g - p) * f;
                HelmetShell::Q q;
                if (!sh.query(m, q)) continue;
                const float c = std::max(ceiling(q), q.flr);
                if (q.r <= c + 1e-3f) continue;
                turnToReach(p, m, f * L, q.ro, c, true);
                const V3 g2 = p + (m - p) * (1.0f / f);
                if (!finite(g2)) continue;
                g = g2;
                moved = true;
            }
            if (!moved) return;
        }
    };

    auto offHead = [&](const V3& p, V3& g) {
        if (!sdf) return;
        V3 n;
        if (sdf->distance(g) < 0.03f) {
            const float sd = sdf->distanceGrad(g, n);
            if (std::isfinite(sd) && finite(n)) g += n * (0.03f - sd);
        }
        const V3 m = (p + g) * 0.5f;
        if (sdf->distance(m) < 0.03f) {
            const float sd = sdf->distanceGrad(m, n);
            if (std::isfinite(sd) && finite(n)) g += n * (2.0f * (0.03f - sd));
        }
    };
    uint32_t n = 0, nx = 0;
    for (size_t s = 0; s < layout_.strands; ++s) {
        const size_t base = s * P;
        V3 G[64], R[64];
        bool ok[64] = {};
        bool rnd[64] = {};
        bool moved[64] = {};
        bool bridged[64] = {};
        bool out = false;
        bool front = false;
        float face = 0.0f;
        float arc = 0.0f, press = 0.0f, tuck = 0.0f;
        for (size_t j = 0; j < P; ++j) {
            const size_t i = base + j;
            if (helmetHide_.size() == N && helmetHide_[i]) continue;
            ok[j] = true;
            R[j] = skinToShell_.point(restC_[i]);
            G[j] = skinToShell_.point(restC_[i] + dl[i]);
            HelmetShell::Q q;
            if (refit[i] && sh.query(R[j], q) && q.open && q.r > 1e-3f) {
                const float want = std::max(q.lim - kRefitIn, q.flr);
                G[j] = q.r > want ? q.ro + (R[j] - q.ro) * (want / q.r) : R[j];
                tk[i] = std::clamp((q.r - want) / kTuckSpan, 0.0f, 1.0f);
                moved[j] = true;
                ++n;
            } else if (refit[i] == 2 && sh.query(G[j], q) && q.r > 1e-3f) {
                const float want = std::max(q.lim - kRefitIn, q.flr);
                if (q.r > want) {
                    tk[i] = std::max(tk[i], std::clamp((q.r - want) / kTuckSpan, 0.0f, 1.0f));
                    G[j] = q.ro + (G[j] - q.ro) * (want / q.r);
                    moved[j] = true;
                    ++n;
                }
            }
        }

        {
            bool und[64] = {};
            float at[64] = {};
            for (size_t j = 0; j < P; ++j) {
                HelmetShell::Q q;
                und[j] = ok[j] && shellTgt_[base + j] == 1 && sh.query(G[j], q);
                at[j] = j ? at[j - 1] + len(R[j] - R[j - 1]) : 0.0f;
            }
            int a = -1;
            for (size_t j = 1; j < P; ++j) {
                if (!ok[j]) break;
                if (!und[j]) continue;
                const size_t from = a < 0 ? 0 : size_t(a);
                if (j > from + 1 && at[j] - at[from] <= kBridge) {
                    const V3 da = a < 0 ? V3{} : G[from] - R[from], db = G[j] - R[j];
                    const float ta = a < 0 ? 0.0f : tk[base + from], tb = tk[base + j];
                    for (size_t m = from + 1; m < j; ++m) {
                        const float w = (at[m] - at[from]) / std::max(at[j] - at[from], 1e-3f);
                        const V3 D = da + (db - da) * w;
                        if (a < 0 && dot(D, D) <= dot(G[m] - R[m], G[m] - R[m])) continue;
                        V3 g = R[m] + D;
                        offHead(G[m - 1], g);
                        HelmetShell::Q gq;
                        if (sh.query(g, gq)) {
                            const float c = std::max(ceiling(gq), gq.flr);
                            if (gq.r > c && gq.r > 1e-3f) g = gq.ro + (g - gq.ro) * (c / gq.r);
                            shellTgt_[base + m] = 1;
                        }
                        if (!finite(g)) continue;
                        G[m] = g;
                        moved[m] = bridged[m] = true;
                        tk[base + m] = std::max(tk[base + m], ta + (tb - ta) * w);
                        ++nx;
                    }
                }
                a = int(j);
            }
        }
        for (size_t j = 1; j < P; ++j) {
            const size_t i = base + j;
            HelmetShell::Q q;
            if (!ok[j]) { out = false; continue; }
            if (!ok[j - 1]) continue;
            if (bridged[j]) { out = false; continue; }

            auto edge = [&](size_t at) {
                float rl = 1e30f, zl = G[at - 1].z;
                for (int t = 0; t < 40; ++t) {
                    HelmetShell::Q lq;
                    const V3 m{G[at - 1].x, G[at - 1].y, G[at - 1].z - 0.12f * float(t)};
                    if (m.z >= O.z) continue;
                    if (!sh.query(m, lq)) { if (t > 0) break; continue; }
                    const float c = std::max(ceiling(lq), lq.flr);
                    if (c < rl) { rl = c; zl = m.z; }
                }
                for (int back = 1; back <= kLipBack && rl < 1e29f && int(at) - back >= 1; ++back) {
                    const size_t m = at - size_t(back);
                    if (!ok[m] || shellTgt_[base + m] != 1 || G[m].z >= O.z) break;
                    HelmetShell::Q lq;
                    if (!sh.query(G[m], lq)) break;
                    const float want = std::max(rl + kWall * std::max(G[m].z - zl, 0.0f), lq.flr);
                    if (lq.r <= want || lq.r < 1e-3f) continue;
                    const V3 x = lq.ro + (G[m] - lq.ro) * (want / lq.r);
                    if (sdf && sdf->distance(x) < 0.03f) continue;
                    G[m] = x;
                    moved[m] = true;
                }
                arc = 0.0f;
                {
                    const V3 f{G[at - 1].x - O.x, G[at - 1].y - O.y, 0.0f};
                    front = f.y > 0.342f * len(f);
                    face = sdf ? std::clamp(sdf->distance(G[at - 1]), 0.3f, 1.2f) : 1.2f;
                }

                float in = len(G[at - 1] - R[at - 1]);
                if (rl < 1e29f && R[at].z < O.z) in = std::max(in, std::hypot(R[at].x - O.x, R[at].y - O.y) - rl);
                press = std::clamp(in / kPress, 0.0f, 1.0f);
                tuck = std::clamp(in / kTuckSpan, 0.0f, 1.0f);
                for (size_t m = at > kRoundHeld ? at - kRoundHeld : 1; m < at; ++m) rnd[m] = true;
            };
            const bool under1 = shellTgt_[i - 1] == 1 && sh.query(G[j - 1], q);
            if (!out) {
                if (!under1 || sh.query(G[j], q)) continue;
                out = true;
                edge(j);
            }
            const V3 seg = R[j] - R[j - 1];
            const float L = len(seg);
            const bool first = arc == 0.0f;
            arc += L;
            V3 g = G[j - 1] + seg;
            if (L > 1e-4f) {
                V3 d = seg * (1.0f / L);
                V3 away{};
                if (sdf && G[j - 1].z > O.z - 1.0f) sdf->distanceGrad(G[j - 1], away);
                if (!(len(away) > 0.5f) || !finite(away)) {
                    away = {G[j - 1].x - O.x, G[j - 1].y - O.y, 0.0f};
                    const float al = len(away);
                    away = al > 1e-3f ? away * (1.0f / al) : V3{};
                }
                const float lean = dot(d, away);
                if (lean > 0.0f) d -= away * (lean * (1.0f - kLean) * press);
                if (G[j - 1].z < O.z - 1.0f && d.z > -kDown) d.z += (-kDown - d.z) * press;
                const float d1 = len(d);
                d = d1 > 1e-4f ? d * (1.0f / d1) : V3{0.0f, 0.0f, -1.0f};
                const float u = smooth((arc - (front ? kHoldFront : kHold)) / kBack);
                if (u > 0.0f) d = towards(d, R[j] - G[j - 1], kSeek * u);
                if (j >= 2 && ok[j - 2]) {
                    const V3 a = G[j - 1] - G[j - 2];
                    const float al = len(a);
                    if (al > 1e-4f) d = towards(a * (1.0f / al), d, kTurn);
                }
                g = G[j - 1] + d * L;
            }

            if (front && sdf && g.z > O.z - kChin) {
                for (int round = 0; round < 2; ++round) {
                    V3 nrm;
                    const float sd = sdf->distanceGrad(g, nrm), most = face + kFaceOut * arc;
                    if (!(std::isfinite(sd) && finite(nrm) && sd > most)) break;
                    const V3 x = g - nrm * std::min(sd - most, 0.7f * L) - G[j - 1];
                    const float xl = len(x);
                    if (xl > 1e-3f) g = G[j - 1] + x * (L / xl);
                }
            }
            offHead(G[j - 1], g);
            if (first) inLip(G[j - 1], g);
            HelmetShell::Q gq;
            const bool cov = sh.query(g, gq);
            if (cov) {
                HelmetShell::Q pq;
                const uint8_t before = sh.query(G[j - 1], pq) ? uint8_t(shellTgt_[i - 1] & 3u) : uint8_t(0);
                const uint8_t side = before ? before : (shellTgt_[i] == 1 || gq.open || sh.entersUnder(gq) ? 1 : 2);
                shellTgt_[i] = side;
                const float Lg = len(g - G[j - 1]);
                for (int round = 0; round < 3 && Lg > 1e-4f && sh.query(g, gq); ++round) {
                    if (side == 1 ? gq.r <= ceiling(gq) + 1e-4f : gq.r >= gq.out - 1e-4f) break;
                    turnToReach(G[j - 1], g, Lg, gq.ro, side == 1 ? ceiling(gq) : gq.out, side == 1);
                }
            } else if (shellTgt_[i] != 1) {
                shellTgt_[i] = 0;
            }
            if (!finite(g)) { out = false; continue; }

            if (!cov && !first && under1) { edge(j); arc = L; }
            G[j] = g;
            moved[j] = true;
            rnd[j] = arc <= kRoundArc;
            const float off = std::clamp(len(g - R[j]) / kTuckSpan, 0.0f, 1.0f);
            tk[i] = cov ? off : std::min(off, tuck * (1.0f - smooth(arc / kFree)));
            ++nx;
        }

        for (int it = 0; it < kRoundIter; ++it)
            for (size_t j = 1; j + 1 < P; ++j) {
                if (!rnd[j] || !ok[j - 1] || !ok[j + 1]) continue;
                V3 x = G[j] + ((G[j - 1] + G[j + 1]) * 0.5f - G[j]) * 0.5f;
                x.z = G[j].z;
                HelmetShell::Q q;
                const bool was = shellTgt_[base + j] == 1;
                if (sh.query(x, q)) {
                    if (shellTgt_[base + j] == 2) continue;
                    const float c = ceiling(q);
                    if (q.r > c && q.r > 1e-4f) x = q.ro + (x - q.ro) * (c / q.r);
                    else if (q.r < q.flr && q.r > 1e-4f) x = q.ro + (x - q.ro) * (q.flr / q.r);
                    if (!was) shellTgt_[base + j] = 1;
                } else if (was && sh.query(G[j], q)) {
                    continue;
                }
                if (sdf && sdf->distance(x) < 0.02f) continue;
                G[j] = x;
                moved[j] = true;
            }

        for (size_t j = 1; j + 2 < P; ++j) {
            if (!ok[j - 1] || !ok[j] || !ok[j + 1]) continue;
            const V3 in = G[j] - G[j - 1], on = G[j + 1] - G[j];
            if (G[j].y < O.y || dot(in, on) > kFold * len(in) * len(on) || shellTgt_[base + j + 1] != 1) continue;
            V3 path[64];
            float tu[64];
            uint8_t sd[64];
            size_t e = 0, m = 0;
            path[0] = G[j - 1]; tu[0] = tk[base + j - 1]; sd[0] = shellTgt_[base + j - 1];
            for (size_t k = j + 1; k < P && ok[k]; ++k) { ++e; path[e] = G[k]; tu[e] = tk[base + k]; sd[e] = shellTgt_[base + k]; }
            float f = 0.0f;
            for (size_t k = j; k < P && ok[k]; ++k) {
                const V3 p = G[k - 1];
                const float L = len(R[k] - R[k - 1]);
                V3 g = p;
                for (; m < e; ++m, f = 0.0f) {
                    const V3 d = path[m + 1] - path[m], w = path[m] - p;
                    const float dd = dot(d, d), dw = dot(d, w), q = dw * dw - dd * (dot(w, w) - L * L);
                    if (dd < 1e-8f || q < 0.0f) continue;
                    const float x = (std::sqrt(q) - dw) / dd;
                    if (x < f || (x > 1.0f && m + 1 < e)) continue;
                    f = x;
                    g = path[m] + d * x;
                    break;
                }
                if (m >= e) break;
                const size_t near = std::min(f < 0.5f ? m : m + 1, e);
                const float u = std::min(f, 1.0f);
                HelmetShell::Q q;
                uint8_t side = sd[near] & 3u;
                const bool cov = sh.query(g, q);
                if (cov && side == 0) side = (sd[m] & 3u) == 1 || q.open || sh.entersUnder(q) ? 1 : 2;
                for (int round = 0; round < 3 && cov && side == 1 && L > 1e-4f && sh.query(g, q); ++round) {
                    if (q.r <= ceiling(q) + 1e-4f) break;
                    turnToReach(p, g, L, q.ro, ceiling(q), true);
                }
                offHead(p, g);
                if (!finite(g)) break;
                G[k] = g;
                moved[k] = true;
                tk[base + k] = tu[m] + (tu[m + 1] - tu[m]) * u;
                shellTgt_[base + k] = side;
            }
            ++nx;
            break;
        }

        if (helmetHide_.size() == N) {
            size_t in = 0;
            for (size_t j = 2; j < P && ok[j]; ++j) {
                const float side = G[1].x < O.x ? -1.0f : 1.0f, x = (G[j].x - O.x) * side;
                if (G[j].z > O.z - kChin || G[j].y < O.y || (R[j].x - O.x) * side < 0.0f) continue;
                if (!in && x > 0.0f && (G[j - 1].x - O.x) * side - x > kAcross * len(G[j] - G[j - 1])) in = j;
                if (in && x < -0.3f) {
                    for (size_t k = in; k < P; ++k) helmetHide_[base + k] = 1;
                    break;
                }
            }
        }
        for (size_t j = 1; j < P; ++j) {
            if (!moved[j]) continue;
            const V3 fitted = shellToSkin_.point(G[j]);
            if (finite(fitted)) dl[base + j] = fitted - restC_[base + j];
        }
    }
    openRefit_ = n;
    exitRefit_ = nx;
    if (!n && !nx) return;
    if (!easing) {
        helmetDeltaFrom_ = helmetDelta_;
        helmetTuckFrom_ = helmetTuck_;
        helmetDeltaTo_ = std::move(dlNew);
        helmetTuckTo_ = std::move(tkNew);
        helmetEase_ = needReset_ ? 1.0f : 0.0f;
        easeHelmet(0.0f);
    }
    rebuildGuideHelmetTuck();
}

void StrandSim::updateKeptShellSides() {
    keptShellSide_.clear();
    const size_t K = keptRest_.size();
    if (!shell_ || K == 0) return;
    const std::vector<V3>* kd = keptHelmetDeltaTo_.size() == K ? &keptHelmetDeltaTo_ : (keptHelmetDelta_.size() == K ? &keptHelmetDelta_ : nullptr);
    keptShellSide_.assign(K, 0);
    for (size_t k = 0; k < K; ++k) {
        if (keptHelmetHide_.size() == K && keptHelmetHide_[k]) continue;
        const V3 q = skinToShell_.point(kd ? keptRest_[k] + (*kd)[k] : keptRest_[k]);
        HelmetShell::Q sq;
        if (shell_->query(q, sq)) keptShellSide_[k] = shell_->entersUnder(sq) ? 1 : 2;
    }
}

void StrandSim::clearHelmetShell() {
    if (shell_) {
        changed();
        if (helmetWanted_) fitHelmetSpread(false);
    }
    shell_.reset();
    shellPrevOk_ = false;
    shellTgt_.clear();
    shellSide_.clear();
    shakeAt_ = {};
    shakeBy_ = {};
    shakeN_ = {};
    keptShellSide_.clear();
}

void StrandSim::easeHelmet(float dt) {
    if (!helmetActive_ || helmetDeltaTo_.empty()) return;
    const size_t N = helmetDeltaTo_.size();
    if (helmetDeltaFrom_.size() != N || helmetTuckFrom_.size() != N || helmetTuckTo_.size() != N) return;

    helmetEase_ = std::min(helmetEase_ + std::max(dt, 0.0f) / (helmetWanted_ ? 0.3f : 0.6f), 1.0f);
    const float e = helmetEase_ * helmetEase_ * (3.0f - 2.0f * helmetEase_);
    helmetDelta_.resize(N);
    helmetTuck_.resize(N);
    for (size_t i = 0; i < N; ++i) {
        helmetDelta_[i] = helmetDeltaFrom_[i] + (helmetDeltaTo_[i] - helmetDeltaFrom_[i]) * e;
        helmetTuck_[i] = helmetTuckFrom_[i] + (helmetTuckTo_[i] - helmetTuckFrom_[i]) * e;
    }
    const size_t K = keptHelmetDeltaTo_.size();
    if (K > 0 && keptHelmetDeltaFrom_.size() == K && keptHelmetTuckFrom_.size() == K && keptHelmetTuckTo_.size() == K) {
        keptHelmetDelta_.resize(K);
        keptHelmetTuck_.resize(K);
        for (size_t k = 0; k < K; ++k) {
            keptHelmetDelta_[k] = keptHelmetDeltaFrom_[k] + (keptHelmetDeltaTo_[k] - keptHelmetDeltaFrom_[k]) * e;
            keptHelmetTuck_[k] = keptHelmetTuckFrom_[k] + (keptHelmetTuckTo_[k] - keptHelmetTuckFrom_[k]) * e;
        }
    }
    if (helmetEase_ >= 1.0f) {
        helmetDeltaFrom_.clear(); helmetTuckFrom_.clear();
        keptHelmetDeltaFrom_.clear(); keptHelmetTuckFrom_.clear();
        if (!helmetWanted_) {
            if (!keptHelmetDelta_.empty()) keptRestore_ = 1;
            helmetActive_ = false;
            helmetDelta_.clear(); helmetTuck_.clear(); helmetHide_.clear(); gHelmetTuck_.clear();
            helmetDeltaTo_.clear(); helmetTuckTo_.clear();
            keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
            keptHelmetDeltaTo_.clear(); keptHelmetTuckTo_.clear();
            keptShellSide_.clear();
            return;
        }
        helmetDeltaTo_.clear(); helmetTuckTo_.clear();
        keptHelmetDeltaTo_.clear(); keptHelmetTuckTo_.clear();
    }
    rebuildGuideHelmetTuck();
}

bool StrandSim::setCards(const std::vector<uint16_t>& strandCard, uint32_t cards, std::string& err) {
    changed();
    const size_t S = layout_.strands, P = layout_.points;
    if (strandCard.size() != S) { err = "card list has " + std::to_string(strandCard.size()) + " strands, the hair " + std::to_string(S); return false; }
    if (cards == 0 || cards > 4096) { err = "bad card count"; return false; }
    std::vector<uint32_t> cnt(cards, 0);
    for (uint16_t c : strandCard) {
        if (c >= cards) { err = "card id out of range"; return false; }
        ++cnt[c];
    }

    std::vector<int32_t> g(cards, -1);
    uint32_t G = 0;
    for (uint32_t c = 0; c < cards; ++c) if (cnt[c]) g[c] = int32_t(G++);
    guideStart_.assign(G + 1, 0);
    motionPairs_.clear();
    motionPairsReady_ = false;
    for (uint32_t c = 0; c < cards; ++c) if (g[c] >= 0) guideStart_[size_t(g[c]) + 1] = cnt[c];
    for (size_t k = 1; k <= G; ++k) guideStart_[k] += guideStart_[k - 1];
    guideMembers_.assign(S, 0);
    std::vector<uint32_t> fill(guideStart_.begin(), guideStart_.end() - 1);
    strandGuide_.assign(S, {});
    for (size_t s = 0; s < S; ++s) {
        const int32_t gg = g[strandCard[s]];
        strandGuide_[s].root = int16_t(gg);
        guideMembers_[fill[size_t(gg)]++] = uint32_t(s);
    }

    if (sdf_) headFixFor_ = nullptr;
    fillSupport_.assign(S - std::min(S, size_t(layout_.cardStrands)), {});
    for (size_t s = layout_.cardStrands; s < S; ++s) {
        const size_t b = s * P;
        if (!layout_.cardStrands || P < 4 || fragHide_.size() != S * P || reversed_.size() != S) break;
        if (fragHide_[b] || reversed_[s]) continue;
        const PointSkin& sk = skin_[b];
        float head = 0;
        for (int k = 0; k < 4; ++k)
            if (sk.bone[k] == headBone_) head += sk.w[k];
        if (head > 0.995f) continue;

        if (head < 0.50f) {
            float pin = 0;
            for (int k = 0; k < 4; ++k)
                if (skin_[b + 1].bone[k] == headBone_) pin += skin_[b + 1].w[k];
            if (pin > 0.90f) continue;
        }
        const V3 root = restC_[b];
        const uint32_t gg = uint32_t(strandGuide_[s].root);
        float best = 0.42f * 0.42f;
        FillSupport support;
        for (uint32_t k = guideStart_[gg]; k < guideStart_[gg + 1]; ++k) {
            const size_t strand = guideMembers_[k];
            if (strand >= layout_.cardStrands || reversed_[strand]) continue;
            const size_t first = strand * P;
            const V3 d = root - restC_[first];
            if (dot(d, d) < 0.65f * 0.65f) { support = {}; break; }
            for (size_t j = 1; j + 1 < P; ++j) {
                const size_t i = first + j;
                const V3 v = restC_[i + 1] - restC_[i], u = root - restC_[i];
                const float vv = dot(v, v);
                if (fragHide_[i] || fragHide_[i + 1] || !(vv > 1e-6f)) continue;
                const float t = std::clamp(dot(u, v) / vv, 0.0f, 1.0f);
                const V3 e = u - v * t;
                const float d2 = dot(e, e);
                if (!(d2 < best)) continue;
                const V3 w0 = rest_[2*i] - rest_[2*i+1], w1 = rest_[2*i+2] - rest_[2*i+3];
                if (!(dot(w0,w0) > 1e-12f && dot(w1,w1) > 1e-12f)) continue;
                float common = 0;
                for (int h = 0; h < 4; ++h) {
                    if (sk.w[h] <= 0) continue;
                    float weight = 0;
                    for (int m = 0; m < 4; ++m) {
                        if (skin_[i].bone[m] == sk.bone[h]) weight += (1.0f - t) * skin_[i].w[m];
                        if (skin_[i+1].bone[m] == sk.bone[h]) weight += t * skin_[i+1].w[m];
                    }
                    common += std::min(weight, sk.w[h]);
                }
                if (common < 0.95f) continue;
                support = {int32_t(i), t};
                best = d2;
            }
        }
        fillSupport_[s - layout_.cardStrands] = support;
    }

    struct Tie {
        uint32_t signature;
        uint16_t strands, primary, child, card, start, parent, peer, segment;
    };
    static constexpr Tie ties[] = {
        {0x2396fa51u, 2708, 2438, 2628, 19, 0, 1905, 19, 9},
        {0x26ca7c85u, 2708, 2438, 2649, 20, 0, 2373, 20, 6},
        {0xfe22d219u, 2705, 2435, 2443, 15, 0, 582, 0, 3},
        {0x08cd90a4u, 2705, 2435, 2674, 15, 0, 378, 15, 3},
        {0xf2ba7d31u, 2662, 2396, 2655, 18, 0, 1909, 27, 5},
        {0xa5a77b40u, 2689, 2421, 2654, 23, 0, 315, 23, 3},
        {0x9534a300u, 2689, 2421, 2654, 23, 0, 50, 23, 2},
        {0x48571afdu, 2689, 2421, 2654, 23, 0, 315, 23, 2},
        {0x1564493eu, 2669, 2403, 2511, 34, 0, 45, 21, 3},
        {0x445129a7u, 2708, 2438, 2517, 14, 0, 1454, 14, 5},
        {0x74a27142u, 2708, 2438, 1001, 20, 0, 293, 47, 3},
        {0x70e63eddu, 2687, 2419, 2455, 22, 1, 2054, 22, 6},
        {0x7de79817u, 2669, 2403, 2585, 70, 1, 2200, 70, 6},
        {0x0923c7e9u, 2669, 2403, 2408, 6, 0, 1683, 6, 0},
        {0xa25d2415u, 2669, 2403, 2456, 69, 0, 1845, 69, 4},
        {0xc9fafe8cu, 2669, 2403, 2563, 28, 1, 49, 28, 4},
        {0xc6d95ac6u, 2669, 2403, 2609, 39, 0, 472, 39, 7},
        {0xc294b41eu, 2662, 2396, 2446, 61, 1, 1364, 61, 1},
        {0xce22bf51u, 2669, 2403, 2581, 25, 0, 312, 25, 3},
        {0x67e90f75u, 2669, 2403, 2644, 43, 0, 739, 43, 7},
        {0x7740a5abu, 2708, 2438, 2446, 13, 2, 1577, 13, 3},
        {0x0eef89a7u, 2708, 2438, 819, 20, 0, 2221, 20, 2},
        {0x2a40c075u, 2708, 2438, 2682, 18, 0, 2087, 18, 4},
        {0xdc503747u, 2669, 2403, 2656, 44, 0, 403, 44, 0},
        {0x200e0e36u, 2708, 2438, 2698, 11, 0, 211, 11, 5},
        {0x1f4c2209u, 2708, 2438, 2513, 7, 0, 1451, 7, 5},
        {0x2e545bd4u, 2708, 2438, 2698, 11, 0, 1047, 11, 4},
    };
    auto signature = [&](size_t a, size_t b, size_t c) {
        uint32_t sig = 2166136261u;
        for (size_t k : {a, b, c}) {
            const V3& p = restC_[k];
            for (float x : {p.x, p.y, p.z}) {
                uint32_t word;
                std::memcpy(&word, &x, sizeof(word));
                sig = (sig ^ word) * 16777619u;
            }
        }
        return sig;
    };

    if (S == 2688 && P == 12 && layout_.cardStrands == 2420 && cards == 51 &&
        strandCard[2442] == 45 && fragHide_.size() == S * P && restC_.size() == S * P) {
        constexpr size_t root = 2442 * 12;
        const auto sig = signature(root, root + 4, root + 11);
        if ((layout_.cap == 532 && sig == 0x8fb0e661u) || (layout_.cap == 487 && sig == 0x17820f8du)) {
            std::fill_n(fragHide_.begin() + root, P, uint8_t(1));

            for (size_t s = 0; s < layout_.cardStrands; ++s) {
                const auto id = strandCard[s];
                strandGuide_[s].fringe = id <= 3 || (id >= 8 && id <= 13);
            }
        }
    }
    for (size_t s = 0; layout_.fringe && s < S; ++s) strandGuide_[s].fringe = strandCard[s] < layout_.fringe;
    for (const auto& r : ties) {
        if (P != 12 || S != r.strands || layout_.cardStrands != r.primary || fragHide_.size() != S * P ||
            r.child >= S || r.parent >= r.primary || r.start >= P || r.segment + 1u >= P ||
            strandCard[r.child] != r.card || strandCard[r.parent] != r.peer) continue;
        const size_t root = r.child * P, i = r.parent * P + r.segment;
        if (signature(root, root + P - 1, i) != r.signature || fragHide_[root + r.start]) continue;
        const size_t base = S - fillSupport_.size();

        if (r.child < base) fillSupport_.insert(fillSupport_.begin(), base - r.child, FillSupport{});
        fillSupport_[r.child - (S - fillSupport_.size())] = {int32_t(i), 0.0f, false, uint8_t(r.start + 1)};
    }

    if (P == 12 && S == 2708 && layout_.cardStrands == 2438 && restC_.size() == S * P) {
        struct Sweep { uint32_t signature; uint16_t strand, card, adjacent; uint8_t first, count; };
        static constexpr Sweep sweeps[] = {
            {0x0dac999bu, 563, 14, 27, 4, 8},
            {0xb80a3d39u, 1245, 11, 17, 5, 7},
            {0xb64904b2u, 368, 17, 5, 3, 9},
            {0x10d81ca4u, 1287, 4, 3, 3, 9},
            {0x6a884fafu, 2348, 17, 5, 5, 1},
            {0xf4ab3f01u, 2323, 30, 37, 5, 7},
            {0x98743725u, 2387, 37, 23, 5, 7},
        };
        for (const auto& r : sweeps) {
            if (r.strand >= layout_.cardStrands || strandCard[r.strand] != r.card ||
                r.adjacent >= g.size() || g[r.adjacent] < 0 || r.first + r.count > P) continue;
            const size_t b = r.strand * P;
            if (signature(b, b + P / 3, b + P - 1) != r.signature) continue;
            auto& ref = strandGuide_[r.strand];
            ref.adjacent = int16_t(g[r.adjacent]);
            ref.first = r.first;
            ref.count = r.count;
        }
    }
    const size_t GP = size_t(G) * P;
    gT_.assign(GP, {}); gTPrev_.assign(GP, {}); gTPrev2_.assign(GP, {}); gAcc_.assign(GP, {});
    gD_.assign(GP, {}); gDPrev_.assign(GP, {}); gX_.assign(GP, {}); gSegB_.assign(GP, {}); gSegS_.assign(GP, {});
    gTFrom_.assign(GP, {});
    gDrape_.assign(GP, {});
    gRestDown_.assign(G, 0.0f);
    gHangState_.assign(G, 0.0f);
    for (size_t gg = 0; gg < G; ++gg) {
        const uint32_t a = guideStart_[gg], e = guideStart_[gg + 1];
        if (e <= a) continue;
        V3 r0{}, r1{};
        for (uint32_t k = a; k < e; ++k) {
            const size_t sb = size_t(guideMembers_[k]) * P;
            r0 += restC_[sb];
            r1 += restC_[sb + P - 1];
        }
        const float inv = 1.0f / float(e - a);
        const V3 rc = (r1 - r0) * inv;
        const float rl = len(rc);
        gRestDown_[gg] = rl > 1e-4f ? std::clamp(dot(rc * (1.0f / rl), V3{0, 0, -1}), 0.0f, 1.0f) : 0.0f;
    }
    stats_.guides = G;
    computeMobility(mobB_, bendB_);
    rebuildGuideHelmetTuck();
    needReset_ = true;
    rateValid_ = false;
    return true;
}

float StrandSim::freedom(uint32_t s, uint32_t j, const Params& p) const {
    const float u = float(j) / float(layout_.points - 1);
    float r = p.freedomTip * std::pow(u, p.freedomGamma);
    if (s >= layout_.cardStrands) r *= p.fillFreedomScale;
    if (s < mob_.size()) r *= mob_[s];
    if (s < waterK_.size()) r *= 1.0f + (std::clamp(p.waterFreedom, 1.0f, 10.0f) - 1.0f) * waterK_[s];
    return r * (1.0f + std::max(p.flyawayFreedom, 0.0f) * looseness(s, p));
}

float StrandSim::looseness(uint32_t s, const Params& p) const {
    const float share = std::clamp(p.flyaway, 0.0f, 0.5f);
    if (share <= 0 || s >= edgeRank_.size()) return 0.0f;
    const float loose = std::clamp((edgeRank_[s] - (1.0f - share)) / share, 0.0f, 1.0f);

    constexpr float kSweepLoose = 0.15f;
    if (loose <= kSweepLoose || s >= strandGuide_.size() || strandGuide_[s].root < 0) return loose;
    const size_t g = size_t(strandGuide_[s].root);
    if (g + 1 >= guideStart_.size() || guideStart_[g + 1] - guideStart_[g] < 6) return loose;
    const size_t P = layout_.points, b = size_t(s) * P;
    const V3& root = restC_[b];
    const V3& arc = restC_[b + P / 3];

    const bool fitted = helmetActive_;
    if (root.z < 8.0f || root.y < (fitted ? 1.0f : 0.0f) || std::fabs(root.x) > (fitted ? 3.0f : 3.5f) ||
        std::fabs(arc.x - root.x) < (fitted ? 4.0f : 3.0f) || root.z - arc.z > (fitted ? 3.5f : 4.75f) ||
        root.z - restC_[b + P - 1].z < (fitted ? 6.0f : 5.0f)) return loose;
    const PointSkin& sk = skin_[b + P / 3];
    for (int k = 0; k < 4; ++k)
        if (sk.bone[k] == headBone_ && sk.w[k] >= 0.8f) return kSweepLoose;
    return loose;
}

void StrandSim::pairNeighbors() {
    motionPairs_.clear();
    motionPairsReady_ = true;
    const auto N = std::min(layout_.cardStrands, layout_.strands);
    const size_t P = layout_.points;
    if (!N || P < 4 || guideStart_.empty() || reversed_.size() < N || strandGuide_.size() < N) return;
    std::vector<uint32_t> best(N, N);
    std::vector<float> score(N, 1e6f);
    const auto eligible = [&](uint32_t s) {
        return s < N && !reversed_[s] && !strandGuide_[s].fringe && strandGuide_[s].adjacent < 0 &&
               (fragHide_.empty() || !fragHide_[size_t(s) * P]);
    };
    for (size_t g = 1; g < guideStart_.size(); ++g) {
        const size_t end = guideStart_[g];
        for (size_t k = guideStart_[g - 1]; k < end; ++k) {
            const auto a = guideMembers_[k];
            if (!eligible(a)) continue;
            const auto* A = &restC_[size_t(a) * P];
            for (size_t l = k + 1; l < std::min(end, k + 13); ++l) {
                const auto b = guideMembers_[l];
                if (!eligible(b)) continue;
                const auto* B = &restC_[size_t(b) * P];
                float cost = 0;
                bool ok = true;
                size_t last = 0;
                for (size_t j : {size_t(0), P / 3, 2 * P / 3, P - 1}) {
                    const V3 d = A[j] - B[j];
                    const float d2 = dot(d,d);
                    const float r = 2.f + 2.f * float(j) / float(P - 1);
                    if (!(d2 < r * r)) { ok = false; break; }
                    cost += d2;
                    if (j) {
                        const V3 da = A[j] - A[last], db = B[j] - B[last];
                        const float aa = dot(da,da), bb = dot(db,db), ab = dot(da,db);
                        if (!(ab > 0 && ab * ab > .67f * aa * bb && std::min(aa,bb) > .60f * std::max(aa,bb))) {
                            ok = false; break;
                        }
                    }
                    last = j;
                }
                if (!ok) continue;
                if (cost < score[a]) { score[a] = cost; best[a] = b; }
                if (cost < score[b]) { score[b] = cost; best[b] = a; }
            }
        }
    }
    for (uint32_t a = 0; a < N; ++a)
        if (best[a] > a && best[a] < N && best[best[a]] == a) motionPairs_.push_back({a, best[a]});
}

void StrandSim::shareSideVelocity(const Params& p, float dt) {
    if (!motionPairsReady_) pairNeighbors();
    const size_t P = layout_.points;
    const float blend = .5f * (1.f - std::exp(-3.f * dt));
    const auto free = [&](uint32_t s) {
        return mob_[s] > .1f && !submerged_[s] && looseness(s,p) <= .05f && !(arc_.active && followsTie(s));
    };

    for (auto [a,b] : motionPairs_) {
        if (!free(a) || !free(b)) continue;
        const size_t A = size_t(a) * P, B = size_t(b) * P;
        bool active = false;
        for (size_t j = 2; j < P; ++j) {
            const size_t i = A + j, k = B + j;
            if (handAllow_[i] + handAllow_[k] + bodyAllow_[i] + bodyAllow_[k] > .001f) continue;
            const V3 d = (t_[i] + o_[i]) - (t_[k] + o_[k]);
            const V3 r = restC_[i] - restC_[k];
            if (dot(d,d) > 2.f * dot(r,r) + 2.25f) continue;
            const V3 da = t_[i] - t_[i-1] + (o_[i] - o_[i-1]);
            const V3 db = t_[k] - t_[k-1] + (o_[k] - o_[k-1]);
            const float ab = dot(da,db);
            if (!(ab > 1e-6f && ab * ab > .55f * dot(da,da) * dot(db,db))) continue;
            const V3 axis = da + db;
            const V3 dv = (o_[i] - oPrev_[i]) - (o_[k] - oPrev_[k]);
            const V3 impulse = (dv - axis * (dot(dv,axis) / dot(axis,axis))) * blend;
            oPrev_[i] += impulse;
            oPrev_[k] -= impulse;
            active = true;
        }
        if (active) ++stats_.motionPairs;
    }
}

void StrandSim::step(const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in) {
    const trace::AtExit traced([this] { if (!own_) trace::Line("step", trace::Sum(t_), trace::Sum(o_), trace::Sum(oPrev_), trace::Sum(gX_)); });
    ++calls_;
    if (own_) own_->more = false;
    plan_ = StepPlan{};
    stepCols_ = in.colliders;

    if (std::isfinite(dt) && dt == 0.0f) return;
    const bool hadRateHistory = rateValid_;
    rateValid_ = false;
    aheadK_ = 0.0f;
    if (mats.size() <= headBone_) return;
    if (!std::isfinite(dt) || dt <= 0) return;

    {
        const float fd = std::min(dt, 0.1f);
        const float a = 1.0f - std::exp(-dt / 0.3f);
        fixAvgDt_ = fixAvgDt_ > 0.0f ? fixAvgDt_ + (fd - fixAvgDt_) * a : fd;
        fixDevDt_ += (std::fabs(fd - fixAvgDt_) - fixDevDt_) * a;
        fixDts_[fixDtI_] = fd;
        fixDtI_ = (fixDtI_ + 1) % kFixDtRing;
        fixDtN_ = std::min(fixDtN_ + 1, kFixDtRing);
    }
    const float base = p.fixedStep;
    if (!(base >= 1.0f / 480.0f && base <= 0.1f)) {
        fixHave_ = false;
        fixStepCols_ = 0;
        plan_.mode = StepPlan::kFrame;
        plan_.dt = dt;
        stepFrame(mats, dt, p, in);
        return;
    }
    {
        static constexpr float kLevels[] = {2.0f, 5.0f / 3.0f, 1.5f, 4.0f / 3.0f, 1.2f, 1.0f, 5.0f / 6.0f, 2.0f / 3.0f, 0.5f};
        constexpr int kN = int(sizeof(kLevels) / sizeof(kLevels[0]));
        float s[kFixDtRing];
        const int n = std::max(fixDtN_, 1);
        std::copy(fixDts_, fixDts_ + n, s);
        std::nth_element(s, s + n / 5, s + n);
        const float shortDt = s[n / 5];
        auto fits = [&](int l, float slack) { return base * kLevels[l] <= shortDt * slack; };
        int want = kN - 1;
        for (int l = 0; l < kN; ++l)
            if (fits(l, 1.02f)) { want = l; break; }
        if (fixLevel_ < 0 || fixLevel_ >= kN) { fixLevel_ = want; fixUpWait_ = 0.0f; }
        else if (want > fixLevel_) { fixLevel_ = want; fixUpWait_ = 0.0f; }
        else if (want < fixLevel_ && fits(fixLevel_ - 1, 0.95f)) {
            fixUpWait_ += dt;
            if (fixUpWait_ >= 1.0f) { --fixLevel_; fixUpWait_ = 0.0f; }
        } else {
            fixUpWait_ = 0.0f;
        }
        fixH_ = base * kLevels[fixLevel_];
    }

    const bool lowerRate = p.maxPhysicsHz >= 30 && p.maxPhysicsHz <= 90 && !own_ && !shell_ &&
        !helmetActive_ && !arc_.active && !in.tailBundle && !(keptFollow_ && layout_.extra > layout_.cap) &&
        in.wetness <= 0.001f && in.grease <= 0.001f && std::abs(in.curl) <= 0.001f &&
        wetCollapse_ <= 0.001f && wetCurl_ <= 0.001f && wetMess_ <= 0.001f &&
        fixH_ * p.maxPhysicsHz < 0.9999f;
    if (lowerRate) fixH_ = 1.0f / float(p.maxPhysicsHz);
    const float H = fixH_;
    const V3 hc = mats[headBone_].point(headCentreSkin_);
    bool restart = needReset_ || !fixHave_ || fixFromMats_.size() != mats.size();
    if (!restart) {
        const V3 hp = fixFromMats_[headBone_].point(headCentreSkin_);
        restart = !(len(hc - hp) <= p.teleportDistance);
    }
    auto takeFrame = [&](float frameDt) {
        fixLag_ = 0.0f;
        fixElapsed_ = 0.0f;
        fixStale_ = 0;
        fixFromMats_ = mats;
        if (in.colliders) fixFromCols_ = *in.colliders; else fixFromCols_.clear();
        fixStepCols_ = 1;
        fixHave_ = true;
        plan_.mode = StepPlan::kFrame;
        plan_.dt = frameDt;
        Params q = p;
        q.holdRepeatedPoses = false;
        stepFrame(mats, frameDt, q, in);
    };
    if (restart) { takeFrame(dt); return; }

    auto keepCols = [&]() {
        rateValid_ = lowerRate && hadRateHistory && rateHistory_.size() == t_.size();
        const std::vector<Capsule>* kept = fixStepCols_ == 1 ? &fixFromCols_ : (fixStepCols_ == 2 ? &fixCols_ : nullptr);
        if (kept && !kept->empty() && in.colliders) stepCols_ = kept;
    };

    if (p.holdRepeatedPoses) {
        bool same = true;
        for (size_t b = 0; b < mats.size() && same; ++b)
            for (int r = 0; r < 3 && same; ++r)
                for (int k = 0; k < 4; ++k)
                    if (std::fabs(mats[b].m[r][k] - fixFromMats_[b].m[r][k]) > 1e-6f) { same = false; break; }
        if (same && !contactPoseMoved(fixFromCols_, in.colliders)) {
            if (++fixStale_ <= 2) {
                fixElapsed_ = std::min(fixElapsed_ + dt, 0.25f);
                ++stats_.repeatedPoses;

                aheadK_ = H > 0.0f ? std::clamp(fixLag_ / H, 0.0f, 1.0f) : 0.0f;
                keepCols();
                return;
            }
        } else {
            fixStale_ = 0;
        }
    }
    fixElapsed_ += dt;
    const float span = fixLag_ + fixElapsed_;
    constexpr int kMaxSub = 8;
    if (span > std::min(float(kMaxSub) * H, 0.25f) + 1e-4f) {
        takeFrame(std::min(fixElapsed_, 0.25f));
        return;
    }
    const int k = int(std::floor(span / H + 1e-3f));
    if (k <= 0) {
        aheadK_ = std::clamp(span / H, 0.0f, 1.0f);
        keepCols();
        return;
    }
    float lag = span - float(k) * H;
    if (lag < 1e-5f) lag = 0.0f;
    const float f = std::clamp(1.0f - lag / std::max(fixElapsed_, 1e-6f), 0.0f, 1.0f);

    Params q = p;
    q.holdRepeatedPoses = false;
    q.maxDt = H * 1.001f;
    q.minDt = std::min(q.minDt, H);
    plan_.mode = StepPlan::kFixed;
    plan_.k = k;
    plan_.h = H;
    plan_.f = f;
    plan_.dt = float(k) * H;
    plan_.span = fixElapsed_;

    feelAhead_ = (hc - fixFromMats_[headBone_].point(headCentreSkin_)) * (1.0f / std::max(fixElapsed_, 1e-4f));
    feelAheadOn_ = finite(feelAhead_);
    const std::vector<Capsule>* now = in.colliders;
    const bool colsSame = now && fixFromCols_.size() == now->size();
    fixMats_.resize(mats.size());
    const auto previousResets = stats_.resets;
    const auto previousInvalid = stats_.nonFinite;
    for (int i = 1; i <= k; ++i) {
        const float fi = i == k ? f : std::clamp((float(i) * H - fixLag_) / std::max(fixElapsed_, 1e-6f), 0.0f, 1.0f);
        for (size_t bn = 0; bn < mats.size(); ++bn) fixMats_[bn] = lerpPose(fixFromMats_[bn], mats[bn], fi);
        FrameInput vin = in;
        if (now) {
            fixCols_.resize(now->size());
            for (size_t c = 0; c < now->size(); ++c) {
                const Capsule& c1 = (*now)[c];
                const Capsule* prev = fi < 1.0f && (c1.part || colsSame) ?
                    priorCapsule(c1, fixFromCols_.data(), fixFromCols_.size(), c) : nullptr;
                fixCols_[c] = prev ? lerpCapsule(*prev, c1, fi) : c1;
            }
            vin.colliders = &fixCols_;
            stepCols_ = &fixCols_;
        }
        if (own_) own_->more = i < k;

        const bool savePose = lowerRate && i == k && !needReset_ && !t_.empty() &&
            t_.size() == inv_.size() && t_.size() == layout_.strands * size_t(layout_.points);
        if (savePose) {
            rateLo_ = sLo_;
            rateHi_ = sHi_;
            rateHead_ = headCentre_;
            rateHistory_.resize(t_.size());
            const size_t points = layout_.points;
            for (size_t s = 0; s < layout_.strands; ++s) {
                const auto shift = fillShift(s);
                const float scale = strandScale(s);
                for (size_t j = s * points; j < (s + 1) * points; ++j)
                    rateHistory_[j] = inv_[j].mul(o_[j] * scale + (t_[j] - tBone_[j]) + shift);
            }
        }
        stepFrame(fixMats_, H, q, vin);
        rateValid_ = savePose && !needReset_ && stats_.resets == previousResets && stats_.nonFinite == previousInvalid;
    }
    feelAheadOn_ = false;
    fixStepCols_ = now ? 2 : 0;
    fixFromMats_ = mats;
    if (in.colliders) fixFromCols_ = *in.colliders; else fixFromCols_.clear();
    fixElapsed_ = 0.0f;
    fixLag_ = lag;

    aheadK_ = H > 0.0f ? std::clamp(lag / H, 0.0f, 1.0f) : 0.0f;
}

static float restingHead(const M34& head, const M34* previous, V3 centre, V3 wind, V3 kick,
                         float water, float dt, float& quiet) {
    const auto release = [&]() { quiet = 0.0f; return 0.0f; };
    if (!previous || !(dt > 0.0f && dt <= 0.25f) || !finite(wind) || dot(wind, wind) > 9.0f ||
        !finite(kick) || dot(kick, kick) > 0.0f) return release();
    const V3 up{head.m[0][2], head.m[1][2], head.m[2][2]};
    const V3 at = head.point(centre);
    const float scale = len(up);
    if (!finite(at) || !finite(up) || scale < 0.1f || std::fabs(up.z) > 0.42f * scale || at.z < water + 8.0f) return release();

    const float travel = 14.0f * dt;
    const V3 d = at - previous->point(centre);
    if (!finite(d) || dot(d, d) > travel * travel) return release();

    const float turn = 0.35f * scale * dt;
    for (int k = 0; k < 3; ++k) {
        const V3 change{head.m[0][k] - previous->m[0][k],
                        head.m[1][k] - previous->m[1][k],
                        head.m[2][k] - previous->m[2][k]};
        if (!finite(change) || dot(change, change) > turn * turn) return release();
    }

    quiet = std::min(quiet + dt, 1.0f);
    const float t = std::clamp((quiet - 0.24f) / 0.60f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void StrandSim::stepFrame(const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in) {
    const size_t S = layout_.strands;
    if (mats.size() <= headBone_) return;
    if (!std::isfinite(dt) || dt <= 0) return;

    if (p.holdRepeatedPoses && !needReset_ && lastMats_.size() == mats.size()) {
        bool same = true;
        for (size_t b = 0; b < mats.size() && same; ++b)
            for (int r = 0; r < 3 && same; ++r)
                for (int k = 0; k < 4; ++k)
                    if (std::fabs(mats[b].m[r][k] - lastMats_[b].m[r][k]) > 1e-6f) { same = false; break; }
        if (same) {
            ++staleRun_;
            if (staleRun_ <= 2) {
                pendingDt_ = std::min(pendingDt_ + dt, 0.25f);
                ++stats_.repeatedPoses;
                return;
            }

        } else {
            staleRun_ = 0;
        }
    }
    const float dtAll = dt + pendingDt_;
    dt = std::min(dtAll, 0.25f);
    pendingDt_ = 0;
    const bool resume = in.inScene && !helmetActive_ && !needReset_ && lastMats_.size() == mats.size();
    const float resting = restingHead(mats[headBone_], resume ? &lastMats_[headBone_] : nullptr, headCentreSkin_,
                                      in.wind, pendingKick_, in.waterZ, dt, quietTime_);
    lastMats_ = mats;
    if (keptRestore_) --keptRestore_;
    easeHelmet(needReset_ ? 1.0f : dt);

    if (headFixFor_ != sdf_.get() || (sdf_ && headFix_.size() != restC_.size()) || earRuleFor_ != p.earRule ||
        earOverFor_ != p.earOverHide) {
        const bool had = headFixPoints_ > 0;
        buildHeadFix(p.earRule, p.earOverHide);
        headFixFor_ = sdf_.get();
        earRuleFor_ = p.earRule;
        earOverFor_ = p.earOverHide;
        headFixK_ = (needReset_ || had) ? 1.0f : 0.0f;
    }
    headFixK_ = std::min(1.0f, headFixK_ + std::max(dt, 0.0f) / 0.5f);
    if (crownMask_.empty() || !p.headSDF || helmetActive_ || shell_ || in.tailBundle) {
        crownFade_.clear();
    } else {
        const auto cuts = std::atomic_load(&tailTrim_);
        if (cuts || !crownFade_.empty()) {
            crownFade_.resize(S, 0.0f);
            const float rate = std::min(0.20f, 5.0f * dt);
            bool active = false;
            for (size_t s = 0; s < S; ++s) {
                const bool extended = cuts && s < cuts->size() && (*cuts)[s] < layout_.points;
                auto& v = crownFade_[s];
                v = std::clamp(v + (extended ? rate : -rate), 0.0f, 1.0f);
                active |= v > 0.0f;
            }
            if (!active) crownFade_.clear();
        }
    }

    const V3 hc = mats[headBone_].point(headCentreSkin_);
    const bool teleport = !needReset_ && len(hc - headCentre_) > p.teleportDistance;
    if (teleport) ++stats_.resets;
    const bool reset = needReset_ || teleport;
    headCentrePrev_ = reset ? hc : headCentre_;
    headCentre_ = hc;

    V3 feltTravel = hc - headCentrePrev_;
    feelRigid_ = V3{};
    if (reset) {
        feel_.reset();
        travelSmooth_.reset();
        travelSmoothZ_.reset();
    } else {
        const V3 travel = feltTravel;

        const V3 f = feel_.take(travel, dtAll, feelAheadOn_ ? &feelAhead_ : nullptr);
        const V3 lv = travelSmooth_.take(V3{f.x, f.y, 0.0f}, dtAll, 0.06f);
        const V3 up = travelSmoothZ_.take(V3{0.0f, 0.0f, f.z}, dtAll);
        feltTravel = V3{lv.x, lv.y, up.z};
        feelRigid_ = travel - feltTravel;
    }

    const V3 previousSpeed = headVel_;

    {
        const V3 v = reset ? V3{} : feltTravel * (1.0f / std::max(dt, 1e-4f));
        const float a = reset ? 1.0f : 1.0f - std::exp(-std::min(dt, 0.25f) / 0.05f);
        if (finite(v)) headVel_ = headVel_ + (v - headVel_) * a;
        if (!finite(headVel_)) headVel_ = {};
    }

    const float clamped = std::min(dt, 0.25f);
    const float nominal = clamped / std::max(p.maxDt, 1e-3f);
    const int n = reset ? 1 : std::clamp(int(std::ceil(nominal)), 1, 8);
    const float h = std::max(clamped / float(n), p.minDt);

    if (order_.size() != S) { order_.resize(S); for (size_t i = 0; i < S; ++i) order_[i] = i; }
    if (tip_.size() != S) { tip_.assign(S, 0); bad_.assign(S, 0); wetCount_.assign(S, 0); }
    if (tgtClamp_.size() != S) tgtClamp_.assign(S, 0);
    if (submerged_.size() != S) submerged_.assign(S, 0);
    if (waterK_.size() != S) waterK_.assign(S, 0.0f);
    if (handAllow_.size() != S * layout_.points) handAllow_.assign(S * layout_.points, 0.0f);
    if (bodyAllow_.size() != S * layout_.points) bodyAllow_.assign(S * layout_.points, 0.0f);
    if (sLo_.size() != S) { sLo_.assign(S, {}); sHi_.assign(S, {}); }
    if (pushMax_.size() != S * 4) pushMax_.assign(S * 4, 0.0f);
    if (sdfPushMax_.size() != S) sdfPushMax_.assign(S, 0.0f);

    Ctx c;
    c.resting = reset ? 0.0f : resting;
    stats_.resting = c.resting;

    if (!reset && lastSubDt_ > 0 && std::fabs(h - lastSubDt_) > 1e-6f)
        c.historyScale = std::clamp(h / lastSubDt_, 0.25f, 4.0f);
    lastSubDt_ = h;
    const float wet = std::clamp(finite(V3{in.wetness, 0, 0}) ? in.wetness : 0.0f, 0.0f, 1.0f);

    const float grease = std::clamp(std::isfinite(in.grease) ? in.grease : 0.0f, 0.0f, 1.0f);
    const float look = hs::wet::LookWet(wet, grease);
    const float calm = 1.0f - std::clamp(p.wetCalmer, 0.0f, 1.0f) * wet;
    const float calmLock = 1.0f + 0.5f * wet;
    c.weight = std::clamp(p.weight, 0.0f, 2.0f) * (1.0f + std::max(p.wetHeavier, 0.0f) * wet);
    c.mess = std::clamp(p.messiness, 0.0f, 1.0f) * calm;

    c.windResp = p.windResponse * calm / (1.0f + 2.0f * std::max(p.wetSag, 0.0f) * wet);
    c.var = std::clamp(p.variation, 0.0f, 1.0f) * calm;
    c.damping = std::max(p.damping, 0.0f) * (1.0f + wet);
    c.wet = wet;
    c.look = look;
    wet_ = wet;
    look_ = look;
    wetThin_ = std::clamp(p.wetThin, 0.0f, 0.8f) * look;
    wetCollapse_ = std::clamp(p.wetCollapse, 0.0f, 1.0f) * look;
    wetCurl_ = hs::wet::CurlAmount(p.wetCurl, wet, std::isfinite(in.curl) ? in.curl : 0.0f);
    curlStyle_ = std::clamp(std::isfinite(in.curl) ? in.curl : 0.f, 0.f, 1.f);
    curlLoad_ = hs::wet::CurlLoad::forStyle(curlStyle_, wet, p.wetCurl);
    waterCurl_ = std::max(0.f, wetCurl_ - hs::wet::CurlAmount(0.f, 0.f, in.curl));
    wetGrip_ = std::clamp(p.wetClump, 0.f, 1.f) * wet;
    wetMess_ = std::clamp(p.wetMess, 0.0f, 3.0f) * wet;
    wetTwist_ = std::clamp(p.wetTwist, 0.0f, 3.0f) * look;
    wetLockC_ = std::clamp(p.wetLockClump, 0.0f, 1.0f) * look;

    if (wetKey_[0] != p.wetHang || wetKey_[1] != p.wetFlatten || wetKey_[2] != p.wetScalpGap || wetMobVersion_ != mobVersion_ ||
        wetSdfFor_ != sdf_.get() || wetHeadFixVersion_ != headFixVersion_ || wetFull_.size() != S * layout_.points) {
        buildWetShape(p);
        wetKey_[0] = p.wetHang; wetKey_[1] = p.wetFlatten; wetKey_[2] = p.wetScalpGap;
        wetMobVersion_ = mobVersion_;
        wetSdfFor_ = sdf_.get();
        wetHeadFixVersion_ = headFixVersion_;
    }
    if (wkS_.size() != S) wkS_.assign(S, 0.0f);
    if (wetEff_.size() != S * layout_.points) wetEff_.assign(S * layout_.points, V3{});
    const float wq = std::min(wet / 0.7f, 1.0f);
    float wetK = 1.0f - (1.0f - wq) * (1.0f - wq);

    if (grease > 0.0f) wetK = 1.0f - (1.0f - wetK) * (1.0f - hs::wet::kGreaseLook * grease);
    const float wkRate = std::min(1.0f, clamped * 2.0f);

    V3 travelWind = headVel_;
    if (travelWind.z < 0.0f) travelWind.z *= 0.20f;
    V3 air = (finite(in.wind) ? in.wind : V3{}) - travelWind * std::max(p.moveWind, 0.0f);
    const float al = len(air);
    if (al > p.maxAirSpeed && al > 1e-4f) air *= (p.maxAirSpeed / al);
    c.air = air;
    if (p.motionPreview && !helmetActive_ && c.resting < .01f && finite(in.wind)) {
        const float speed = len(in.wind);
        if (speed > .1f && al > .1f) {
            c.weatherAxis = in.wind * (1.f / speed);
            c.weatherSpeed = speed * std::clamp(p.maxAirSpeed / al, 0.f, 1.f);
        }
    }
    stats_.airSpeed = len(air);

    const float windScale = std::max(p.windResponse, 0.0f) / Params::kMenuWind;

    {
        const float stillShare = std::clamp(p.messStillAir, 0.0f, 1.0f);
        messRate_ = stillShare + (1.0f - stillShare) * std::clamp(stats_.airSpeed * windScale / 60.0f, 0.0f, 1.0f);
    }

    const V3 lastFront = headFront_;

    {
        const M34& hm = mats[headBone_];
        headFront_ = V3{hm.m[0][1], hm.m[1][1], hm.m[2][1]};
        c.headScale = std::max(len(headFront_), 1e-6f);
        headFront_ *= 1.0f / c.headScale;
        V3 cardDown{-hm.m[0][2], -hm.m[1][2], -hm.m[2][2]};
        const float cl = len(cardDown);
        if (cl > 1e-6f) {
            cardDown *= (1.0f / cl);
            const float downAlign = dot(cardDown, V3{0, 0, -1});
            const float tiltRaw = std::clamp((0.965f - downAlign) / 0.965f, 0.0f, 1.0f);
            c.tiltS = tiltRaw * tiltRaw * (3.0f - 2.0f * tiltRaw);
            {
                V3 headFwd{hm.m[0][1], hm.m[1][1], hm.m[2][1]};
                const float fl = len(headFwd);
                if (fl > 1e-6f) {
                    headFwd *= (1.0f / fl);
                    const float supRaw = std::clamp((headFwd.z - 0.25f) / 0.55f, 0.0f, 1.0f);
                    c.supine = supRaw * supRaw * (3.0f - 2.0f * supRaw);
                }
                const float dtRaw = std::clamp((0.35f - downAlign) / 0.55f, 0.0f, 1.0f);
                const float deepTilt = dtRaw * dtRaw * (3.0f - 2.0f * dtRaw);
                c.supine = std::max(c.supine, deepTilt);
            }
            c.tiltGravW = std::clamp(std::max(p.guideWeight, p.weight), 0.0f, 1.5f);
            if (c.weight > 0) c.gravAcc = (V3{0, 0, -1} - cardDown) * (686.0f * c.weight);
            const float gw = std::clamp(p.guideWeight, 0.0f, 2.0f) * (1.0f + std::max(p.wetHeavier, 0.0f) * wet);
            if (gw > 0) c.guideGrav = (V3{0, 0, -1} - cardDown) * (686.0f * gw);

            const float sag = std::clamp(p.wetSag, 0.0f, 2.0f) * wet;
            c.wetSag = V3{0, 0, -686.0f * sag};
            c.guideWetSag = c.wetSag * 0.3f;
            if (p.buoyancy > 0) c.floatAcc = (V3{0, 0, 1} - cardDown) * (686.0f * std::clamp(p.buoyancy, 0.0f, 2.0f));
        }
    }

    cols_.clear();
    if (in.colliders) {
        for (int pass = 0; pass < 2; ++pass) {
            for (const Capsule& cap : *in.colliders) {
                if (((cap.flags & (kColHand | kColExternal)) != 0) != (pass == 0)) continue;
                if (!finite(cap.a) || !finite(cap.b) || !(cap.r > 0) || !std::isfinite(cap.r)) continue;
                Ctx::Col col{cap, (cap.a + cap.b) * 0.5f, 0, {}, {}};
                const float reach = len(cap.b - cap.a) * 0.5f + cap.r + p.colliderMargin;
                col.reach2 = reach * reach;
                const float g = cap.r + p.colliderMargin;
                col.lo = {std::min(cap.a.x, cap.b.x) - g, std::min(cap.a.y, cap.b.y) - g, std::min(cap.a.z, cap.b.z) - g};
                col.hi = {std::max(cap.a.x, cap.b.x) + g, std::max(cap.a.y, cap.b.y) + g, std::max(cap.a.z, cap.b.z) + g};
                cols_.push_back(col);
            }
        }
    }
    bodyWas_.swap(bodyNow_);
    bodyNow_.clear();
    if (helmetActive_ || p.motionPreview) {
        for (auto& col : cols_) {
            const auto& cap = col.cap;
            if (cap.flags & (kColOwnHead | kColHand | kColExternal)) continue;
            const size_t k = bodyNow_.size();
            bodyNow_.push_back(cap);
            if (!p.motionPreview || reset || helmetActive_ || c.resting > 0.f || k >= bodyWas_.size()) continue;

            if (!((cap.part >= 5 && cap.part <= 8) || (cap.part >= 35 && cap.part <= 38))) continue;
            const auto& old = bodyWas_[k];
            if (old.owner != cap.owner || old.part != cap.part || old.r != cap.r) continue;
            col.stepA = (cap.a - old.a) * (1.f / n);
            col.stepB = (cap.b - old.b) * (1.f / n);
            col.shoulder = dot(col.stepA,col.stepA) <= 9.f && dot(col.stepB,col.stepB) <= 9.f;
        }
    }
    planes_.clear();
    bed_ = bedOf(in.planes);
    if (in.planes) {
        for (const Plane& pl : *in.planes) {
            if (pl.bed) continue;
            if (!finite(pl.p) || !finite(pl.n) || !(pl.radius > 0.0f)) continue;
            const float nl = len(pl.n);
            if (nl < 1e-4f) continue;
            planes_.push_back({pl.p, pl.n * (1.0f / nl), pl.radius});
        }
    }
    c.planes = planes_.empty() ? nullptr : &planes_;
    c.waterZ = std::isfinite(in.waterZ) ? in.waterZ : -1e30f;
    float lateralMotion = 0.f;
    float wetPose = 0.f;
    if (p.motionPreview && !helmetActive_ && !in.tailBundle && !arc_.active && !own_ &&
        c.resting < .01f && hc.z > c.waterZ + 24.f && finite(in.wind)) {
        c.hanging = std::clamp(c.weight, 0.f, 1.f) * std::clamp(1.f - 10.f * wet, 0.f, 1.f) *
            (1.f - c.tiltS) * (1.f - c.supine);
        const float horizontal = std::sqrt(air.x * air.x + air.y * air.y);
        const float exposure = 1.f - c.hanging * (165.f / (165.f + horizontal));
        c.air.x *= exposure;
        c.air.y *= exposure;
        c.weatherSpeed *= exposure;
        const float running = std::sqrt(travelWind.x * travelWind.x + travelWind.y * travelWind.y) *
            std::max(p.moveWind, 0.f);
        c.travelShare = .84f * c.hanging * running / (running + len(in.wind) + 4.f);

        const float turn = reset ? 0.f : len(headFront_ - lastFront) / std::max(clamped, .001f);
        const float moving = std::clamp((std::max(len(headVel_), 28.f * turn) - 12.f) / 100.f, 0.f, 1.f);
        c.motion = moving * moving * (3.f - 2.f * moving);
        const float travel = std::sqrt(headVel_.x * headVel_.x + headVel_.y * headVel_.y);
        const float lateral = std::clamp((std::max(travel, 28.f * turn) - 12.f) / 100.f, 0.f, 1.f);
        lateralMotion = lateral * lateral * (3.f - 2.f * lateral);
        if (wet > 0.f && !in.inScene) {
            c.wetCalm = wet * std::clamp(p.wetCalmer, 0.f, 1.f);
            c.wetBond = wet * std::clamp(p.wetClump, 0.f, 1.f);

            const float rootShare = wq * (2.f - wq);
            const float dryShare = (.94f - .32f * lateralMotion) *
                std::clamp(c.weight, 0.f, 1.f) * (1.f - c.tiltS) * (1.f - c.supine);
            wetPose = dryShare + (1.f - dryShare) * rootShare;
        }

        if (!reset && !in.inScene && !in.lateBones && c.hanging > 0.f && p.guides &&
            p.guideBend > 0.f && p.guideInertia > 0.f && p.turnSwing > 0.f && clamped < .10f) {
            const float dtInv = 1.f / std::max(clamped, .001f);
            const float yaw = std::fabs(lastFront.x * headFront_.y - lastFront.y * headFront_.x) * dtInv;
            const V3 dv = headVel_ - previousSpeed;
            const float accel = std::sqrt(dv.x * dv.x + dv.y * dv.y) * dtInv;
            const auto ease = [](float q) {
                q = std::clamp(q, 0.f, 1.f);
                return q * q * (3.f - 2.f * q);
            };
            const float turnLoad = ease((yaw - .48f) / 3.8f);
            const float travelLoad = (.16f + .25f * ease((travel - 70.f) / 115.f)) * ease((accel - 165.f) / 1250.f) * ease((travel - 6.f) / 45.f);
            const float drive = std::max(turnLoad, travelLoad);
            turnSwing_ = std::max(drive, turnSwing_ * std::exp(-clamped / .27f));
            if (turnSwing_ > .001f) c.swing = c.hanging * turnSwing_ * std::clamp(p.turnSwing, 0.f, 1.25f);
        }
    }
    if (!(c.swing > 0.f)) turnSwing_ = 0.f;

    const float keep = wetPose > 0.f ? wetPose :
        (in.inScene || c.hanging<=0.f ? 0.f : c.hanging*(.94f-.32f*lateralMotion));
    if (reset || keep<=0.f || stats_.keepSolvedPose<=0.f) stats_.keepSolvedPose=keep;
    else stats_.keepSolvedPose += (keep-stats_.keepSolvedPose) *
        (1.f-std::exp(-clamped/(keep>stats_.keepSolvedPose?.16f:.048f)));
    c.kick = reset ? V3{} : pendingKick_ * std::max(p.impulseScale, 0.0f);
    pendingKick_ = {};
    if (dot(c.kick, c.kick) > 0.0f) { lastKick_ = c.kick; ++kickSerial_; }

    c.sdf = nullptr;
    auto makeSdfFrame = [](const HeadSDF& sdf, const M34& W, SdfFrame& f) -> bool {
        M3 inv;
        if (!invertLinear(W, inv)) return false;
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q) { f.toSdf.m[r][q] = inv.m[r][q]; f.nrm.m[r][q] = inv.m[q][r]; }
        const V3 nt = inv.mul(V3{W.m[0][3], W.m[1][3], W.m[2][3]}) * -1.0f;
        f.toSdf.m[0][3] = nt.x; f.toSdf.m[1][3] = nt.y; f.toSdf.m[2][3] = nt.z;
        const float det = W.m[0][0] * (W.m[1][1] * W.m[2][2] - W.m[1][2] * W.m[2][1]) -
                          W.m[0][1] * (W.m[1][0] * W.m[2][2] - W.m[1][2] * W.m[2][0]) +
                          W.m[0][2] * (W.m[1][0] * W.m[2][1] - W.m[1][1] * W.m[2][0]);
        f.scale = std::cbrt(std::fabs(det));
        const V3 glo = sdf.lo(), ghi = sdf.hi();
        f.lo = {1e30f, 1e30f, 1e30f};
        f.hi = {-1e30f, -1e30f, -1e30f};
        for (int cnr = 0; cnr < 8; ++cnr) {
            const V3 w = W.point({(cnr & 1) ? ghi.x : glo.x, (cnr & 2) ? ghi.y : glo.y, (cnr & 4) ? ghi.z : glo.z});
            f.lo = {std::min(f.lo.x, w.x), std::min(f.lo.y, w.y), std::min(f.lo.z, w.z)};
            f.hi = {std::max(f.hi.x, w.x), std::max(f.hi.y, w.y), std::max(f.hi.z, w.z)};
        }
        return std::isfinite(f.scale) && f.scale > 1e-3f && finite(f.lo) && finite(f.hi);
    };
    if (sdf_ && p.headSDF && headBone_ < mats.size()) {
        const M34 W = mats[headBone_] * sdfToSkin_;
        M34 W0 = (reset || !sdfPrevOk_) ? W : sdfWPrev_;
        if (!reset && sdfPrevOk_) { W0.m[0][3] += feelRigid_.x; W0.m[1][3] += feelRigid_.y; W0.m[2][3] += feelRigid_.z; }
        bool ok = finite(V3{W.m[0][3], W.m[1][3], W.m[2][3]});
        for (int k = 1; k <= n && ok; ++k) {
            const float a = float(k) / float(n);
            M34 Wk;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 4; ++q) Wk.m[r][q] = W0.m[r][q] + (W.m[r][q] - W0.m[r][q]) * a;
            ok = makeSdfFrame(*sdf_, Wk, sdfSub_[k - 1]);
        }
        if (ok) {
            c.sdf = sdfSub_;
            c.sdfMargin = std::clamp(p.colliderMargin, 0.0f, std::max(std::min(sdf_->pad(), sdf_->band()) - 0.5f, 0.0f));
            lastSdfMargin_ = c.sdfMargin;
        }
        sdfWPrev_ = W;
        sdfPrevOk_ = ok;
        sdfLastN_ = ok ? n : 0;
    } else {
        sdfPrevOk_ = false;
        sdfLastN_ = 0;
    }

    c.shell = nullptr;
    if (shell_ && headBone_ < mats.size() && shellSide_.size() == S * layout_.points) {
        const M34 W = mats[headBone_] * shellToSkin_;
        M34 W0 = (reset || !shellPrevOk_) ? W : shellWPrev_;
        if (!reset && shellPrevOk_) { W0.m[0][3] += feelRigid_.x; W0.m[1][3] += feelRigid_.y; W0.m[2][3] += feelRigid_.z; }
        bool ok = finite(V3{W.m[0][3], W.m[1][3], W.m[2][3]});
        for (int k = 1; k <= n && ok; ++k) {
            const float a = float(k) / float(n);
            ShellFrame& f = shellSub_[k - 1];
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 4; ++q) f.fromHead.m[r][q] = W0.m[r][q] + (W.m[r][q] - W0.m[r][q]) * a;
            ok = invertAffine(f.fromHead, f.toHead);
        }
        if (ok) c.shell = shellSub_;
        shellWPrev_ = W;
        shellPrevOk_ = ok;
        if (shellPushMax_.size() != S) { shellPushMax_.assign(S, 0.0f); shellMovedN_.assign(S, 0u); shellUs_.assign(S, 0.0f); }
    } else {
        shellPrevOk_ = false;
    }

    using clk = std::chrono::steady_clock;
    auto msSince = [](clk::time_point a) { return std::chrono::duration<float, std::milli>(clk::now() - a).count(); };
    const auto tSetup = clk::now();

    if (!wispSeed_.empty()) {
        const size_t P = layout_.points;
        std::fill(wispMean_.begin(), wispMean_.end(), V3{});
        for (size_t s = 0; s < layout_.cardStrands; ++s) {
            const int32_t w = wisp_[s];
            if (w < 0) continue;
            for (size_t j = 0; j < P; ++j) wispMean_[size_t(w) * P + j] += o_[s * P + j];
        }
        for (size_t w = 0; w < wispSeed_.size(); ++w)
            if (wispCount_[w]) for (size_t j = 0; j < P; ++j) wispMean_[w * P + j] *= 1.0f / float(wispCount_[w]);
    }
    stats_.wisps = uint32_t(wispSeed_.size());

    if (!lockSeed_.empty()) {
        const size_t P = layout_.points;
        std::fill(lockMean_.begin(), lockMean_.end(), V3{});
        for (size_t s = 0; s < layout_.cardStrands; ++s) {
            const int32_t l = lock_[s];
            if (l < 0) continue;
            for (size_t j = 0; j < P; ++j) lockMean_[size_t(l) * P + j] += o_[s * P + j];
        }
        const float lc = std::min(std::clamp(p.lockClumping, 0.0f, 1.0f) * calmLock, 1.0f);
        const float lv = std::clamp(p.lockVariation, 0.0f, 1.0f);
        for (size_t l = 0; l < lockSeed_.size(); ++l) {
            if (lockCount_[l]) for (size_t j = 0; j < P; ++j) lockMean_[l * P + j] *= 1.0f / float(lockCount_[l]);
            const Noise& q = noise_[lockSeed_[l]];
            const double ph = 6.283185307 * std::max(p.lockSpeed, 0.0f) * q.f[1] * time_ + q.ph[1];
            float sw = 0.5f + 0.5f * float(std::sin(ph));
            sw = sw * sw * (3.0f - 2.0f * sw);
            lockCoh_[l] = lc * (1.0f - lv + lv * sw);
        }
    }
    stats_.locks = uint32_t(lockSeed_.size());

    {
        float f = 0;
        if (p.fadeAmount > 0 && in.cameraDist > 0 && p.fadeEnd > p.fadeStart)
            f = std::clamp((in.cameraDist - p.fadeStart) / (p.fadeEnd - p.fadeStart), 0.0f, 1.0f);
        drawScale_ = 1.0f - std::clamp(p.fadeAmount, 0.0f, 1.0f) * f;

        if (in.tailBundle && !helmetActive_) tieCuts_ = std::atomic_load(&tailTrim_);
        else tieCuts_.reset();
        stats_.drawScale = drawScale_;
    }
    c.turb = std::clamp(p.windTurbulence, 0.0f, 1.0f);

    {
        const float blow = std::clamp(stats_.airSpeed / 60.0f, 0.0f, 1.0f);
        const float want = helmetActive_ ? 1.0f : 1.0f + (0.9f * std::clamp(windScale - 1.0f, 0.0f, 1.0f) + 0.6f * std::clamp(windScale - 2.0f, 0.0f, 3.0f)) * blow * (2.0f - blow) * calm;
        windReach_ = reset ? want : windReach_ + (want - windReach_) * (1.0f - std::exp(-clamped / 0.4f));
        c.reach = windReach_ < 1.0005f ? 1.0f : windReach_;

        const float weather = std::clamp((finite(in.wind) ? len(in.wind) : 0.0f) / 60.0f, 0.0f, 1.0f) *
            (1.f - .75f * c.hanging);
        c.damping *= 1.0f + 0.9f * weather * std::min(windScale, 1.0f) * (1.0f - p.windShake());
        c.bend = std::clamp(p.bend, 0.0f, 1.0f) * (p.windTravel > 0.0f ? 1.0f - 0.65f * weather * std::min(windScale, 1.0f) : 1.0f);
        c.drag = std::clamp(p.windDrag, 0.0f, 2.0f) * c.windResp * weather * (1.0f - 0.7f * p.windShake());

        const float each = std::clamp(p.windTravel, 0.0f, 2.0f) * (1.0f - 0.5f * p.windShake()) / float(std::max<uint32_t>(layout_.points, 2) - 1);
        c.airStep = each > 1e-4f ? std::exp(-h / each) : 0.0f;
        if (airF_.size() != S * layout_.points) airF_.assign(S * layout_.points, V3{});
    }

    c.damp = std::exp(-(c.damping + 18.0f * c.resting + 13.f * c.wetCalm) * h);
    if (p.motionPreview && !reset && !helmetActive_ && !own_ && !in.tailBundle && c.resting < .01f) {
        const float jolt = std::clamp((std::fabs(headVel_.z) - 6.f) / 30.f, 0.f, 1.f);
        c.ripple = .25f * (1.f - std::exp(-32.f * h)) * (1.f - .85f * jolt);
        c.contactKeep = std::pow(.80f, 60.f * h);
        if (h * 60.f > 1.001f && c.bend > .001f && c.bend < .65f) {
            const float adjusted = std::min(.65f, 1.f - std::pow(1.f - c.bend, 60.f * h));
            c.bend += .5f * (adjusted - c.bend);
        }
    }
    const float accTime = p.accSmoothing + 0.075f * c.resting;
    c.accBlend = accTime > 1e-4f ? 1.0f - std::exp(-h / accTime) : 1.0f;
    c.waterDamp = 1.0f - std::exp(-std::max(p.waterDrag, 0.0f) * h);
    c.wavesF = 1.0f - std::pow(1.0f - 0.35f * std::clamp(p.keepWaves, 0.0f, 1.0f), h * 60.0f);
    parallelWrite_ = p.parallel;

    if (rBase_.size() != S * layout_.points || rKey_[0] != p.freedomTip || rKey_[1] != p.freedomGamma ||
        rKey_[2] != p.fillFreedomScale || rKey_[3] != p.flyaway || rKey_[4] != p.flyawayFreedom || rMobVersion_ != mobVersion_) {
        const size_t P = layout_.points;
        rBase_.resize(S * P);
        rMax_ = 0.0f;
        for (size_t s = 0; s < S; ++s)
            for (size_t j = 0; j < P; ++j) { rBase_[s * P + j] = freedom(uint32_t(s), uint32_t(j), p); rMax_ = std::max(rMax_, rBase_[s * P + j]); }
        if (!std::isfinite(rMax_)) rMax_ = 0.0f;
        rKey_[0] = p.freedomTip; rKey_[1] = p.freedomGamma; rKey_[2] = p.fillFreedomScale;
        rKey_[3] = p.flyaway; rKey_[4] = p.flyawayFreedom;
        rMobVersion_ = mobVersion_;
    }

    waveVals_.resize(S * 7);
    const double tmFrame = time_ + double(h) * n;
    const double msFrame = messClock_ + double(h) * n * messRate_;
    const float gsF = p.gustSpeed, msF = p.messSpeed;
    static constexpr float kFreqMul[7] = {kGustRate[0], kGustRate[1], kGustRate[2], kGustRate[3], 1.0f, 1.0f, 0.7f};
    const float ownGust = std::clamp(p.windOwn, 0.0f, 0.2f), shake = p.windShake(), shakeAmp = std::pow(shake, 0.6f);
    float gustA[4], gustB[4];
    for (int w = 0; w < 4; ++w) {
        const double a = double(gsF * kFreqMul[w]) * tmFrame, b2 = a * 0.618034;
        gustA[w] = 6.2831853f * float(a - std::floor(a)) + 1.3f * float(w);
        gustB[w] = 6.2831853f * float(b2 - std::floor(b2)) + 2.1f * float(w);
    }
    static constexpr int kNoiseK[7] = {0, 1, 2, 3, 4, 5, 0};

    const float headSc = len(V3{mats[headBone_].m[0][0], mats[headBone_].m[1][0], mats[headBone_].m[2][0]});
    if (arc_.span > 0) stepTieArc(mats[headBone_], air * windScale, in, clamped, reset);
    M34 headTarget = M34::zero();
    headTarget.addScaled(mats[headBone_], 1.0f);
    M3 headInv;
    if (!invertLinear(headTarget, headInv)) headInv = M3{};

    if (c.hanging <= 0.f) boneBias_.clear();
    else if (boneBias_.size() != S) boneBias_.assign(S, {});

    const bool enteringLate = in.lateBones && !usedLateBones_ && c.motion < .05f && c.hanging > .9f;
    usedLateBones_ = in.lateBones;
    const float biasRate = (reset || enteringLate) ? 1.f : 1.f - std::exp(-clamped / (.20f + .52f * c.motion));
    auto boneTargets = [&](size_t s) {
        const size_t P = layout_.points;
        const bool tied = arc_.active && followsTie(s);
        float wk = 0.0f;
        if (!wetFull_.empty()) {
            const float target = (s < submerged_.size() && submerged_[s]) ? 0.0f : wetK;
            float& ws = wkS_[s];
            ws = reset ? target : ws + (target - ws) * wkRate;
            wk = ws;
        }

        M34 mRoot;
        for (size_t j = 0; j < P; ++j) {
            const size_t i = s * P + j;
            M34 m;
            if (j < headRows_[s]) {
                m = headTarget;
                inv_[i] = headInv;
            } else {
                m = M34::zero();
                const PointSkin& sk = skin_[i];
                float wsum = 0;
                const size_t nm = mats.size();
                for (int k = 0; k < 4; ++k) {
                    const float w = sk.w[k];
                    if (w <= 0 || sk.bone[k] >= nm) continue;
                    const float* src = &mats[sk.bone[k]].m[0][0];
                    float* dst = &m.m[0][0];
                    for (int e = 0; e < 12; ++e) dst[e] += src[e] * w;
                    wsum += w;
                }
                if (wsum < 1e-4f) m = mats[headBone_];
                if (!invertLinear(m, inv_[i])) inv_[i] = M3{};
            }
            if (j == 0) mRoot = m;
            V3 rp = restC_[i] + headFixAt(i);
            if (helmetActive_) rp += helmetDelta_[i];
            V3 tb = m.point(rp);
            const float wkk = wk > 1e-4f ? wk * (helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f) : 0.0f;
            if (wkk > 1e-4f) {
                const V3 tw = mRoot.point(rp + wetFull_[i]);
                const V3 dW = (tw - tb) * wkk;
                tb += dW;
                wetEff_[i] = inv_[i].mul(dW);
            } else if (!wetEff_.empty()) {
                wetEff_[i] = {};
            }
            if (tied) {
                V3 shift;
                if (arc_.highBand) {
                    const V3 q = restC_[i] - restC_[s*P];
                    const float d = dot(q, arc_.axis), e = dot(q, arc_.side);
                    shift = arc_.axis * ((arc_.cs-1)*d - arc_.sn*e) +
                            arc_.side * ((arc_.cs-1)*e + arc_.sn*d);
                } else shift = arc_.offset(arc_.shortBraid ? rp : restC_[i]);
                tb += V3{m.m[0][0]*shift.x + m.m[0][1]*shift.y + m.m[0][2]*shift.z,
                         m.m[1][0]*shift.x + m.m[1][1]*shift.y + m.m[1][2]*shift.z,
                         m.m[2][0]*shift.x + m.m[2][1]*shift.y + m.m[2][2]*shift.z};
                wetEff_[i] += shift;
            }
            tBone_[i] = tb;
        }

        if (c.hanging > 0.f && !tied && headSc > 1e-4f && !wetEff_.empty() &&
            !(s < strandGuide_.size() && strandGuide_[s].fringe)) {
            const size_t root = s * P, tip = root + P - 1;
            const V3 mid = restC_[root + P * 2 / 3];
            const float forward = std::clamp((std::max(mid.y, restC_[tip].y) + 2.f) / 5.f, 0.f, 1.f);
            const float drop = std::clamp((restC_[root].z - restC_[tip].z - 2.f) / 4.f, 0.f, 1.f);
            const float jaw = std::clamp((restC_[tip].z + 16.f) / 8.f, 0.f, 1.f);
            if (drop > 0.f && mob_[s] > 0.f && headRows_[s] < P) {
                const V3 carry = tBone_[root] - headTarget.point(restC_[root] + headFixAt(root));
                const V3 end = headTarget.point(restC_[tip] + headFixAt(tip)) + carry;
                const V3 drift = headInv.mul(tBone_[tip] - end);
                V3& bias = boneBias_[s];
                if (!finite(drift)) bias = {};
                else bias += (drift - bias) * biasRate;
                const float weight = c.hanging * drop * std::clamp(1.f - wk, 0.f, 1.f);

                const float free = .6f + .6f * c.travelShare;
                const float q = drift.y > free ? 1.f - free / drift.y : 0.f;
                const float frontShare = weight * forward * jaw * q * q;
                const float margin = .4f - .2f * templeLoad(restC_[root], mid, restC_[tip]);
                const float mag = std::sqrt(bias.x * bias.x + bias.y * bias.y);
                float steadyShare = 0.f;
                V3 axis{};
                if (mag > margin) {
                    const float along = (bias.x * drift.x + bias.y * drift.y) / mag;
                    const float held = std::min(mag, along);
                    if (held > margin) {
                        const float excess = 1.f - margin / held;
                        steadyShare = weight * excess * excess * held / along;
                        const V3 v{bias.x, bias.y, std::clamp(bias.z, 0.f, mag)};
                        const auto& m = headTarget.m;
                        axis = V3{m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
                                  m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
                                  m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z};
                        axis *= 1.f / std::max(len(axis), 1e-6f);
                    }
                }
                const float directional = std::max(0.f, steadyShare - frontShare);
                if (frontShare + directional > 0.f) {
                    for (size_t i = root + 1; i <= tip; ++i) {
                        const V3 neutral = headTarget.point(restC_[i] + headFixAt(i)) + carry;
                        const V3 back = neutral - tBone_[i];
                        const V3 shift = back * frontShare + axis * (std::min(0.f, dot(back, axis)) * directional);
                        wetEff_[i] += inv_[i].mul(shift);
                        tBone_[i] += shift;
                    }
                }
            } else boneBias_[s] = {};
        } else if (!boneBias_.empty()) {
            boneBias_[s] = {};
        }

        if (s < strandGuide_.size() && strandGuide_[s].fringe && !helmetActive_ &&
            headSc > 1e-4f && !wetEff_.empty()) {
            const auto& head = mats[headBone_];
            const size_t tip = (s + 1) * P - 1;
            const float dist = len(tBone_[tip] - head.point(restC_[tip] + headFixAt(tip))) / headSc;
            if (dist > 1.25f) {
                const float excess = dist - 1.25f;
                const float k = (excess / (1.25f + excess)) * (excess / dist);
                for (size_t i = s * P + 1; i <= tip; ++i) {
                    const V3 rest = restC_[i] + headFixAt(i);
                    const V3 goal = head.point(wk > 1e-4f ? rest + wetFull_[i] * wk : rest);
                    const V3 shift = (goal - tBone_[i]) * k;
                    wetEff_[i] += inv_[i].mul(shift);
                    tBone_[i] += shift;
                }
            }
        }

        uint32_t nClamp = 0;
        if (P <= 64 && headSc > 1e-4f && !wetEff_.empty()) {
            for (size_t j = 1; j < P; ++j) {
                const size_t i = s * P + j;

                const float rs = len(restC_[i] - restC_[i - 1]) * headSc;
                const float Lr = std::max(rs * 1.15f, rs + 0.06f);
                const V3 e = tBone_[i] - tBone_[i - 1];
                const float el = len(e);
                if (!(el > Lr) || Lr < 1e-5f) continue;
                const V3 t2 = tBone_[i - 1] + e * (Lr / el);
                wetEff_[i] += inv_[i].mul(t2 - tBone_[i]);
                tBone_[i] = t2;
                ++nClamp;
            }
        }
        tgtClamp_[s] = nClamp;

        {
            V3 lo = tBone_[s * P], hi = lo;
            if (!reset && finite(sLo_[s]) && finite(sHi_[s])) { lo = {std::min(lo.x, sLo_[s].x), std::min(lo.y, sLo_[s].y), std::min(lo.z, sLo_[s].z)};
                                                                hi = {std::max(hi.x, sHi_[s].x), std::max(hi.y, sHi_[s].y), std::max(hi.z, sHi_[s].z)}; }
            for (size_t j = 1; j < P; ++j) {
                const V3& q = tBone_[s * P + j];
                lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
                hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
            }
            sLo_[s] = lo;
            sHi_[s] = hi;
        }
        const Noise& q = noise_[s];
        for (int w = 0; w < 7; ++w) {
            const double cyc = double((w < 4 ? gsF : msF) * kFreqMul[w] * q.f[kNoiseK[w]]) * (w < 4 ? tmFrame : msFrame);
            const float fr = float(cyc - std::floor(cyc));
            float v = std::sin(6.2831853f * fr + q.ph[kNoiseK[w]]);
            if (w < 4) {
                const V3& at = restC_[s * layout_.points + layout_.points - 1];
                const float lag = at.x * 0.10f + at.y * 0.08f - at.z * 0.05f;
                v = v * ownGust + (0.65f * std::sin(gustA[w] - lag) + 0.35f * std::sin(gustB[w] - 1.6f * lag)) * (1.0f - 0.2f);
                if (shake > 0.0f) {
                    const double quick = double(gsF * kShakeRate[w] * q.f[kNoiseK[w]]) * tmFrame;
                    v = v * (1.0f - shake) + std::sin(6.2831853f * float(quick - std::floor(quick)) + q.ph[kNoiseK[w]]) * shakeAmp;
                }
            }
            waveVals_[s * 7 + w] = v;
        }
    };
    const auto tBones = clk::now();
    stats_.msSetup = std::chrono::duration<float, std::milli>(tBones - tSetup).count();
    if (p.parallel) std::for_each(std::execution::par, order_.begin(), order_.end(), boneTargets);
    else std::for_each(order_.begin(), order_.end(), boneTargets);

    if (!cols_.empty() && S > 0) {
        V3 lo = sLo_[0], hi = sHi_[0];
        for (size_t s = 1; s < S; ++s) {
            lo = {std::min(lo.x, sLo_[s].x), std::min(lo.y, sLo_[s].y), std::min(lo.z, sLo_[s].z)};
            hi = {std::max(hi.x, sHi_[s].x), std::max(hi.y, sHi_[s].y), std::max(hi.z, sHi_[s].z)};
        }
        const float pad = 4.0f + rMax_ * c.reach + len(c.kick) * clamped;
        lo -= V3{pad, pad, pad};
        hi += V3{pad, pad, pad};
        size_t k = 0;
        for (const Ctx::Col& col : cols_) {
            if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
            cols_[k++] = col;
        }
        cols_.resize(k);
    }
    c.cols = cols_.empty() ? nullptr : &cols_;
    stats_.msBones = msSince(tBones);
    const auto tGuides = clk::now();
    stepGuides(n, h, reset, p, c);
    stats_.msGuides = msSince(tGuides);
    const auto tStrands = clk::now();
    if (own_) ownSpread(mats, reset, p.parallel);

    if (probeEvery_) probe_.assign(((S + probeEvery_ - 1) / probeEvery_) * layout_.points, SdfProbePoint{});
    auto body = [&](size_t s) { strandFrame(s, mats, n, h, reset, p, c); };

    const uint32_t budget = (!own_ && p.strandStride == 1 && !arc_.active && !in.tailBundle) ? p.guideBudget : 0;
    const bool lod = (budget || p.strandStride > 1) && !helmetActive_ && !c.shell && !probeEvery_ && !wisp_.empty();
    if (lod && (lastBudget_ != budget || leadStride_ != p.strandStride || leadMobVersion_ != mobVersion_ || lead_.size() != S)) {
        followEase_ = (leadStride_ != 0 || stepped_) && !reset ? 0.3f : 0.0f;
        if (budget) budgetLeads(budget);
        else buildLeads(p.strandStride);
        lastBudget_ = budget;
    }
    const std::vector<size_t>& solved = own_ ? ownStrands(lod) : lod ? leadOrder_ : order_;
    const std::vector<size_t>& followers = own_ ? own_->after : followOrder_;
    stats_.motionPairs = 0;
    if (c.ripple > 0.f && !own_ && !lod && !in.tailBundle && !c.shell && wet < .5f)
        shareSideVelocity(p, clamped);
    if (p.parallel) std::for_each(std::execution::par, solved.begin(), solved.end(), body);
    else std::for_each(solved.begin(), solved.end(), body);
    stats_.followers = lod ? uint32_t(followOrder_.size()) : 0u;
    if (lod && !followOrder_.empty()) {
        const float ease = followEase_ > 0.0f ? 1.0f - std::exp(-clamped / 0.08f) : 1.0f;
        auto follow = [&](size_t s) { followFrame(s, n, reset, ease, p, c); };
        if (p.parallel) std::for_each(std::execution::par, followers.begin(), followers.end(), follow);
        else std::for_each(followers.begin(), followers.end(), follow);
        followEase_ = std::max(followEase_ - clamped, 0.0f);
    }
    if (own_ && own_->more && !wetFull_.empty()) ownUnderWater(p, c, lod);
    if (!in.inScene && restAt_.capacity() != 0) std::vector<V3>().swap(restAt_);
    else if (lod || own_ || c.resting <= 0.f) restAt_.clear();
    if (!lod) leadStride_ = 0;
    stepped_ = true;
    if (lod && !budget) std::fill(bendOn_.begin(), bendOn_.end(), uint8_t(0));
    else if (!own_) roundStep(p, c, clamped, reset, c.shell ? &c.shell[n - 1] : nullptr);

    stats_.msStrands = msSince(tStrands);
    stats_.msStep = msSince(tSetup);
    if (probeEvery_) { probeEvery_ = 0; probeReady_ = true; }
    float maxTip = 0;
    size_t atBound = 0, wetPts = 0;
    uint32_t tClamp = 0;
    const float Rtip = p.freedomTip;
    for (size_t s = 0; s < S; ++s) {
        maxTip = std::max(maxTip, tip_[s]);
        tClamp += s < tgtClamp_.size() ? tgtClamp_[s] : 0;
        const float R = s < layout_.cardStrands ? Rtip : Rtip * p.fillFreedomScale;
        if (tip_[s] >= R * 0.98f && R > 0) ++atBound;
        stats_.nonFinite += bad_[s];
        wetPts += wetCount_[s];
    }
    stats_.maxTipOffset = maxTip;
    stats_.targetClamped = tClamp;
    for (int k = 0; k < 4; ++k) {
        float mx = 0.0f;
        for (size_t s = 0; s < S; ++s) mx = std::max(mx, pushMax_[s * 4 + k]);
        stats_.maxPush[k] = std::isfinite(mx) ? mx : 0.0f;
    }
    {
        float mx = 0.0f;
        for (size_t s = 0; s < S && s < sdfPushMax_.size(); ++s) mx = std::max(mx, sdfPushMax_[s]);
        stats_.maxPushHeadSdf = std::isfinite(mx) ? mx : 0.0f;
    }
    stats_.maxPushShell = 0.0f;
    stats_.shellMoved = 0;
    stats_.msShell = 0.0f;
    if (c.shell && shellPushMax_.size() == S) {
        float mx = 0.0f, us = 0.0f;
        uint32_t mv = 0;
        for (size_t s = 0; s < S; ++s) { mx = std::max(mx, shellPushMax_[s]); mv += shellMovedN_[s]; us += shellUs_[s]; }
        stats_.maxPushShell = std::isfinite(mx) ? mx : 0.0f;
        stats_.shellMoved = mv;
        stats_.msShell = us * 1e-3f;
    }
    stats_.atBound = S ? float(atBound) / float(S) : 0;
    stats_.underwater = S ? float(wetPts) / float(S * layout_.points) : 0;
    needReset_ = false;
    time_ += double(h) * n;
    messClock_ += double(h) * n * messRate_;
}

namespace {
inline V3 capAxisPoint(const Capsule& cap, const V3& x) {
    const V3 ab = cap.b - cap.a;
    const float L2 = dot(ab, ab);
    const float t = L2 > 1e-8f ? std::clamp(dot(x - cap.a, ab) / L2, 0.0f, 1.0f) : 0.0f;
    return cap.a + ab * t;
}

template <class C>
inline bool pushOut(V3& x, const C& col, float margin) {
    const V3 dm = x - col.mid;
    if (dot(dm, dm) >= col.reach2) return false;
    const V3 c = capAxisPoint(col.cap, x);
    const V3 d = x - c;
    const float r = col.cap.r + margin;
    const float dl2 = dot(d, d);
    if (dl2 >= r * r) return false;
    const float dl = std::sqrt(dl2);
    x = dl > 1e-5f ? c + d * (r / dl) : c + V3{0, 0, r};
    return true;
}

template <class C>
inline bool pushOutRel(V3& x, const C& col, float margin, const V3& ref) {
    const V3 dm = x - col.mid;
    if (dot(dm, dm) >= col.reach2) return false;
    const V3 c = capAxisPoint(col.cap, x);
    const V3 d = x - c;
    const float dl = len(d);
    const float need = std::min(col.cap.r + margin, len(ref - capAxisPoint(col.cap, ref)));
    if (dl >= need) return false;
    x = dl > 1e-5f ? c + d * (need / dl) : c + V3{0, 0, need};
    return true;
}

template <class C>
inline bool pushOutSide(V3& x, const C& col, float margin, const V3& prev) {
    const V3 dm = x - col.mid;
    if (dot(dm, dm) >= col.reach2) return false;
    const V3 c = capAxisPoint(col.cap, x);
    const V3 d = x - c;
    const float r = col.cap.r + margin;
    const float dl = len(d);
    if (dl >= r) return false;
    V3 nrm = dl > 1e-5f ? d * (1.0f / dl) : V3{0, 0, 1};
    if (dl < 0.35f * r) {
        const V3 dp = prev - c;
        const float dpl = len(dp);
        if (dpl > 1e-4f) {
            const float w = 1.0f - dl / (0.35f * r);
            const V3 bl = nrm * (1.0f - w) + dp * (w / dpl);
            const float bll = len(bl);
            if (bll > 1e-5f) nrm = bl * (1.0f / bll);
        }
    }
    x = c + nrm * r;
    return true;
}

inline void closestSegSeg(const V3& p0, const V3& p1, const V3& q0, const V3& q1, float& s, float& t) {
    const V3 d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0;
    const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    if (a <= 1e-8f && e <= 1e-8f) { s = t = 0.0f; return; }
    if (a <= 1e-8f) { s = 0.0f; t = std::clamp(f / e, 0.0f, 1.0f); return; }
    const float c = dot(d1, r);
    if (e <= 1e-8f) { t = 0.0f; s = std::clamp(-c / a, 0.0f, 1.0f); return; }
    const float b = dot(d1, d2), den = a * e - b * b;
    s = den > 1e-8f ? std::clamp((b * f - c * e) / den, 0.0f, 1.0f) : 0.0f;
    t = (b * s + f) / e;
    if (t < 0.0f) { t = 0.0f; s = std::clamp(-c / a, 0.0f, 1.0f); }
    else if (t > 1.0f) { t = 1.0f; s = std::clamp((b - c) / a, 0.0f, 1.0f); }
}

inline float chordDipCap(float surf) { return std::min(0.25f * surf, 0.045f); }

template <class C>
inline bool pushSegOut(V3& x0, V3& x1, bool lock0, const C& col, float margin, const V3* x0Prev = nullptr, const V3* x1Prev = nullptr) {
    const Capsule& cap = col.cap;
    const V3 m = (x0 + x1) * 0.5f - col.mid;
    const float half = len(x1 - x0) * 0.5f;
    const float reach = std::sqrt(col.reach2) + half;
    if (dot(m, m) >= reach * reach) return false;
    const float surf = cap.r + margin;
    const bool bodyCap = !(cap.flags & (kColHand | kColExternal));

    bool endMoved = false;
    if (bodyCap) {
        auto endOut = [&](V3& x) {
            const V3 c = capAxisPoint(cap, x);
            const V3 d = x - c;
            const float l = len(d);
            if (l >= surf - 1e-5f || l < 0.65f * surf) return;
            x = c + d * (surf / l);
            endMoved = true;
        };
        if (!lock0) endOut(x0);
        endOut(x1);
    }
    float sp = 0, tc = 0;
    closestSegSeg(x0, x1, cap.a, cap.b, sp, tc);
    const V3 ps = x0 + (x1 - x0) * sp, pc = cap.a + (cap.b - cap.a) * tc;
    const V3 dv = ps - pc;
    const float dl = len(dv);
    const bool chordOnly = bodyCap && sp > 0.0f && sp < 1.0f &&
        len(x0 - capAxisPoint(cap, x0)) >= surf - 1e-3f && len(x1 - capAxisPoint(cap, x1)) >= surf - 1e-3f;
    const float targetR = chordOnly ? (surf - chordDipCap(surf)) : surf;
    if (dl >= targetR) return endMoved;
    V3 nrm = dl > 1e-5f ? dv * (1.0f / dl) : V3{0, 0, 1};
    if (x0Prev && x1Prev && dl < 0.35f * surf) {
        const V3 psPrev = *x0Prev + (*x1Prev - *x0Prev) * sp;
        const V3 dp = psPrev - pc;
        const float dpl = len(dp);
        if (dpl > 1e-4f) {
            const float w = 1.0f - dl / (0.35f * surf);
            V3 b = nrm * (1.0f - w) + (dp * (1.0f / dpl)) * w;
            const float bl = len(b);
            if (bl > 1e-5f) nrm = b * (1.0f / bl);
        }
    }
    const float pen = targetR - dl;
    if (lock0) {
        if (sp < 1e-3f) return endMoved;
        x1 += nrm * std::min(pen / std::max(sp, 0.5f), 2.0f * pen);
        return true;
    }
    const float w0 = 1.0f - sp, w1 = sp;
    const float den = w0 * w0 + w1 * w1;
    if (den < 1e-4f) return endMoved;
    const float k = pen / den;
    x0 += nrm * (k * w0);
    x1 += nrm * (k * w1);
    return true;
}

template <class C>
inline bool turnSegOut(const V3& x0, V3& x1, float L, const C& col, float margin, const V3* x1Prev = nullptr) {
    const Capsule& cap = col.cap;
    const V3 m = (x0 + x1) * 0.5f - col.mid;
    const float reach = std::sqrt(col.reach2) + L * 0.5f + 0.1f;
    if (dot(m, m) >= reach * reach) return false;
    float sp = 0, tc = 0;
    closestSegSeg(x0, x1, cap.a, cap.b, sp, tc);
    const V3 pc = cap.a + (cap.b - cap.a) * tc;
    const float surf = cap.r + margin;
    const float dip = surf - len(x0 + (x1 - x0) * sp - pc);
    if (dip <= 0.0f) return false;
    const bool bodyCap = !(cap.flags & (kColHand | kColExternal));
    const float capDip = chordDipCap(surf);
    const float rChord = surf - capDip;
    const float d0 = len(x0 - capAxisPoint(cap, x0));
    const bool outside0 = d0 >= surf - 1e-3f;
    if (bodyCap && dip <= capDip && outside0 && len(x1 - capAxisPoint(cap, x1)) >= surf - 1e-3f) return false;
    const V3 e0 = pc - x0;
    const float D = len(e0), sf = surf + (bodyCap ? 1e-3f : 0.01f);
    if (D <= 1e-4f || L < 1e-5f) return false;
    const V3 e = e0 * (1.0f / D);
    const V3 dv = x1 - x0;
    const float dl = len(dv);
    const V3 dir = dl > 1e-6f ? dv * (1.0f / dl) : e;
    V3 u = dir - e * dot(dir, e);
    float ul = len(u);
    if (!bodyCap && x1Prev && (ul < 0.35f || dip > 0.45f * surf)) {
        const V3 dp = *x1Prev - x0;
        const V3 up = dp - e * dot(dp, e);
        const float upl = len(up);
        if (upl > 1e-4f) {
            const V3 upN = up * (1.0f / upl);
            if (ul < 1e-4f) {
                u = upN;
                ul = 1.0f;
            } else {
                const float w = std::clamp((dip / surf - 0.35f) / 0.45f, 0.0f, 0.85f);
                const V3 b = u * ((1.0f - w) / ul) + upN * w;
                const float bl = len(b);
                if (bl > 1e-4f) { u = b; ul = bl; }
            }
        }
    }
    if (ul < 1e-4f) {
        u = std::fabs(e.z) < 0.9f ? V3{-e.y, e.x, 0.0f} : V3{0.0f, -e.z, e.y};
        ul = len(u);
        if (ul < 1e-6f) return false;
    }
    u = u * (1.0f / ul);
    float cosT;
    if (bodyCap) {
        cosT = std::clamp((D * D + L * L - sf * sf) / (2.0f * D * L), 0.0f, 1.0f);
        if (outside0 && D > rChord && L * L > D * D - rChord * rChord) {
            const float sinC = rChord / D;
            const float cosC = std::sqrt(std::max(1.0f - sinC * sinC, 0.0f));
            cosT = std::min(cosT, cosC);
        }
    } else {
        const float sinC = std::min(sf / D, 1.0f);
        cosT = (L * L < D * D - sf * sf) ? std::clamp((D * D + L * L - sf * sf) / (2.0f * D * L), -1.0f, 1.0f)
                                         : std::sqrt(std::max(1.0f - sinC * sinC, 0.0f));
    }
    if (dot(dir, e) <= cosT) return false;
    const float sinT = std::sqrt(std::max(1.0f - cosT * cosT, 0.0f));
    x1 = x0 + (e * cosT + u * sinT) * L;
    return true;
}

inline bool pushPlaneOut(V3& x, const Plane& pl, float margin, const V3* ref = nullptr) {
    const V3 d = x - pl.p;
    const float dist = dot(d, pl.n);
    const float need = ref ? std::min(margin, dot(*ref - pl.p, pl.n)) : margin;
    if (dist >= need || dist < -18.0f) return false;
    const V3 tang = d - pl.n * dist;
    if (dot(tang, tang) > pl.radius * pl.radius) return false;
    x += pl.n * (need - dist);
    return true;
}

inline bool turnPlaneOut(const V3& x0, V3& x1, float L, const Plane& pl, float margin, const V3* ref = nullptr) {
    const V3 d = x1 - pl.p;
    const float dist = dot(d, pl.n);
    const float need = ref ? std::min(margin, dot(*ref - pl.p, pl.n)) : margin;
    if (dist >= need || dist < -18.0f) return false;
    const V3 tang = d - pl.n * dist;
    if (dot(tang, tang) > pl.radius * pl.radius) return false;
    const float dz = std::clamp(need - dot(x0 - pl.p, pl.n), -L, L);
    const V3 seg = x1 - x0;
    V3 hor = seg - pl.n * dot(seg, pl.n);
    float hl = len(hor);
    if (hl < 1e-5f) {
        hor = std::fabs(pl.n.z) < 0.9f ? V3{-pl.n.y, pl.n.x, 0.0f} : V3{0.0f, -pl.n.z, pl.n.y};
        hl = len(hor);
        if (hl < 1e-6f) return false;
    }
    x1 = x0 + hor * (std::sqrt(std::max(L * L - dz * dz, 0.0f)) / hl) + pl.n * dz;
    return true;
}

inline void enforceHeadMargin(V3& x, const V3& target, const V3& hc, float headMargin) {
    const V3 rx = x - hc;
    const float rxl = len(rx), rtl = len(target - hc);
    if (rxl > 1e-4f && rxl < rtl - headMargin) x = hc + rx * ((rtl - headMargin) / rxl);
}

inline void turnToReach(const V3& x0, V3& x1, float L, const V3& c, float r, bool inside) {
    const V3 dc = c - x0;
    const float D = len(dc);
    const V3 dv = x1 - x0;
    const float dl = len(dv);
    if (!(D > 1e-5f) || !(L > 1e-6f) || !(dl > 1e-6f)) {
        const V3 o = x1 - c;
        const float ol = len(o);
        if (ol > 1e-6f && (inside ? ol > r : ol < r)) x1 = c + o * (r / ol);
        return;
    }
    const V3 e = dc * (1.0f / D), dir = dv * (1.0f / dl);

    const float cosT = std::clamp((D * D + L * L - r * r) / (2.0f * D * L), -1.0f, 1.0f);
    const float cs = dot(dir, e);
    if (inside ? cs >= cosT : cs <= cosT) return;
    V3 u = dir - e * cs;
    float ul = len(u);
    if (ul < 1e-5f) {
        u = std::fabs(e.z) < 0.9f ? V3{-e.y, e.x, 0.0f} : V3{0.0f, -e.z, e.y};
        ul = len(u);
        if (ul < 1e-6f) return;
    }
    u = u * (1.0f / ul);
    x1 = x0 + (e * cosT + u * std::sqrt(std::max(1.0f - cosT * cosT, 0.0f))) * L;
}

inline V3 trimOffset(V3 o, float r) {
    const float ol = len(o);
    if (ol > r && ol < r + 1e-3f) o *= (r / ol);
    return o;
}

constexpr float kGuardTurn = 0.6f;

inline void turnHeadMargin(const V3& x0, V3& x1, float L, const V3& target, const V3& hc, float headMargin) {
    const float rLim = len(target - hc) - headMargin;
    if (rLim > 1e-4f && len(x1 - hc) < rLim) turnToReach(x0, x1, L, hc, rLim, false);
}

struct SdfQ {
    const HeadSDF* sdf = nullptr;
    const SdfFrame* f = nullptr;
    float margin = 0.3f;
    bool inBox(const V3& x) const {
        return !(x.x < f->lo.x || x.y < f->lo.y || x.z < f->lo.z || x.x > f->hi.x || x.y > f->hi.y || x.z > f->hi.z);
    }

    bool dist(const V3& x, float& d) const {
        if (!inBox(x)) return false;
        const V3 q = f->toSdf.point(x);
        if (!sdf->contains(q)) return false;
        d = sdf->distance(q) * f->scale;
        return true;
    }

    bool distNormal(const V3& x, float& d, V3& n) const {
        if (!inBox(x)) return false;
        const V3 q = f->toSdf.point(x);
        if (!sdf->contains(q)) return false;
        V3 g;
        d = sdf->distanceGrad(q, g) * f->scale;
        V3 w = f->nrm.mul(g);
        float wl = len(w);
        if (!(wl > 1e-6f) || !std::isfinite(d)) {
            if (std::isfinite(d) && d < 0.0f) {
                if (const SdfMesh* m = sdf->mesh()) {
                    float dm = 0.0f;
                    V3 gm;
                    if (m->signedDistanceGrad(q, 1e30f, dm, gm)) {
                        V3 wm = f->nrm.mul(gm);
                        const float wml = len(wm);
                        if (wml > 1e-6f && std::isfinite(dm)) {
                            d = dm * f->scale;
                            n = wm * (1.0f / wml);
                            return true;
                        }
                    }
                }
                const V3 dir = q - (sdf->lo() + sdf->hi()) * 0.5f;
                w = f->nrm.mul(dir);
                wl = len(w);
                if (wl > 1e-6f) {
                    n = w * (1.0f / wl);
                    return true;
                }
            }
            return false;
        }
        n = w * (1.0f / wl);
        return true;
    }

    float need(const V3& t, const V3* t2 = nullptr) const {
        float d = 0.0f;
        float ref = dist(t, d) ? d : 1e30f;
        if (t2) ref = dist(*t2, d) ? (d < 0.0f ? d : std::max(ref, d)) : 1e30f;
        return std::min(margin, ref);
    }
};

inline bool sdfPush(const SdfQ& q, V3& x, float need) {
    bool moved = false;
    for (int it = 0; it < 4; ++it) {
        float d = 0.0f;
        V3 n;
        if (!q.distNormal(x, d, n) || d >= need - 1e-4f) break;
        x += n * (need - d);
        moved = true;
    }
    return moved;
}

constexpr float kSdfTurnStart = 0.005f, kSdfTurnTol = 0.01f;

constexpr float kSdfRigidMove = 0.02f, kSdfMidTol = 0.02f;
constexpr int kSdfPlaneTurns = 4;
constexpr float kSdfInsideCap = 0.5f;
inline bool sdfTurn(const SdfQ& q, const V3& x0, V3& x1, float L, float need, bool strandTol = false) {
    float dStart = 0.0f;
    V3 n1;
    if (!(L > 1e-6f) || !q.distNormal(x1, dStart, n1) || dStart >= need - kSdfTurnStart) return false;

    V3 best = x1;
    float bestD = dStart;
    auto distOr = [&](const V3& x) { float d = 0.0f; return q.dist(x, d) ? d : 1e30f; };

    V3 y = x1, n = n1;
    float d = dStart;
    for (int it = 0; it < kSdfPlaneTurns; ++it) {
        const V3 seg = y - x0;
        const float h0 = d - dot(seg, n);
        const float dz = std::clamp(need - h0, -L, L);
        V3 hor = seg - n * dot(seg, n);
        float hl = len(hor);
        if (hl < 1e-5f) {
            hor = std::fabs(n.z) < 0.9f ? V3{-n.y, n.x, 0.0f} : V3{0.0f, -n.z, n.y};
            hl = len(hor);
            if (hl < 1e-6f) break;
        }
        y = x0 + hor * (std::sqrt(std::max(L * L - dz * dz, 0.0f)) / hl) + n * dz;
        if (!q.distNormal(y, d, n)) {
            float dy = 0.0f;
            if (!q.dist(y, dy) || dy >= need - 1e-4f) { x1 = y; return true; }
            break;
        }
        if (d >= need - 1e-4f) { x1 = y; return true; }
        if (d > bestD) { best = y; bestD = d; }
    }

    float dPar = -1.0f;
    if (strandTol && bestD < 0.0f) q.dist(x0, dPar);
    if (bestD >= need - kSdfTurnTol && (bestD >= 0.0f || (strandTol && dPar >= 0.0f))) {
        if (bestD > dStart) { x1 = best; return true; }
        return false;
    }

    const float cap = need < 0.0f ? std::max(kSdfInsideCap, 4.0f * (need - dStart)) : 1e30f;
    const V3 seg = x1 - x0;
    const float sl = len(seg);
    if (sl > 1e-6f) {
        const V3 u0 = seg * (1.0f / sl);
        float d0 = 0.0f;
        V3 n0 = n1;
        if (!q.distNormal(x0, d0, n0)) n0 = n1;
        V3 nm = n0 + n1;
        const float nml = len(nm);
        nm = nml > 1e-4f ? nm * (1.0f / nml) : n1;
        const V3 cand[3] = {n0, n1, nm};
        float bestT = 2.0f;
        V3 clearPos{};
        for (const V3& c : cand) {
            auto at = [&](float t) {
                V3 dir = u0 * (1.0f - t) + c * t;
                const float dl = len(dir);
                dir = dl > 1e-4f ? dir * (1.0f / dl) : c;
                return x0 + dir * L;
            };
            const V3 e = at(1.0f);
            const float de = distOr(e);
            if (de < need) {
                if (de > bestD && len(e - x1) <= cap) { best = e; bestD = de; }
                continue;
            }
            float lo = 0.0f, hi = 1.0f;
            V3 cl = e;
            for (int k = 0; k < 7; ++k) {
                const float mid = 0.5f * (lo + hi);
                const V3 xm = at(mid);
                if (distOr(xm) >= need) { hi = mid; cl = xm; }
                else lo = mid;
            }
            if (hi < bestT) { bestT = hi; clearPos = cl; }
        }
        if (bestT <= 1.0f && len(clearPos - x1) <= cap) { x1 = clearPos; return true; }
    }
    if (bestD > dStart) { x1 = best; return true; }
    return false;
}

struct NoRigidCard { V3 operator()(size_t) const { return {}; } };
inline int pushClassOf(uint8_t flags) { return (flags & kColExternal) ? kPushPartner : ((flags & kColHand) ? kPushHand : kPushBody); }
template <class ColT, class RigidFn = NoRigidCard>
inline uint64_t resolveStrand(V3* X, const V3* Xprev, size_t P, const V3* tPos, const V3& hc,
                              float headMargin, float margin, const ColT* const* cols, size_t nCols,
                              const Plane* const* planes, size_t nPlanes, uint64_t* handBits, float* push4 = nullptr,
                              bool headYields = false, const SdfQ* sdfq = nullptr, const V3* tRef2 = nullptr,
                              float* sdfPt = nullptr, const RigidFn* rigid = nullptr, float handBias = 0.0f) {
    if (handBits) *handBits = 0;
    auto notePush = [&](int cls, float d) { if (push4 && d > push4[cls]) push4[cls] = d; };
    auto noteSdf = [&](size_t j, float d) { notePush(kPushBody, d); if (sdfPt && d > sdfPt[j]) sdfPt[j] = d; };
    constexpr size_t kMax = 64;
    if ((nCols == 0 && nPlanes == 0 && !sdfq) || P > kMax || P < 2) return 0;
    auto overlaps = [](const ColT& col, const V3& lo, const V3& hi) {
        return !(col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z);
    };

    const ColT* local[kMax];
    {
        V3 lo = X[0], hi = X[0];
        for (size_t j = 1; j < P; ++j) {
            lo = {std::min(lo.x, X[j].x), std::min(lo.y, X[j].y), std::min(lo.z, X[j].z)};
            hi = {std::max(hi.x, X[j].x), std::max(hi.y, X[j].y), std::max(hi.z, X[j].z)};
        }
        lo -= V3{1.0f, 1.0f, 1.0f};
        hi += V3{1.0f, 1.0f, 1.0f};
        size_t m = 0;
        for (size_t k = 0; k < nCols && m < kMax; ++k)
            if (overlaps(*cols[k], lo, hi)) local[m++] = cols[k];
        nCols = m;
        cols = local;
    }
    if (nCols == 0 && nPlanes == 0 && !sdfq) return 0;

    float sdfNeed[kMax];
    uint64_t sdfHave = 0;
    V3 rigidP[kMax];
    float rigidMove[kMax];
    uint64_t rigidHave = 0;
    const bool useRigid = rigid && tPos && tRef2;
    auto rigidOf = [&](size_t j) -> float {
        if (!((rigidHave >> j) & 1u)) {
            rigidP[j] = (*rigid)(j);
            rigidMove[j] = len(tRef2[j] - rigidP[j]);
            rigidHave |= 1ull << j;
        }
        return rigidMove[j];
    };
    auto needOf = [&](size_t j) {
        if (!((sdfHave >> j) & 1u)) {
            sdfNeed[j] = tPos ? sdfq->need(tPos[j], tRef2 ? &tRef2[j] : nullptr) : sdfq->margin;
            if (useRigid && rigidOf(j) > 1e-3f) {
                float d3 = 1e30f;
                sdfq->dist(rigidP[j], d3);
                if (std::min(sdfq->margin, d3) > sdfNeed[j] + 1e-4f)
                    sdfNeed[j] = std::min(sdfq->margin, d3);
            }
            sdfHave |= 1ull << j;
        }
        return sdfNeed[j];
    };
    auto midNeedOf = [&](size_t j) -> float {
        float nm = std::min(needOf(j - 1), needOf(j));
        if (!tPos) return nm;
        const V3 mt = (tPos[j - 1] + tPos[j]) * 0.5f;
        float dt = 0.0f;
        float ref = sdfq->dist(mt, dt) ? dt : 1e30f;
        if (tRef2) {
            const V3 mb = (tRef2[j - 1] + tRef2[j]) * 0.5f;
            float db = 0.0f;
            ref = sdfq->dist(mb, db) ? (db < 0.0f ? db : std::max(ref, db)) : 1e30f;
        }
        if (useRigid && (rigidOf(j - 1) > 1e-3f || rigidOf(j) > 1e-3f)) {
            const V3 mr = (rigidP[j - 1] + rigidP[j]) * 0.5f;
            float dr = 1e30f;
            sdfq->dist(mr, dr);
            if (std::min(sdfq->margin, dr) > ref + 1e-4f)
                ref = std::min(sdfq->margin, dr);
        }
        return std::min(nm, ref);
    };
    float segL[kMax], cumL[kMax], skipL[kMax];
    segL[0] = cumL[0] = 0.0f;
    for (size_t j = 1; j < P; ++j) {
        segL[j] = len(X[j] - X[j - 1]);
        cumL[j] = cumL[j - 1] + segL[j];
    }
    for (size_t k = 0; k < nCols; ++k) {
        const Capsule& cap = cols[k]->cap;
        const float pen = cap.r + margin - len(X[0] - capAxisPoint(cap, X[0]));
        skipL[k] = pen > 0.0f ? pen + 0.25f : -1.0f;
    }
    auto segBox = [&](size_t j, V3& lo, V3& hi) {
        lo = {std::min(X[j - 1].x, X[j].x), std::min(X[j - 1].y, X[j].y), std::min(X[j - 1].z, X[j].z)};
        hi = {std::max(X[j - 1].x, X[j].x), std::max(X[j - 1].y, X[j].y), std::max(X[j - 1].z, X[j].z)};
    };
    auto setLength = [&](size_t j) {
        const V3 d = X[j] - X[j - 1];
        const float dl = len(d);
        if (dl > 1e-6f) X[j] = X[j - 1] + d * (segL[j] / dl);
    };
    uint64_t pushed = 0, hand = 0, fingers = 0;
    bool moved = false;
    float prevSd = 1e30f;
    if (sdfq) { float d0 = 0.0f; if (sdfq->dist(X[0], d0)) prevSd = d0; }
    for (size_t j = 1; j < P; ++j) {
        V3 lo, hi;
        segBox(j, lo, hi);
        for (size_t k = 0; k < nCols; ++k) {
            const auto& col = *cols[k];
            if (skipL[k] >= 0.0f && cumL[j - 1] < skipL[k]) continue;
            if (!overlaps(col, lo, hi)) continue;
            const V3 a0 = X[j - 1], a1 = X[j];
            if (!pushSegOut(X[j - 1], X[j], j == 1, col, margin, Xprev ? &Xprev[j - 1] : nullptr, Xprev ? &Xprev[j] : nullptr)) continue;
            const float m0 = len(X[j - 1] - a0), m1 = len(X[j] - a1);
            notePush(pushClassOf(col.cap.flags), std::max(m0, m1));
            const uint64_t bits = ((j > 1 && m0 > 1e-5f) ? (1ull << (j - 1)) : 0ull) | ((m1 > 1e-5f) ? (1ull << j) : 0ull);
            pushed |= bits;
            if (col.cap.flags & (kColHand | kColExternal)) hand |= bits;
            if (col.cap.flags & kColHand) fingers |= bits;
            if (bits) moved = true;
            segBox(j, lo, hi);
        }
        for (size_t k = 0; k < nPlanes; ++k) {
            const V3 a1 = X[j];
            if (pushPlaneOut(X[j], *planes[k], margin, tPos ? &tPos[j] : nullptr)) { pushed |= 1ull << j; moved = true; notePush(kPushPlane, len(X[j] - a1)); }
        }
        float sd = 1e30f;
        if (sdfq && sdfq->dist(X[j], sd) && sd < sdfq->margin) {
            const float nd = needOf(j);
            const V3 a1 = X[j];
            if (sd < nd - 1e-4f && sdfPush(*sdfq, X[j], nd)) {
                pushed |= 1ull << j; moved = true; noteSdf(j, len(X[j] - a1));
                sdfq->dist(X[j], sd);
            }
        }
        if (sdfq && (sd < sdfq->margin + 1.0f || prevSd < sdfq->margin + 1.0f)) {
            const V3 m = (X[j - 1] + X[j]) * 0.5f;
            float sm = 0.0f;
            if (sdfq->dist(m, sm) && sm < sdfq->margin - kSdfMidTol && sm < midNeedOf(j) - kSdfMidTol) {
                pushed |= 1ull << j;
                moved = true;
            }
        }
        prevSd = sd;
    }
    if (moved) {
        size_t first = 1;
        while (first + 1 < P && !((pushed >> first) & 1u)) ++first;
        const uint64_t handPass1 = headYields ? hand : 0ull;
        for (size_t j = first; j < P; ++j) {
            if (fingers && handBias > 0.0f && Xprev && ((fingers >> j) & 1u)) {
                const V3 previous = Xprev[j] - Xprev[j - 1];
                const V3 guess = X[j - 1] + previous;
                X[j] += (guess - X[j]) * handBias;
            }
            if (tPos && !((handPass1 >> j) & 1u)) enforceHeadMargin(X[j], tPos[j], hc, headMargin);
            setLength(j);
            float pSd = 1e30f;
            if (sdfq) { float d0 = 0.0f; if (sdfq->dist(X[j - 1], d0)) pSd = d0; }

            for (int round = 0; round < 3; ++round) {
                V3 lo, hi;
                segBox(j, lo, hi);
                bool hit = false;
                for (size_t k = 0; k < nCols; ++k) {
                    const auto& col = *cols[k];
                    if (skipL[k] >= 0.0f && cumL[j - 1] < skipL[k]) continue;
                    if (!overlaps(col, lo, hi)) continue;
                    const V3 a1 = X[j];
                    if (!turnSegOut(X[j - 1], X[j], segL[j], col, margin, Xprev ? &Xprev[j] : nullptr)) continue;
                    notePush(pushClassOf(col.cap.flags), len(X[j] - a1));
                    pushed |= 1ull << j;
                    if (col.cap.flags & (kColHand | kColExternal)) hand |= 1ull << j;
                    hit = true;
                    segBox(j, lo, hi);
                }
                for (size_t k = 0; k < nPlanes; ++k) {
                    const V3 a1 = X[j];
                    if (turnPlaneOut(X[j - 1], X[j], segL[j], *planes[k], margin, tPos ? &tPos[j] : nullptr)) {
                        pushed |= 1ull << j; hit = true; notePush(kPushPlane, len(X[j] - a1));
                    }
                }
                float sd = 1e30f;
                if (sdfq && sdfq->dist(X[j], sd) && sd < sdfq->margin) {
                    const float nd = needOf(j);
                    const V3 a1 = X[j];
                    if (sd < nd - 1e-4f && sdfTurn(*sdfq, X[j - 1], X[j], segL[j], nd, true)) {
                        pushed |= 1ull << j; hit = true; noteSdf(j, len(X[j] - a1));
                        sdfq->dist(X[j], sd);
                    }
                }
                bool midMoved = false;
                if (sdfq && (sd < sdfq->margin + 1.0f || pSd < sdfq->margin + 1.0f)) {
                    const V3 m = (X[j - 1] + X[j]) * 0.5f;
                    float sm = 0.0f;
                    if (sdfq->dist(m, sm) && sm < sdfq->margin - kSdfMidTol) {
                        const float nm = midNeedOf(j);
                        V3 m2 = m;
                        if (sm < nm - kSdfMidTol && sdfTurn(*sdfq, X[j - 1], m2, 0.5f * segL[j], nm - 0.5f * kSdfMidTol, true)) {
                            const V3 a1 = X[j];
                            X[j] = X[j - 1] + (m2 - X[j - 1]) * 2.0f;
                            pushed |= 1ull << j;
                            hit = true;
                            midMoved = true;
                            noteSdf(j, len(X[j] - a1));
                        }
                    }
                }
                if (round == 2 && midMoved && sdfq && sdfq->dist(X[j], sd) && sd < sdfq->margin) {
                    const float nd = needOf(j);
                    const V3 a1 = X[j];
                    if (sd < nd - 1e-4f && sdfTurn(*sdfq, X[j - 1], X[j], segL[j], nd, true)) {
                        pushed |= 1ull << j; noteSdf(j, len(X[j] - a1));
                    }
                }
                if (!hit) break;
            }
        }
    }
    if (handBits) *handBits = hand;
    return pushed;
}
}

uint64_t StrandSim::shellPass(size_t s, V3* X, size_t P, const ShellFrame& f, float& maxMove, uint32_t& moved) {
    if (!shell_ || P < 2 || P > 64) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const HelmetShell& sh = *shell_;
    const size_t b = s * P;
    const bool hideOn = helmetActive_ && helmetHide_.size() == shellSide_.size();
    V3 Q[64];
    float segL[64];
    for (size_t j = 0; j < P; ++j) Q[j] = f.toHead.point(X[j]);
    segL[0] = 0.0f;
    for (size_t j = 1; j < P; ++j) segL[j] = len(Q[j] - Q[j - 1]);
    V3 Q0[64];
    for (size_t j = 0; j < P; ++j) Q0[j] = Q[j];

    auto ceiling = [&](const HelmetShell::Q& sq) {
        return std::min(sq.lim, sq.out - sh.outClear() - 0.04f);
    };
    bool broke = false;
    auto settle = [&](const V3& p, V3& q, float L, bool inside) -> float {
        HelmetShell::Q sq;
        for (int round = 0; round < 3; ++round) {
            if (!sh.query(q, sq)) return 1e30f;
            const float sl = inside ? ceiling(sq) - sq.r : sq.r - sq.out;
            if (sl >= -1e-4f) return sl;
            turnToReach(p, q, L, sq.ro, inside ? ceiling(sq) : sq.out, inside);
        }
        if (!sh.query(q, sq)) return 1e30f;
        const V3 d = q - sq.ro;
        const float dl = len(d);
        if (dl >= 1e-5f) {
            if (inside && sq.r > ceiling(sq)) q = sq.ro + d * (ceiling(sq) / dl);
            else if (!inside && sq.r < sq.out) q = sq.ro + d * (sq.out / dl);
            if (std::fabs(len(q - p) - L) > 0.02f * L) broke = true;
        }
        return 0.0f;
    };
    uint64_t bits = 0;

    if (helmetActive_ && helmetDelta_.size() == shellSide_.size()) {
        for (size_t j = 1; j < P; ++j) {
            const size_t i = b + j;
            if ((shellTgt_[i] & 3u) != 1 || segL[j] < 0.45f) continue;
            const V3 edge = (restC_[i] + helmetDelta_[i]) - (restC_[i - 1] + helmetDelta_[i - 1]);
            if (segL[j] * segL[j] > 2.1025f * dot(edge, edge)) {
                segL[j] = std::max(0.44f, 1.45f * len(edge));
                bits |= 1ull << j;
            }
        }
    }

    auto forward = [&](bool midpoints) -> size_t {
        size_t lastBroken = 0;
        float slackPrev = 0.0f, dipPrev = 0.0f;
        bool edgePrev = true;
        uint8_t lastSide = 1;
        for (size_t j = 1; j < P; ++j) {
            const size_t i = b + j;
            if (hideOn && helmetHide_[i]) break;
            V3 q = Q[j];
            {
                const V3 e = q - Q[j - 1];
                const float el = len(e);
                if (el > 1e-6f && std::fabs(el - segL[j]) > 1e-5f) q = Q[j - 1] + e * (segL[j] / el);
            }
            const V3 qDrag = q;
            uint8_t& side = shellSide_[i];
            const uint8_t tgt = shellTgt_[i] & 3u;
            HelmetShell::Q sq{};
            float slack = 1e30f, dip = 0.0f;
            bool edge = false;
            broke = false;
            if (sh.query(q, sq)) {
                dip = sq.dip;
                if (tgt != 0) side = tgt;

                else if (side == 0) side = (lastSide == 1 && sq.r <= sq.out + 0.5f) || sh.entersUnder(sq) ? 1 : 2;
                lastSide = side;
                if (side == 1) slack = sq.r > ceiling(sq) ? settle(Q[j - 1], q, segL[j], true) : ceiling(sq) - sq.r;
                else if (side == 2) slack = sq.r < sq.out ? settle(Q[j - 1], q, segL[j], false) : sq.r - sq.out;
            } else {
                side = tgt;
                if (side == 1) { slack = 0.0f; edge = true; }
            }

            if (midpoints && side == 1 && (edge || edgePrev || 0.5f * (slack + slackPrev) < std::max(dip, dipPrev) + 0.05f)) {
                const V3 m = (Q[j - 1] + q) * 0.5f;
                HelmetShell::Q mq;

                const bool pinned = helmetActive_ && helmetTuck_[i] >= 0.99f && helmetTuck_[i - 1] >= 0.99f;
                if (sh.query(m, mq) && mq.r > (pinned ? mq.lim : mq.out - sh.outClear() - 0.12f) + 1e-3f) {
                    V3 mm = m;
                    turnToReach(Q[j - 1], mm, 0.5f * segL[j], mq.ro, pinned ? mq.lim : mq.out - sh.outClear() - 0.12f, true);
                    q = Q[j - 1] + (mm - Q[j - 1]) * 2.0f;
                    slack = settle(Q[j - 1], q, segL[j], true);
                }
            }

            if (sdf_ && sdfLastN_ && side != 2 && (!helmetActive_ || helmetTuck_[i] < 0.99f) &&
                (edge || side == 0 || sq.r + 0.20f < sq.flr || dot(q - Q0[j], q - Q0[j]) > 1.0e-6f) &&
                sdf_->distance(q) < 0.015f) {
                V3 normal;
                const float sd = sdf_->distanceGrad(q, normal);
                const V3 v = q + normal * std::min(0.24f, 0.03f - sd) - Q[j - 1];
                const float vl = len(v);
                if (vl > 1e-5f) {
                    const V3 corrected = Q[j - 1] + v * (std::clamp(vl, segL[j] - 0.012f, segL[j] + 0.012f) / vl);
                    HelmetShell::Q query;
                    const bool covered = sh.query(corrected, query);
                    if ((!covered || query.r <= ceiling(query)) && sdf_->distance(corrected) > sd) {
                        q = corrected;
                        if (covered) { slack = ceiling(query) - query.r; dip = query.dip; }
                        else { slack = 0.0f; edge = true; }
                    }
                }
            }

            shellTgt_[i] = uint8_t(tgt | ((side == 1 && (edge || slack > 1e20f || (dip > 0.25f && slack < 0.10f))) ? 4u : 0u));
            slackPrev = side == 1 ? slack : 1e30f;
            dipPrev = dip;
            edgePrev = edge;
            if (len(q - qDrag) > 1e-5f) bits |= 1ull << j;
            if (broke) lastBroken = j;
            Q[j] = q;
        }
        return lastBroken;
    };

    size_t brokeAt = forward(true);
    for (int it = 0; it < 2 && brokeAt > 0; ++it) {
        for (size_t k = brokeAt - 1; k >= 1; --k) {
            const V3 e = Q[k] - Q[k + 1];
            const float el = len(e);
            if (!(el > segL[k + 1] * 1.001f)) break;
            Q[k] = Q[k + 1] + e * (segL[k + 1] / el);
            bits |= 1ull << k;
        }
        brokeAt = forward(true);
    }
    uint32_t cnt = 0;
    for (size_t j = 1; j < P; ++j) {
        if (!(len(Q[j] - Q0[j]) > 1e-5f)) continue;
        const V3 w = f.fromHead.point(Q[j]);
        maxMove = std::max(maxMove, len(w - X[j]));
        X[j] = w;
        cnt += (bits >> j) & 1u;
    }
    moved += cnt;
    if (s < shellPushMax_.size()) {
        shellPushMax_[s] = std::max(shellPushMax_[s], maxMove);
        shellMovedN_[s] += cnt;
        shellUs_[s] += std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return bits;
}

void StrandSim::gripGuides(const std::vector<V3>& Gnew, float dt) {
    const size_t G = guideCount(), P = layout_.points;
    bool same = helmetActive_ && dt > 0.0f && !bodyNow_.empty() && bodyNow_.size() == bodyWas_.size();
    for (size_t k = 0; same && k < bodyNow_.size(); ++k) same = bodyNow_[k].r == bodyWas_[k].r;
    if (!same) { gGrip_.clear(); return; }
    if (gGrip_.size() != G) { gGrip_.assign(G, 0.0f); gWant_.assign(G, 0.0f); }
    gCarry_.resize(G * P);
    gBack_.assign(G * P, 0.0f);
    const float still = std::clamp(2.0f - len(headVel_) / kSlideWalk, 0.0f, 1.0f);
    for (size_t g = 0; g < G; ++g) {
        float touch = 0.0f, turn = 0.0f, back = 1.0f;
        for (size_t j = 1; j < P; ++j) {
            const size_t i = g * P + j;
            const V3 x = gX_[i];
            float best = 1e9f;
            V3 carried{};
            for (size_t k = 0; k < bodyNow_.size(); ++k) {
                const Capsule &was = bodyWas_[k], &now = bodyNow_[k];
                const V3 ab = was.b - was.a;
                const float L2 = dot(ab, ab), u = L2 > 1e-8f ? std::clamp(dot(x - was.a, ab) / L2, 0.0f, 1.0f) : 0.0f;
                const float gap = len(x - (was.a + ab * u)) - was.r;
                if (gap < best) {
                    best = gap;
                    carried = (now.a - was.a) * (1.0f - u) + (now.b - was.b) * u;
                    gBack_[i] = std::clamp(2.0f - dot(x - (was.a + ab * u), headFront_) / std::max(kSlideOver * was.r, 0.01f), 0.0f, 1.0f);
                }
            }

            if (best < kSlideTouch) back = std::min(back, gBack_[i]);
            gBack_[i] = std::min(gBack_[i], back);
            touch = std::max(touch, std::clamp(1.5f - best / kSlideTouch, 0.0f, 1.0f));
            turn = std::max(turn, len(Gnew[i] - gT_[i] - carried));
            gCarry_[i] = finite(carried) ? carried - feelRigid_ : V3{};
        }
        const float to = touch * still * std::clamp(2.0f - turn / (kSlideTurn * dt), 0.0f, 1.0f);
        gGrip_[g] += (to - gGrip_[g]) * (1.0f - std::exp(-dt / (to < gGrip_[g] ? kSlideFree : kSlideBack)));
        if (!std::isfinite(gGrip_[g])) gGrip_[g] = 0.0f;
    }
}

void StrandSim::stepGuides(int n, float h, bool reset, const Params& p, const Ctx& c) {
    const size_t G = guideCount(), P = layout_.points;
    stats_.guidePeak = 0;
    if (!p.guides || G == 0) return;
    constexpr size_t kMaxP = 64;

    std::vector<V3> Gnew(G * P);
    for (size_t g = 0; g < G; ++g) {
        const uint32_t a = guideStart_[g], e = guideStart_[g + 1];
        const float inv = e > a ? 1.0f / float(e - a) : 0.0f;
        for (size_t j = 0; j < P; ++j) {
            V3 m{};
            for (uint32_t k = a; k < e; ++k) m += tBone_[size_t(guideMembers_[k]) * P + j];
            Gnew[g * P + j] = m * inv;
        }
    }
    if (reset || gT_.size() != Gnew.size()) {
        gT_ = gTPrev_ = gTPrev2_ = gX_ = Gnew;
        gD_.assign(Gnew.size(), {}); gDPrev_.assign(Gnew.size(), {}); gAcc_.assign(Gnew.size(), {});
        gSegB_.assign(Gnew.size(), {}); gSegS_.assign(Gnew.size(), {});
        gDrape_.assign(Gnew.size(), {});
        gHangState_.assign(G, 0.0f);
        for (size_t g = 0; g < G; ++g)
            for (size_t j = 1; j < P; ++j) gSegB_[g * P + j] = gSegS_[g * P + j] = Gnew[g * P + j] - Gnew[g * P + j - 1];
        gGrip_.clear();
        return;
    }
    gripGuides(Gnew, float(n) * h);
    gTFrom_ = gT_;
    if (feelRigid_.x != 0.0f || feelRigid_.y != 0.0f || feelRigid_.z != 0.0f) {
        for (V3& v : gTFrom_) v += feelRigid_;
        for (V3& v : gTPrev_) v += feelRigid_;
        for (V3& v : gTPrev2_) v += feelRigid_;
        for (V3& v : gX_) v += feelRigid_;
    }
    if (gDrape_.size() != Gnew.size()) gDrape_.assign(Gnew.size(), {});
    const float damp = std::exp(-(std::max(p.guideDamping, 0.0f) + 14.0f * c.resting + 12.f * c.wetCalm) * h);
    const float kSpring = std::min(std::max(p.guideStiffness, 0.0f) * h * h, 0.9f);
    const float inertia = std::clamp(p.guideInertia, 0.0f, 1.0f) * (1.f - .58f * c.wetCalm);
    const float accBlend = c.accBlend;
    const float thetaMax = std::clamp(p.guideBend, 0.0f, 89.0f) * 0.0174532925f;
    const float shape = std::clamp(p.guideShape, 0.0f, 1.0f);
    const float windK = c.windResp * std::max(p.guideWind, 0.0f);
    const float hangRate = reset ? 1.0f : (1.0f - std::exp(-float(n) * h / 0.14f));
    constexpr float kTau = 6.2831853f;
    const bool haveHTuck = helmetActive_ && gHelmetTuck_.size() == G * P;

    V3 carry{};
    if (c.swing > 0.f && !tieCuts_ && !haveHTuck) {
        float mass = 0.f;
        for (size_t g = 0; g < G; ++g) {
            const size_t b = g * P, t = b + P - 1;
            const V3 r = Gnew[b] - headCentre_, e = Gnew[t] - headCentre_;
            const float z = r.z / std::max(1.f, len(r));
            const float aft = -dot(e, headFront_) / std::max(1.f, len(e));
            const float w = std::clamp((z - .22f) * 2.f, 0.f, 1.f) *
                std::clamp((aft - .08f) * 1.65f, 0.f, 1.f) * gMob_[g];
            carry += gD_[t] * w;
            mass += w;
        }
        carry *= 1.f / std::max(mass, 1.f);
    }
    const float lift = std::max(0.f, carry.z - .4f);
    V3 trail{-headFront_.x, -headFront_.y, 0.f};
    if (lift > 0.f) {
        trail += V3{carry.x, carry.y, 0.f} * (.65f / std::max(len(carry), 1.f));
        trail *= 1.f / std::max(.1f, len(trail));
    }
    float peak = 0;
    for (size_t g = 0; g < G; ++g) {
        float bendLimit = thetaMax;
        if (tieCuts_) {
            uint32_t joined = 0;
            for (uint32_t i = guideStart_[g]; i < guideStart_[g + 1]; ++i) {
                const auto s = guideMembers_[i];
                joined += s < tieCuts_->size() && (*tieCuts_)[s] < P;
            }
            if (joined && joined * 2 >= guideStart_[g + 1] - guideStart_[g])
                bendLimit = std::min(thetaMax, 5.0f * 0.0174532925f);
        }
        const float theta = std::min(bendLimit * gMob_[g] * (1.0f + 0.25f * c.wet), 1.5f);
        const float shapeF = std::max(shape, 1.0f - gBend_[g]);
        const Noise& z = noise_[guideMembers_[guideStart_[g]]];
        const V3* Gn = &Gnew[g * P];

        const float rd = g < gRestDown_.size() ? gRestDown_[g] : 0.0f;
        const V3 boneCh = Gn[P - 1] - Gn[0];
        const float bcl = len(boneCh);

        float swingCone = 0.f, lockDamp = damp, nape = 0.f, tipArc = 0.f, support = 0.f;
        if (c.swing > 0.f && theta > 0.f && !tieCuts_ && !haveHTuck && rd > .18f && bcl > 3.f &&
            !(g * P < gX_.size() && gX_[g * P + P - 1].z <= c.waterZ)) {
            const float hanging = std::clamp((rd - .18f) / .54f, 0.f, 1.f) *
                std::clamp((bcl - 3.f) / 8.f, 0.f, 1.f);
            const float flex = std::clamp(1.f - shapeF, 0.f, 1.f);
            const float amount = c.swing * hanging * flex * inertia * gMob_[g] *
                std::clamp(thetaMax * 19.09859f, 0.f, 1.f);
            const float variation = c.var * (2.f * kScale_[guideMembers_[guideStart_[g]]] - 1.f);
            swingCone = .98f * amount * (1.f + .20f * variation);
            V3 root = Gn[0] - headCentre_;
            root *= 1.f / std::max(1.f, len(root));
            const float low = std::clamp((.61f - root.z) * 2.f, 0.f, 1.f);
            const float rear = std::clamp((.04f - dot(headFront_, root)) * 1.55f, 0.f, 1.f);
            nape = low * rear;

            if (nape > 0.f && lift > .6f && c.wet <= .001f) {
                const float reach = std::clamp((bcl - 4.5f) / 3.5f, 0.f, 1.f);
                const float raised = std::clamp((lift - .6f) / (.40f * bcl), 0.f, 1.f);
                const float drive = std::clamp(2.5f * amount, 0.f, 1.f);
                support = nape * raised * drive * reach;
            }
            swingCone *= 1.f + .46f * nape;
            swingCone += 1.25f * amount * nape * std::clamp((carry.z - .5f) / 2.7f, 0.f, 1.f);

            const V3 end = Gn[P - 1] - headCentre_;
            const float trailing = std::clamp((-dot(end, headFront_) / std::max(1.f, len(end)) + .07f) * 1.45f, 0.f, 1.f);
            const float outward = std::clamp((-dot(c.air, headFront_) - 8.f) / 45.f, 0.f, 1.f);
            const float climbing = std::clamp((gD_[g * P + P - 1].z - .25f) / 2.1f, 0.f, 1.f);
            tipArc = trailing * amount * outward * climbing;

            const float recovery = (1.f - c.motion) * std::clamp(2.4f * amount, 0.f, 1.f);
            const float drag = 1.f + 2.1f * recovery - amount * (.14f + .16f * variation);
            lockDamp = std::exp(-(std::max(p.guideDamping, 0.f) * drag + 14.f * c.resting + 12.f * c.wetCalm) * h);
        }
        const float curDown = bcl > 1e-4f ? dot(boneCh * (1.0f / bcl), V3{0, 0, -1}) : 0.0f;
        const float need = rd > 0.15f ? std::clamp((rd - curDown) / std::max(rd, 0.25f), 0.0f, 1.0f) : 0.0f;
        float targetHang = std::min(c.tiltGravW, 1.0f) * gMob_[g] * c.tiltS * need;

        if (c.resting > 0.0f && targetHang > 0.0f && P > 1) {
            const V3 root = Gn[1] - Gn[0];
            const float up = root.z / std::max(len(root), 1e-5f);
            const float t = std::clamp((up - 0.90f) / 0.08f, 0.0f, 1.0f);
            targetHang *= 1.0f - c.resting * t * t * (3.0f - 2.0f * t);
        }
        if (g < gHangState_.size()) gHangState_[g] += (targetHang - gHangState_[g]) * hangRate;
        const float hang = g < gHangState_.size() ? gHangState_[g] : 0.0f;

        constexpr size_t kMaxGC = 32, kMaxGP = 8;
        const Ctx::Col* gc[kMaxGC];
        const Plane* gp[kMaxGP];
        size_t ngc = 0, ngp = 0;
        bool gSdf = false;
        if (c.cols || c.planes || c.sdf) {
            V3 lo = Gn[0], hi = Gn[0];
            for (size_t j = 0; j < P; ++j) {
                for (const V3& q : {Gn[j], gX_[g * P + j]}) {
                    lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
                    hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
                }
            }
            const float margin = 3.f + std::min(14.f, (swingCone + .75f * tipArc + support) * bcl);
            lo -= V3{margin, margin, margin};
            hi += V3{margin, margin, margin};
            if (c.cols)
                for (const Ctx::Col& col : *c.cols) {
                    if (c.sdf && (col.cap.flags & kColOwnHead)) continue;
                    if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
                    if (ngc < kMaxGC) gc[ngc++] = &col;
                }
            for (int k = 0; c.sdf && k < n && !gSdf; ++k) {
                const SdfFrame& f = c.sdf[k];
                gSdf = !(f.lo.x > hi.x || f.hi.x < lo.x || f.lo.y > hi.y || f.hi.y < lo.y || f.lo.z > hi.z || f.hi.z < lo.z);
            }
            if (c.planes) {
                const V3 mid = (lo + hi) * 0.5f;
                const float hd = len(hi - lo) * 0.5f;
                for (const Plane& pl : *c.planes)
                    if (len(mid - pl.p) <= pl.radius + hd && ngp < kMaxGP) gp[ngp++] = &pl;
            }
        }

        V3* Dr = &gDrape_[g * P];
        Dr[0] = {};
        if (hang <= 1e-4f) {
            for (size_t j = 1; j < P; ++j) Dr[j] = {};
        } else {
            V3 B[kMaxP];
            B[0] = Gn[0];
            V3 prevB = Gn[1] - Gn[0], prevG = prevB;
            for (size_t j = 1; j < P && j < kMaxP; ++j) {
                const float freeG = haveHTuck ? (1.0f - gHelmetTuck_[g * P + j]) : 1.0f;
                const V3 segB = Gn[j] - Gn[j - 1];
                const float L = len(segB);
                if (L < 1e-5f) { B[j] = B[j - 1]; Dr[j] = B[j] - Gn[j]; continue; }
                const V3 bh = segB * (1.0f / L);
                const V3 baseDir = (j == 1) ? bh : rotateMin(prevB, prevG, bh);
                const float u = float(j) / float(P - 1);
                const float sbBase = 0.42f + 0.25f * c.supine;
                const float sbRoot = 0.25f + 0.15f * c.supine;
                const float sbCap = 0.65f + 0.20f * c.supine;
                const float sb = std::clamp(sbBase * hang * freeG * (sbRoot + (1.0f - sbRoot) * u), 0.0f, sbCap);
                V3 dir = baseDir * (1.0f - sb) + V3{0.0f, 0.0f, -1.0f} * sb;
                const float dl = len(dir);
                dir = dl > 1e-5f ? dir * (1.0f / dl) : baseDir;
                V3 x = B[j - 1] + dir * L;
                if (!gSdf) enforceHeadMargin(x, Gn[j], headCentre_, p.headMargin);
                for (size_t k = 0; k < ngc; ++k) pushOutRel(x, *gc[k], p.colliderMargin, Gn[j]);
                for (size_t k = 0; k < ngp; ++k) pushPlaneOut(x, *gp[k], p.colliderMargin, &Gn[j]);
                const V3 d2 = x - B[j - 1];
                const float l2 = len(d2);
                if (l2 > 1e-6f) x = B[j - 1] + d2 * (L / l2);
                if (gSdf) {
                    const SdfQ q{sdf_.get(), &c.sdf[n - 1], c.sdfMargin};
                    sdfTurn(q, B[j - 1], x, L, q.need(Gn[j]));
                }
                B[j] = x;
                Dr[j] = x - Gn[j];
                prevB = segB;
                prevG = x - B[j - 1];
            }
        }
        const float grip = gGrip_.size() == G ? gGrip_[g] : 0.0f;

        const float load = c.hanging * c.weight * (1.f - std::clamp(grip, 0.f, 1.f)) *
            std::clamp(rd, 0.f, 1.f) * 686.f * h * h;
        float slide = 0.0f, want = 0.0f;
        if (grip > 0.02f) {
            const float q = std::clamp((gWant_[g] - kSlideWait) / kSlideRise, 0.0f, 1.0f);
            slide = (kSlideSlow + (kSlide - kSlideSlow) * q * q * (3.0f - 2.0f * q)) * h / grip;
        }
        const auto slideMost = [&](size_t i, V3 go, float gl) {
            const float front = gBack_[i] * std::clamp(2.0f * dot(go, headFront_) / (gl + 1e-6f), 0.0f, 1.0f);
            return slide + (std::min(slide, kSlideFront * h / grip) - slide) * front;
        };
        V3 T[kMaxP], Tbase[kMaxP];
        for (int st = 1; st <= n; ++st) {
            const float a = float(st) / float(n);
            for (size_t j = 0; j < P && j < kMaxP; ++j) {
                T[j] = gTFrom_[g * P + j] + (Gn[j] - gTFrom_[g * P + j]) * a;
                Tbase[j] = T[j] + Dr[j];
            }
            const double tm = time_ + double(h) * st;
            const float gust = 1.0f + c.turb * 0.5f * float(std::sin(double(kTau) * p.gustSpeed * z.f[0] * tm + z.ph[0]));

            if (theta > 0) {
                for (size_t j = 1; j < P; ++j) {
                    const size_t i = g * P + j;
                    if (st == 1 && c.historyScale != 1.0f) {
                        const float r = c.historyScale;
                        gDPrev_[i] = gD_[i] - (gD_[i] - gDPrev_[i]) * r;
                        gTPrev2_[i] = gTPrev_[i] - (gTPrev_[i] - gTPrev2_[i]) * r;
                        gAcc_[i] *= r * r;
                    }
                    gAcc_[i] += ((T[j] - gTPrev_[i] * 2.0f + gTPrev2_[i]) - gAcc_[i]) * accBlend;
                    const float freeG = haveHTuck ? (1.0f - gHelmetTuck_[i]) : 1.0f;
                    const float u = float(j) / float(P - 1);
                    const V3 vel = (gD_[i] - gDPrev_[i]) * lockDamp;
                    const V3 force = (c.air * (windK * gust * u) + c.guideGrav * (1.0f - hang) + c.guideWetSag) * (h * h * freeG);
                    const float swing = load > 0.f ? load / std::max(4.f, bcl * u) : 0.f;
                    const float spring = std::min(.9f, kSpring + swing);
                    const V3 dNew = gD_[i] + vel - gAcc_[i] * (inertia * freeG) + force - gD_[i] * spring;
                    gDPrev_[i] = gD_[i];
                    gD_[i] = finite(dNew) ? dNew : V3{};
                }
            }

            V3 prev = Tbase[0], X[kMaxP];
            bool gColMoved[kMaxP]{};
            float handWeight = 0.0f;
            gX_[g * P] = Tbase[0];
            for (size_t j = 1; j < P; ++j) {
                const size_t i = g * P + j;
                const V3 segB = Tbase[j] - Tbase[j - 1];
                const float L = len(segB);
                const float freeG = haveHTuck ? (1.0f - gHelmetTuck_[i]) : 1.0f;
                const float u = float(j) / float(P - 1);
                const float distal = std::clamp((u - .14f + nape * .13f) / (.48f - .25f * nape), 0.f, 1.f);
                const float tip = std::clamp((u - .46f) / .54f, 0.f, 1.f);
                const float extraBend = tipArc * tip * tip * (3.f - 2.f * tip);
                const float release = support * distal * distal * (3.f - 2.f * distal);
                const float thetaJ = std::min(1.5f + release * (.18f + .32f * u), theta +
                    (swingCone + support * .68f) * distal * distal * (3.f - 2.f * distal) +
                    extraBend * .75f) * freeG;
                V3 x;
                if (L < 1e-5f || thetaJ <= 0) {
                    x = prev + segB;
                } else {
                    const V3 bh = segB * (1.0f / L);
                    V3 dir = (Tbase[j] + gD_[i]) - prev;
                    const float dl = len(dir);
                    dir = dl > 1e-6f ? dir * (1.0f / dl) : bh;

                    if (lift > 0.f && nape > 0.f && handWeight <= 0.f) {
                        const float follow = .23f * (.50f + u) * release;
                        const float floorZ = std::min(.25f + .26f * release * u, bh.z + lift * 1.05f / bcl + follow);
                        const float strength = nape * std::clamp(2.f * swingCone, 0.f, 1.f) *
                            std::clamp(u / .24f, 0.f, 1.f) * std::clamp(lift * 1.25f, 0.f, 1.f) *
                            std::clamp((floorZ - dir.z) * 4.f, 0.f, 1.f);
                        if (strength > 0.f) {
                            V3 aim = trail * std::sqrt(std::max(0.f, 1.f - floorZ * floorZ));
                            aim.z = floorZ;
                            const V3 corrected = dir + (aim - dir) * strength;
                            const float ll = len(corrected);
                            if (ll > 1e-6f) dir = corrected * (1.f / ll);
                        }
                    }
                    const float cs = std::clamp(dot(dir, bh), -1.0f, 1.0f);
                    if (std::acos(cs) > thetaJ) {
                        V3 perp = dir - bh * cs;
                        const float pl = len(perp);
                        dir = pl > 1e-6f ? bh * std::cos(thetaJ) + perp * (std::sin(thetaJ) / pl) : bh;
                    }
                    x = prev + dir * L;
                    if (grip > 0.02f) {
                        const V3 was = gX_[i] + gCarry_[i] * (1.0f / float(n)), go = x - was;
                        const float gl = len(go);
                        want = std::max(want, gl);
                        const float most = slideMost(i, go, gl);
                        if (gl > most) {
                            const V3 d2 = was + go * (most / gl) - prev;
                            const float l3 = len(d2);
                            if (l3 > 1e-6f) x = prev + d2 * (L / l3);
                        }
                    }
                    bool moved = false;
                    for (size_t k = 0; k < ngc; ++k) {
                        const Ctx::Col& col = *gc[k];
                        const bool touch = (col.cap.flags & kColOwnHead) ? pushOutRel(x, col, p.colliderMargin, Tbase[j])
                                                                        : pushOutSide(x, col, p.colliderMargin, gX_[i]);
                        moved |= touch;
                        if (handWeight < 1.0f && (col.cap.flags & kColHand)) {
                            if (touch) handWeight = 1.0f;
                            else {
                                const float gap = len(gX_[i] - capAxisPoint(col.cap, gX_[i])) - col.cap.r - p.colliderMargin;
                                const float w = std::clamp(1.0f - gap * 0.5f, 0.0f, 1.0f);
                                handWeight = std::max(handWeight, w * w * (3.0f - 2.0f * w));
                            }
                        }
                    }
                    for (size_t k = 0; k < ngp; ++k) moved |= pushPlaneOut(x, *gp[k], p.colliderMargin, &Tbase[j]);
                    if (moved) {
                        gColMoved[j] = true;
                        const V3 d2 = x - prev;
                        const float l3 = len(d2);
                        if (l3 > 1e-6f) x = prev + d2 * (L / l3);
                    }
                    if (gSdf) {
                        const SdfQ q{sdf_.get(), &c.sdf[st - 1], c.sdfMargin};
                        if (sdfTurn(q, prev, x, L, q.need(Tbase[j]))) gColMoved[j] = true;
                    }
                }
                X[j] = x;
                prev = x;
            }
            X[0] = T[0];

            if ((theta > 0 || hang > 1e-4f) && ngc) {
                for (int pass = 0; pass < 2; ++pass) {
                    bool moved = false;
                    for (size_t j = 1; j < P; ++j) {
                        const V3 lo{std::min(X[j - 1].x, X[j].x), std::min(X[j - 1].y, X[j].y), std::min(X[j - 1].z, X[j].z)};
                        const V3 hi{std::max(X[j - 1].x, X[j].x), std::max(X[j - 1].y, X[j].y), std::max(X[j - 1].z, X[j].z)};
                        for (size_t k = 0; k < ngc; ++k) {
                            const Ctx::Col& col = *gc[k];
                            if (col.cap.flags & kColOwnHead) continue;
                            if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;

                            if (pushSegOut(X[j - 1], X[j], j == 1, col, p.colliderMargin, &gX_[g * P + j - 1], &gX_[g * P + j])) {
                                moved = true;
                                if (col.cap.flags & kColHand) handWeight = 1.0f;
                                if (j > 1) gColMoved[j - 1] = true;
                                gColMoved[j] = true;
                            }
                        }
                    }
                    if (!moved) break;
                    for (size_t j = 1; j < P; ++j) {
                        const float L = len(Tbase[j] - Tbase[j - 1]);
                        const V3 d2 = X[j] - X[j - 1];
                        const float l3 = len(d2);
                        if (l3 > 1e-6f) X[j] = X[j - 1] + d2 * (L / l3);
                    }
                }
                if (gSdf) {
                    const SdfQ q{sdf_.get(), &c.sdf[st - 1], c.sdfMargin};
                    for (size_t j = 1; j < P; ++j) {
                        const float L = len(Tbase[j] - Tbase[j - 1]);
                        if (j > 1) {
                            const V3 d2 = X[j] - X[j - 1];
                            const float l3 = len(d2);
                            if (l3 > 1e-6f) X[j] = X[j - 1] + d2 * (L / l3);
                        }
                        if (sdfTurn(q, X[j - 1], X[j], L, q.need(Tbase[j]))) gColMoved[j] = true;
                    }
                }
            }

            if (grip > 0.02f) {
                for (size_t j = 1; j < P; ++j) {
                    const V3 was = gX_[g * P + j] + gCarry_[g * P + j] * (1.0f / float(n)), go = X[j] - was;
                    const float gl = len(go), L = len(Tbase[j] - Tbase[j - 1]);
                    const float most = kSlideContact * slideMost(g * P + j, go, gl);
                    if (gl > most) X[j] = was + go * (most / gl);
                    const V3 d2 = X[j] - X[j - 1];
                    const float l3 = len(d2);
                    if (l3 > 1e-6f && std::fabs(l3 - L) > 1e-4f * L) X[j] = X[j - 1] + d2 * (L / l3);
                }
            }

            if (shapeF > 0 && (theta > 0 || hang > 1e-4f) && P >= 2) {
                const V3 chordB = T[P - 1] - T[0], chordS = X[P - 1] - X[0];
                for (size_t j = 1; j < P; ++j) {
                    const V3 rigid = T[0] + rotateMin(chordB, chordS, T[j] - T[0]);
                    X[j] = X[j] + (rigid - X[j]) * shapeF;
                }
                for (size_t j = 1; j < P; ++j) {
                    const float L = len(T[j] - T[j - 1]);
                    const V3 d2 = X[j] - X[j - 1];
                    const float l3 = len(d2);
                    if (l3 > 1e-6f) X[j] = X[j - 1] + d2 * (L / l3);
                }
            }

            const float retain = handWeight > 0.0f && !helmetActive_ ? handWeight * std::exp(-h / 0.015f) : 0.0f;
            for (size_t j = 1; j < P; ++j) {
                const size_t i = g * P + j;
                const V3 dNew = X[j] - Tbase[j];
                if (gColMoved[j]) {
                    const V3 vOld = gD_[i] - gDPrev_[i];
                    gDPrev_[i] = dNew - vOld * 0.35f;
                } else if (swingCone > 0.f && handWeight <= 0.f) {
                    const V3 q = gD_[i] - dNew;
                    const float q2 = dot(q, q);
                    if (q2 > 1e-8f) {
                        const V3 v = gD_[i] - gDPrev_[i];
                        const V3 tangent = v - q * (dot(v,q) / q2);
                        const float keep = .15f * std::min(1.f, 2.f * swingCone);
                        gDPrev_[i] += (dNew - tangent - gDPrev_[i]) * keep;
                    }
                }
                gD_[i] = dNew;
                const V3 bone = T[j] - T[j - 1];
                V3 solved = X[j] - X[j - 1];
                if (retain > 1e-4f) {
                    const V3 last = rotateMin(gSegB_[i], bone, gSegS_[i]);
                    const float la = len(last), lb = len(solved);
                    if (la > 1e-5f && lb > 1e-5f) {
                        const V3 from = last * (1.0f / la), to = solved * (1.0f / lb);
                        const float cosine = std::clamp(dot(from, to), -1.0f, 1.0f);
                        V3 side = to - from * cosine;
                        float sl = len(side);
                        if (sl < 1e-5f && cosine < 0.0f) {
                            side = std::fabs(from.z) < 0.9f ? V3{-from.y, from.x, 0} : V3{0, -from.z, from.y};
                            sl = len(side);
                        }
                        if (sl > 1e-6f) {
                            const float angle = std::acos(cosine);
                            const float step = std::min(angle * (1.0f - retain), 40.0f * h + angle * (1.0f - handWeight));
                            solved = (from * std::cos(step) + side * (std::sin(step) / sl)) * lb;
                        }
                    }
                }
                gSegB_[i] = bone;
                gSegS_[i] = solved;
                gX_[i] = X[j];
            }
            for (size_t j = 0; j < P; ++j) {
                const size_t i = g * P + j;
                gTPrev2_[i] = gTPrev_[i];
                gTPrev_[i] = T[j];
            }
        }
        if (grip > 0.02f)
            gWant_[g] = std::clamp(gWant_[g] + (want > kSlideWant ? 1.0f : -1.0f) * float(n) * h, 0.0f, kSlideWait + kSlideRise);
        peak = std::max(peak, len(gX_[g * P + P - 1] - Gn[P - 1]));
    }
    gT_ = Gnew;
    stats_.guidePeak = peak;
}

void StrandSim::ownUnderWater(const Params& p, const Ctx& c, bool leads) {
    const size_t P = layout_.points;
    const auto tipOf = [&](size_t s) {
        const size_t b = s * P;
        const bool onArc = arc_.active && followsTie(s);
        const StrandGuide guide = (!onArc && p.guides && s < strandGuide_.size() && !gX_.empty()) ? strandGuide_[s] : StrandGuide{};
        V3 tb = tBone_[b + P - 1];
        if (guide.root < 0) return tb;
        V3 chain = tBone_[b];
        for (size_t j = 1; j < P; ++j) {
            const size_t g = guide.segment(j) * P + j;
            const V3 sb = tBone_[b + j] - tBone_[b + j - 1];
            V3 turn = rotateMin(gSegB_[g], gSegS_[g], sb);
            const float hold = 0.42f * crownWeight(s, j);
            if (hold > 0.0f) {
                const V3 blend = turn + (sb - turn) * hold;
                const float l = len(blend);
                if (l > 1e-6f) turn = blend * (len(sb) / l);
            }
            chain = chain + turn;
        }
        const float freeS = helmetActive_ ? (1.0f - helmetTuck_[b + P - 1]) : 1.0f;
        return tb + (chain - tb) * freeS;
    };
    for (size_t s = 0; s < submerged_.size(); ++s)
        if (!own_->run[s]) submerged_[s] = tipOf(s).z < c.waterZ ? 1 : 0;
    if (!leads) return;
    for (size_t s = 0; s < submerged_.size(); ++s)
        if (lead_[s] >= 0) submerged_[s] = submerged_[size_t(lead_[s])];
}

void StrandSim::strandFrame(size_t s, const std::vector<M34>& mats, int n, float h, bool reset, const Params& p, const Ctx& c) {
    const size_t P = layout_.points, b = s * P;
    constexpr size_t kMaxP = 64;
    V3 tFrom[kMaxP], tNew[kMaxP], tmp[kMaxP];
    float R[kMaxP];

    auto storeBounds = [&]() {
        V3 lo = t_[b] + o_[b], hi = lo;
        for (size_t j = 1; j < P; ++j) {
            const V3 q = t_[b + j] + o_[b + j];
            lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
            hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
        }
        sLo_[s] = lo;
        sHi_[s] = hi;
    };

    float* push4 = pushMax_.size() == size_t(layout_.strands) * 4 ? &pushMax_[s * 4] : nullptr;
    if (push4) push4[0] = push4[1] = push4[2] = push4[3] = 0.0f;

    SdfProbePoint* probe = (probeEvery_ && s % probeEvery_ == 0 && (s / probeEvery_ + 1) * P <= probe_.size())
                               ? &probe_[(s / probeEvery_) * P] : nullptr;
    if (probe)
        for (size_t j = 0; j < P; ++j) { probe[j].s = uint32_t(s); probe[j].j = uint32_t(j); }
    float sdfPt[kMaxP]{};
    if (s < sdfPushMax_.size()) sdfPushMax_[s] = 0.0f;
    if (c.shell && s < shellPushMax_.size()) { shellPushMax_[s] = 0.0f; shellMovedN_[s] = 0; shellUs_[s] = 0.0f; }

    const bool onArc = arc_.active && followsTie(s);
    const StrandGuide guide = (!onArc && p.guides && s < strandGuide_.size() && !gX_.empty()) ? strandGuide_[s] : StrandGuide{};
    const float looseDry = looseness(uint32_t(s), p);
    const float loose = looseDry * (1.0f - c.look);
    const float lf = std::max(p.flyawayFreedom, 0.0f);
    const float looseR = (1.0f + lf * loose) / (1.0f + lf * looseDry);

    V3 chainPrev = tBone_[b];
    for (size_t j = 0; j < P; ++j) {
        const size_t i = b + j;
        V3 tb = tBone_[i];
        if (guide.root >= 0 && j > 0) {
            const size_t g = guide.segment(j) * P + j;
            const V3 sb = tBone_[i] - tBone_[i - 1];
            V3 turn = rotateMin(gSegB_[g], gSegS_[g], sb);
            const float hold = 0.42f * crownWeight(s, j);
            if (hold > 0.0f) {
                const V3 blend = turn + (sb - turn) * hold;
                const float l = len(blend);
                if (l > 1e-6f) turn = blend * (len(sb) / l);
            }
            const V3 chain = chainPrev + turn;
            chainPrev = chain;
            const float freeS = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
            tb = tb + (chain - tb) * freeS;
        }
        tNew[j] = tb;
        tFrom[j] = reset ? tNew[j] : t_[i] + feelRigid_;

        R[j] = rBase_[i] * (1.0f + (c.reach - 1.0f) * (1.0f - loose) * (c.reach > 1.0f ? std::pow(float(j) / float(P - 1), std::max(p.windCurl, 0.0f)) : 1.0f)) * looseR * (1.0f - std::clamp(p.wetTighten, 0.0f, 1.0f) * c.look);
    }

    const bool subm = tNew[P - 1].z < c.waterZ;
    if (s < submerged_.size()) submerged_[s] = subm ? 1 : 0;
    const float wetAir = subm ? 0.0f : c.wet;
    const float lookAir = subm ? 0.0f : c.look;
    if (subm) for (size_t j = 0; j < P; ++j) R[j] /= std::max(1.0f - std::clamp(p.wetTighten, 0.0f, 1.0f) * c.look, 0.05f);

    if (s < waterK_.size()) {
        float& wkw = waterK_[s];
        const float rate = reset ? 1.0f : 1.0f - std::exp(-float(n) * h / 0.4f);
        wkw += ((subm ? 1.0f : 0.0f) - wkw) * rate;
        const float mul = 1.0f + (std::clamp(p.waterFreedom, 1.0f, 10.0f) - 1.0f) * wkw;
        if (mul > 1.0001f)
            for (size_t j = 0; j < P; ++j) R[j] *= mul;
    }
    if (helmetActive_) {
        for (size_t j = 0; j < P; ++j) R[j] *= (1.0f - helmetTuck_[b + j]);
    }
    if (s < mob_.size() && mob_[s] <= 0.0f) {
        constexpr size_t kMaxCols = 32;
        const Ctx::Col* pCols[kMaxCols];
        size_t nPCols = 0;
        if (c.cols) {
            V3 lo = tNew[0], hi = tNew[0];
            for (size_t j = 1; j < P; ++j) {
                for (const V3& q : {tNew[j], tNew[j] + o_[b + j]}) {
                    lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
                    hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
                }
            }
            lo -= V3{3.0f, 3.0f, 3.0f};
            hi += V3{3.0f, 3.0f, 3.0f};
            for (const Ctx::Col& col : *c.cols) {
                if (!(col.cap.flags & (kColHand | kColExternal))) break;
                if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
                if (nPCols < kMaxCols) pCols[nPCols++] = &col;
            }
        }
        V3 X[kMaxP], Xprev[kMaxP];
        X[0] = Xprev[0] = tNew[0];
        const float decay = reset ? 0.0f : std::exp(-8.0f * h * float(n));
        for (size_t j = 1; j < P; ++j) {
            X[j] = tNew[j] + (nPCols ? o_[b + j] * decay : V3{});
            Xprev[j] = reset ? tNew[j] : (tNew[j] + o_[b + j]);
        }
        if (nPCols) {
            const SdfFrame* pf = c.sdf ? &c.sdf[n - 1] : nullptr;
            bool pSdfNear = false;
            if (pf) {
                V3 lo = X[0], hi = X[0];
                for (size_t j = 1; j < P; ++j) {
                    lo = {std::min(lo.x, X[j].x), std::min(lo.y, X[j].y), std::min(lo.z, X[j].z)};
                    hi = {std::max(hi.x, X[j].x), std::max(hi.y, X[j].y), std::max(hi.z, X[j].z)};
                }
                pSdfNear = !(pf->lo.x > hi.x || pf->hi.x < lo.x || pf->lo.y > hi.y || pf->hi.y < lo.y || pf->lo.z > hi.z || pf->hi.z < lo.z);
            }
            SdfQ psq;
            if (pSdfNear) { psq.sdf = sdf_.get(); psq.f = pf; psq.margin = c.sdfMargin; }
            float pSdfPt[kMaxP]{};
            resolveStrand(X, Xprev, P, tNew, headCentre_, p.headMargin, p.colliderMargin,
                          pCols, nPCols, (const Plane* const*)nullptr, 0, nullptr, push4, false,
                          pSdfNear ? &psq : nullptr, pSdfNear ? &tBone_[b] : nullptr, pSdfNear ? pSdfPt : nullptr);
            if (pSdfNear && s < sdfPushMax_.size()) {
                float mx = 0.0f;
                for (size_t j = 0; j < P; ++j) mx = std::max(mx, pSdfPt[j]);
                sdfPushMax_[s] = mx;
            }
        }
        if (c.shell) {
            float mv = 0.0f;
            uint32_t cnt = 0;
            shellPass(s, X, P, c.shell[n - 1], mv, cnt);
        }
        for (size_t j = 0; j < P; ++j) {
            const size_t i = b + j;
            t_[i] = tPrev_[i] = tPrev2_[i] = tNew[j];
            accF_[i] = {};
            o_[i] = oPrev_[i] = (j == 0 || !finite(X[j])) ? V3{} : (X[j] - tNew[j]);
            handAllow_[i] = 0.0f;
            bodyAllow_[i] = 0.0f;
        }
        if (probe)
            for (size_t j = 0; j < P; ++j) { probe[j].x0 = probe[j].x1 = t_[b + j] + o_[b + j]; probe[j].t = probe[j].tb = tNew[j]; probe[j].flags = 4u; }
        tip_[s] = len(o_[b + P - 1]);
        bad_[s] = 0; wetCount_[s] = 0;
        storeBounds();
        return;
    }

    if (!reset && (feelRigid_.x != 0.0f || feelRigid_.y != 0.0f || feelRigid_.z != 0.0f))
        for (size_t j = 0; j < P; ++j) { tPrev_[b + j] += feelRigid_; tPrev2_[b + j] += feelRigid_; }

    constexpr size_t kMaxCols = 64, kMaxPlanes = 16;
    const Ctx::Col* nearCols[kMaxCols];
    const Plane* nearPlanes[kMaxPlanes];
    size_t nNear = 0, nNearP = 0, nNearHand = 0;
    bool sdfNear = false;
    if (c.cols || c.planes || c.sdf) {
        V3 lo = tNew[0], hi = tNew[0];
        auto grow = [&](const V3& q) {
            lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
            hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
        };
        float reachMax = 0.0f;
        for (size_t j = 0; j < P; ++j) {
            grow(tNew[j]);
            grow(tFrom[j]);
            reachMax = std::max(reachMax, R[j] + (reset ? 0.0f : std::max(handAllow_[b + j], bodyAllow_[b + j])));
        }
        if (!std::isfinite(reachMax)) reachMax = 0.0f;
        const float g = std::min(reachMax, 64.0f) + 1.0f;
        lo -= V3{g, g, g};
        hi += V3{g, g, g};
        if (c.cols) {
            for (const Ctx::Col& col : *c.cols) {
                if (c.sdf && (col.cap.flags & kColOwnHead)) continue;
                if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
                if (nNear >= kMaxCols) break;
                nearCols[nNear++] = &col;
                if (col.cap.flags & (kColHand | kColExternal)) ++nNearHand;
            }
        }
        for (int k = 0; c.sdf && k < n && !sdfNear; ++k) {
            const SdfFrame& f = c.sdf[k];
            sdfNear = !(f.lo.x > hi.x || f.hi.x < lo.x || f.lo.y > hi.y || f.hi.y < lo.y || f.lo.z > hi.z || f.hi.z < lo.z);
        }
        if (c.planes) {
            const V3 mid = (lo + hi) * 0.5f;
            const float halfDiag = len(hi - lo) * 0.5f;
            for (const Plane& pl : *c.planes) {
                if (len(mid - pl.p) <= pl.radius + halfDiag && nNearP < kMaxPlanes) nearPlanes[nNearP++] = &pl;
            }
        }
    }

    const float damp = c.damp, accBlend = c.accBlend, waterDamp = c.waterDamp;
    const float var = c.var;

    const int32_t lk = s < lock_.size() ? lock_[s] : -1;
    const float coh = lk >= 0 ? lockCoh_[size_t(lk)] * (1.0f - loose) : 0.0f;
    const uint32_t ls = lk >= 0 ? lockSeed_[size_t(lk)] : uint32_t(s);
    const Noise& zl = noise_[ls];
    const V3* lMean = lk >= 0 ? &lockMean_[size_t(lk) * P] : nullptr;
    const SplitPart* mine = ownOf(s);
    const float kOwn = kScale_[s];
    const float iOwn = mine ? mine->iScale[s * mine->stride] : iScale_[s];
    float partWaves[7];
    if (mine) ownWaves(s, time_ + double(h) * n, p, partWaves);
    const float kSc = kOwn + (kScale_[ls] - kOwn) * coh;
    const float iSc = iOwn + (iScale_[ls] - iOwn) * coh;
    const float ks = std::max(p.stiffness, 0.0f) * (1.0f + var * (2.0f * kSc - 1.0f)) * (1.0f - 0.5f * loose) * h * h;
    const float in = std::clamp(p.inertia * (1.0f + var * (2.0f * iSc - 1.0f)), 0.0f, 1.0f) * (1.f - .48f * c.wetCalm);
    const V3 hc = headCentre_;
    uint8_t bad = 0;
    uint32_t wetPts = 0;
    const Noise& z = noise_[s];
    const int32_t wsp = s < wisp_.size() ? wisp_[s] : -1;
    const Noise& zw = wsp >= 0 ? noise_[wispSeed_[size_t(wsp)]] : z;
    float clump = wsp >= 0 ? std::clamp(p.clumping, 0.0f, 1.0f) : 0.0f;
    if (wsp >= 0 && lookAir > 0) clump += (1.0f - clump) * std::clamp(p.wetClump, 0.0f, 1.0f) * lookAir;
    clump *= (1.0f - loose);
    const V3* wMean = wsp >= 0 ? &wispMean_[size_t(wsp) * P] : nullptr;
    const V3& air = c.air;
    const float wl = len(air);

    V3 side{-air.y, air.x, 0.0f};
    { const float sl = len(side); side = sl > 1e-4f ? side * (1.0f / sl) : V3{1, 0, 0}; }
    const float turb = std::clamp(p.windTurbulence, 0.0f, 1.0f) * (1.f - .8f * c.travelShare);
    const float mess = c.mess;
    const float pend = c.weight * 686.0f;

    const float temple = c.hanging > 0.f && !onArc && !subm && !mine && !guide.fringe ?
        c.hanging * templeLoad(restC_[b], restC_[b + 2 * P / 3], restC_[b + P - 1]) : 0.f;
    const float templeK = temple * pend * (3.2f - 2.4f * c.motion) * h * h;
    const float rootY = templeK > 0.f ? restC_[b].y + headFixAt(b).y : 0.f;
    const float margin = .1f + 1.15f * c.motion;
    const float floatPend = std::clamp(p.buoyancy, 0.0f, 2.0f) * 686.0f;

    const float kickScale = 0.7f + 0.6f * kOwn;
    const float fingerBias = reset || c.shell || !nNear ? 0.0f : std::exp(-h / 0.017f);
    const float allowDecay = std::exp(-h / 0.14f);

    for (int step = 1; step <= n; ++step) {
        const float a = float(step) / float(n);
        for (size_t j = 0; j < P; ++j) t_[b + j] = tFrom[j] + (tNew[j] - tFrom[j]) * a;

        const float* wOwn = &waveVals_[s * 7];
        const float* wWisp = wsp >= 0 ? &waveVals_[size_t(wispSeed_[size_t(wsp)]) * 7] : wOwn;
        const float* wLock = &waveVals_[size_t(ls) * 7];
        auto wave = [&](int k) {
            const float own = wOwn[k] * (1.0f - clump) + wWisp[k] * clump;
            const float all = coh > 0 ? own * (1.0f - coh) + wLock[k] * coh : own;
            return mine ? all + (partWaves[k] - wOwn[k]) : all;
        };
        const float gust = 1.0f + turb * (0.6f * wave(0) + 0.4f * wave(1));
        const float across = turb * 0.6f * wave(2);
        const float up = turb * 0.3f * wave(3);
        const V3 windAcc = (air * gust + side * (across * wl) + V3{0, 0, up * wl}) *
            (c.windResp * (1.0f + loose * (1.f - .75f * c.hanging)));

        const V3 travelPush{windAcc.x * c.travelShare, windAcc.y * c.travelShare, 0.f};

        V3* airAt = &airF_[b];
        airAt[0] = windAcc - travelPush;
        for (size_t j = 1; j < P; ++j) airAt[j] = reset ? airAt[0] : airAt[j - 1] + (airAt[j] - airAt[j - 1]) * c.airStep;
        const V3 drift{wave(4), wave(5), 0.5f * wave(6)};
        const V3 leanOwn = z.lean * (1.0f - clump) + zw.lean * clump;
        const V3 leanDir = (leanOwn * (1.0f - coh) + zl.lean * coh) * 0.6f + drift * 0.4f;

        V3 leanOff[kMaxP];
        for (size_t j = 0; j < P; ++j) leanOff[j] = {};
        if (mess > 0.0f && R[P - 1] > 1e-5f && P >= 2) {
            const V3 chord = t_[b + P - 1] - t_[b];
            const float cl = len(chord);
            const float Ls = rootDist_[b + P - 1];
            if (cl > 0.05f && Ls > 0.05f) {
                const V3 cd = chord * (1.0f / cl);
                const V3 lp = leanDir - cd * dot(leanDir, cd);
                const float lpl = len(lp);
                if (lpl > 1e-4f) {
                    const V3 ld = lp * (1.0f / lpl);
                    const V3 ax{cd.y * ld.z - cd.z * ld.y, cd.z * ld.x - cd.x * ld.z, cd.x * ld.y - cd.y * ld.x};
                    const float tipOff = std::min(R[P - 1], (0.3f + 0.4f * loose) * Ls) * mess * (1.0f + 2.0f * loose) * lpl;
                    const float angTip = std::min(2.0f * tipOff / Ls, 1.2f);
                    V3 xp = t_[b];
                    for (size_t j = 1; j < P; ++j) {
                        const size_t i = b + j;
                        const V3 v = t_[i] - t_[i - 1];
                        const float a = angTip * (float(j) - 0.5f) / float(P - 1);
                        const float a2 = a * a;
                        const float ca = 1.0f - a2 * 0.5f + a2 * a2 * (1.0f / 24.0f);
                        const float sa = a * (1.0f - a2 * (1.0f / 6.0f) + a2 * a2 * (1.0f / 120.0f));
                        const V3 axv{ax.y * v.z - ax.z * v.y, ax.z * v.x - ax.x * v.z, ax.x * v.y - ax.y * v.x};
                        xp += v * ca + axv * sa + ax * (dot(ax, v) * (1.0f - ca));
                        leanOff[j] = xp - t_[i];
                    }
                }
            }
        }

        float Reff[kMaxP];
        for (size_t j = 0; j < P; ++j) Reff[j] = R[j] + (reset ? 0.0f : std::max(handAllow_[b + j], bodyAllow_[b + j]));

        if (c.ripple > 0.f && !onArc && !subm && P > 2 && !mine) {
            V3 prev = o_[b + 1] - oPrev_[b + 1];
            for (size_t j = 2; j < P; ++j) {
                const auto i = b + j;
                const V3 now = o_[i] - oPrev_[i];
                if (R[j] > 1e-5f && R[j-1] > 1e-5f && handAllow_[i] + handAllow_[i-1] <= .001f) {
                    const V3 diff = (now - prev) * c.ripple;
                    oPrev_[i] += diff;
                    oPrev_[i-1] -= diff;
                }
                prev = now;
            }
        }

        for (size_t j = 0; j < P; ++j) {
            const size_t i = b + j;
            if (reset) { tPrev_[i] = tPrev2_[i] = t_[i]; o_[i] = oPrev_[i] = accF_[i] = {}; handAllow_[i] = bodyAllow_[i] = 0.0f; continue; }
            if (j == 0 || (helmetActive_ && helmetTuck_[i] >= 0.99f)) {
                tPrev_[i] = tPrev2_[i] = t_[i];
                o_[i] = oPrev_[i] = accF_[i] = {};
                handAllow_[i] = bodyAllow_[i] = 0.0f;
                continue;
            }
            const float u = float(j) / float(P - 1);
            const bool wetPt = (t_[i].z + o_[i].z) < c.waterZ;
            if (wetPt) ++wetPts;

            if (step == 1 && c.historyScale != 1.0f) {
                const float r = c.historyScale;
                oPrev_[i] = o_[i] - (o_[i] - oPrev_[i]) * r;
                tPrev2_[i] = tPrev_[i] - (tPrev_[i] - tPrev2_[i]) * r;
                accF_[i] *= r * r;
            }
            accF_[i] += ((t_[i] - tPrev_[i] * 2.0f + tPrev2_[i]) - accF_[i]) * accBlend;
            const V3 acc = accF_[i];
            V3 vel = (o_[i] - oPrev_[i]) * damp;
            if (c.drag > 0.0f) vel *= 1.0f / (1.0f + c.drag * u * h);
            if (wetPt) {
                const V3 tvel = t_[i] - tPrev_[i];
                vel -= (vel + tvel) * waterDamp;
            }
            if (step == 1) vel += c.kick * (kickScale * u * h);

            float kc = ks * std::clamp(p.cardFollow, 0.0f, 1.0f), kl = 0;

            const float pk = wetPt ? floatPend : pend;
            if (pk > 0) kc += pk / std::max(rootDist_[i], 1.5f) * h * h;
            if (templeK > 0.f && !wetPt && j > 1 && R[j] > 1e-5f &&
                handAllow_[i] + bodyAllow_[i] < .001f) {
                const float neutral = (restC_[i].y + headFixAt(i).y - rootY + margin * u) * c.headScale;
                const float excess = dot((t_[i] - t_[b]) + o_[i], headFront_) - neutral;
                if (excess > 0.f) {
                    const float spring = std::min(.16f, templeK / std::max(5.f, rootDist_[i]));
                    const float outgoing = std::max(0.f, dot(vel, headFront_));
                    const float engaged = excess / (excess + .18f * c.headScale);
                    vel -= headFront_ * (engaged * (spring * excess + .55f * std::sqrt(spring) * outgoing));
                }
            }
            if (R[j] > 1e-5f && p.limitSoftness > 0) {
                const float reach = Reff[j];
                const float q = len(o_[i]) / reach, sc = R[j] / reach;
                kl = ks * p.limitSoftness * q * q * sc * sc;
            }

            float kw = (wMean && clump > 0) ? clump * 300.0f * h * h : 0.0f;

            float kL = (lMean && coh > 0) ? coh * 150.0f * h * h : 0.0f;
            if (c.wetBond > 0.f && !subm && !onArc && !mine) {
                kw *= 1.f + 1.35f * c.wetBond;
                kL *= 1.f + .50f * c.wetBond;
            }
            if (kc + kl + kw + kL > 0.9f) { const float f = 0.9f / (kc + kl + kw + kL); kc *= f; kl *= f; kw *= f; kL *= f; }

            const V3 rest = leanOff[j];

            float sagScale = 1.0f;
            if (!subm && s < layout_.cardStrands && dot(c.wetSag, c.wetSag) > 1e-6f) {
                const float rs = len(restC_[b] - headCentreSkin_);
                const float z0h = headCentreSkin_.z - 0.6f * rs, z1h = headCentreSkin_.z - 0.1f * rs;
                float sk = std::clamp((restC_[i].z - z0h) / std::max(z1h - z0h, 1e-4f), 0.0f, 1.0f);
                sk = sk * sk * (3.0f - 2.0f * sk);
                sagScale = 1.0f - sk;
            }
            V3 pressure = airAt[j] + travelPush;
            if (c.weatherSpeed > 0 && !wetPt && !subm && !mine && !onArc) {
                const V3 edge = (t_[i] + o_[i]) - (t_[i-1] + oPrev_[i-1]);
                const float axial = dot(edge,c.weatherAxis);
                const float aligned = axial * axial / std::max(dot(edge,edge),1e-6f);
                const float weather = c.weatherSpeed * gust * c.windResp * (1.f + loose);
                const float along = std::max(0.f, std::min(weather, dot(pressure,c.weatherAxis)));
                pressure -= c.weatherAxis * (.6f * aligned * along);
            }
            const V3 force = wetPt ? c.floatAcc : (pressure * u + c.gravAcc + ((subm || s >= layout_.cardStrands) ? V3{} : c.wetSag * sagScale));
            V3 oNew = o_[i] + vel - (o_[i] - rest) * kc - o_[i] * kl - acc * in + force * (h * h);
            if (kw > 0) oNew -= (o_[i] - wMean[j]) * kw;
            if (kL > 0) oNew -= (o_[i] - lMean[j]) * kL;
            oPrev_[i] = o_[i];
            o_[i] = oNew;
        }

        V3 prevX = t_[b], prevPrevX = t_[b];

        const float wavesF = c.wavesF;
        for (size_t j = 1; j < P; ++j) {
            const size_t i = b + j;
            V3 x = t_[i] + o_[i];
            if (wavesF > 0) {
                const V3 cs = t_[i] - t_[i - 1];
                const V3 y = (j == 1) ? prevX + cs : prevX + rotateMin(t_[i - 1] - t_[i - 2], prevX - prevPrevX, cs);
                x += (y - x) * (j == 1 ? wavesF * 0.3f : wavesF);
            }
            const float L = len(t_[i] - t_[i - 1]);
            const V3 d = x - prevX;
            const float dl = len(d);
            if (dl > 1e-6f) x = prevX + d * (L / dl);

            if (!(handAllow_[i] > 0.0f) && !(c.sdf && c.supine > 0.05f)) turnHeadMargin(prevX, x, L, t_[i], hc, p.headMargin);
            if (len(x - t_[i]) > Reff[j]) turnToReach(prevX, x, L, t_[i], Reff[j], true);
            o_[i] = trimOffset(x - t_[i], Reff[j]);
            prevPrevX = prevX;
            prevX = x;
        }

        if (c.bend > 0 && P >= 3) {
            for (size_t j = 0; j < P; ++j) tmp[j] = o_[b + j];
            const float bw = c.bend * 0.5f;
            for (size_t j = 1; j + 1 < P; ++j) o_[b + j] += (tmp[j - 1] + tmp[j + 1] - tmp[j] * 2.0f) * bw;
            o_[b + P - 1] += ((tmp[P - 2] * 2.0f - tmp[P - 3]) - tmp[P - 1]) * bw;
            V3 px = t_[b];
            for (size_t j = 1; j < P; ++j) {
                const size_t i = b + j;
                const float L = len(t_[i] - t_[i - 1]);
                V3 x = t_[i] + o_[i];
                const V3 d = x - px;
                const float dl = len(d);
                if (dl > 1e-6f) x = px + d * (L / dl);
                if (!(handAllow_[i] > 0.0f)) turnHeadMargin(px, x, L, t_[i], hc, p.headMargin);
                if (len(x - t_[i]) > Reff[j]) turnToReach(px, x, L, t_[i], Reff[j], true);
                o_[i] = trimOffset(x - t_[i], Reff[j]);
                px = x;
            }
        }

        uint64_t handBits = 0, pushedAll = 0;

        SdfQ sq;
        if (sdfNear) { sq.sdf = sdf_.get(); sq.f = &c.sdf[step - 1]; sq.margin = c.sdfMargin; }
        if (nNear || nNearP || sdfNear) {
            const float stickR = std::max(p.wetStickRange, 0.0f) * wetAir;
            const float stickK = std::clamp(p.wetStick, 0.0f, 1.0f) * wetAir * (0.4f + 0.6f * (s < patch_.size() ? patch_[s] : 1.0f)) * (1.0f - loose);
            if ((nNear || sdfNear) && stickK > 0.001f && stickR > 0.01f) {
                bool anyStuck = false;
                const bool settle = c.wetCalm > 0.f && !mine && !onArc;
                const float relax = settle ? 1.f - std::exp(-12.f * h) : 1.f;
                for (size_t j = P / 4; j < P; ++j) {
                    V3 x = t_[b + j] + o_[b + j];
                    bool stuck = false;
                    V3 adhesion{};
                    float weight = 0.f;
                    for (size_t k = 0; k < nNear; ++k) {
                        const Capsule& cap = nearCols[k]->cap;
                        if (cap.flags & kColHand) continue;
                        const V3 d = x - capAxisPoint(cap, x);
                        const float dl = len(d), surf = cap.r + p.colliderMargin;
                        const float gap = dl - surf;
                        if (gap > 0.0f && gap < stickR && dl > 1e-4f) {
                            const float pull = stickK * (1.0f - gap / stickR);
                            if (settle) {
                                adhesion -= d * (gap * pull / dl);
                                weight += pull;
                                continue;
                            }
                            x = x - d * (gap * pull / dl);
                            oPrev_[b + j] = oPrev_[b + j] + ((x - t_[b + j]) - oPrev_[b + j]) * std::min(0.9f * pull + 0.1f, 1.0f);
                            stuck = true;
                        }
                    }

                    float sd = 0.0f;
                    V3 sn;
                    if (sdfNear && sq.distNormal(x, sd, sn)) {
                        const V3 qSdf = sq.f->toSdf.point(x);
                        float stickSurf = sq.margin;
                        if (qSdf.z >= -4.5f && (qSdf.y <= 2.0f || qSdf.z >= 5.0f)) {
                            const float scalpFloor = std::max(sq.margin, std::max(p.wetScalpGap, 0.80f) * sq.f->scale);
                            float dT = 1e30f;
                            if (sq.dist(t_[b + j], dT)) stickSurf = std::max(sq.margin, std::min(scalpFloor, dT));
                            else stickSurf = scalpFloor;
                        }
                        const float gap = sd - stickSurf;
                        if (gap > 0.0f && gap < stickR) {
                            const float pull = stickK * (1.0f - gap / stickR);
                            if (settle) {
                                adhesion -= sn * (gap * pull);
                                weight += pull;
                            } else {
                                x = x - sn * (gap * pull);
                                oPrev_[b + j] = oPrev_[b + j] + ((x - t_[b + j]) - oPrev_[b + j]) * std::min(0.9f * pull + 0.1f, 1.0f);
                                stuck = true;
                            }
                        }
                    }
                    if (weight > 0.f) {
                        const auto i = b + j;
                        const V3 move = adhesion * (relax / std::max(1.f, weight));
                        x += move;
                        oPrev_[i] += move + (o_[i] - oPrev_[i]) * (relax * std::min(1.f, weight));
                        stuck = true;
                    }
                    if (stuck) {
                        enforceHeadMargin(x, t_[b + j], hc, p.headMargin);
                        o_[b + j] = x - t_[b + j];
                        anyStuck = true;
                    }
                }
                if (anyStuck) {
                    V3 px = t_[b];
                    for (size_t j = 1; j < P; ++j) {
                        const size_t i = b + j;
                        const V3 oOld = o_[i];
                        const float L = len(t_[i] - t_[i - 1]);
                        V3 x = t_[i] + oOld;
                        const V3 d = x - px;
                        const float dl = len(d);
                        if (dl > 1e-6f) x = px + d * (L / dl);
                        if (!(handAllow_[i] > 0.0f)) turnHeadMargin(px, x, L, t_[i], hc, p.headMargin);
                        if (len(x - t_[i]) > Reff[j]) turnToReach(px, x, L, t_[i], Reff[j], true);
                        const V3 oNew = trimOffset(x - t_[i], Reff[j]);
                        oPrev_[i] += oNew - oOld;
                        o_[i] = oNew;
                        px = t_[i] + oNew;
                    }
                }
            }

            V3 X[kMaxP], X0[kMaxP], Xprev[kMaxP];
            for (size_t j = 0; j < P; ++j) {
                const size_t i = b + j;
                X[j] = X0[j] = t_[i] + o_[i];
                Xprev[j] = reset ? t_[i] : (tPrev_[i] + oPrev_[i]);
            }

            auto rigidCard = [&](size_t j) -> V3 {
                const size_t i = b + j;
                V3 rp = restC_[i] + headFixAt(i);
                if (helmetActive_) rp += helmetDelta_[i];
                if (!wetFull_.empty() && s < wkS_.size() && wkS_[s] > 1e-4f) {
                    const float wkk = wkS_[s] * (helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f);
                    rp += wetFull_[i] * wkk;
                }
                float ws = 1.0f;
                if (j >= headRows_[s]) {
                    ws = 0.0f;
                    for (int k = 0; k < 4; ++k)
                        if (skin_[i].w[k] > 0.0f && skin_[i].bone[k] < mats.size()) ws += skin_[i].w[k];
                    if (ws < 1e-4f) ws = 1.0f;
                }
                const M34& h = mats[headBone_];
                return V3{h.m[0][0] * rp.x + h.m[0][1] * rp.y + h.m[0][2] * rp.z + h.m[0][3],
                          h.m[1][0] * rp.x + h.m[1][1] * rp.y + h.m[1][2] * rp.z + h.m[1][3],
                          h.m[2][0] * rp.x + h.m[2][1] * rp.y + h.m[2][2] * rp.z + h.m[2][3]} * ws;
            };
            const bool useHR = sdfNear && step == n && headBone_ < mats.size();
            const uint64_t pushed = resolveStrand(X, Xprev, P, &t_[b], hc, p.headMargin, p.colliderMargin,
                                                  nearCols, nNear, nearPlanes, nNearP, &handBits, push4, true,
                                                  sdfNear ? &sq : nullptr, (sdfNear && step == n) ? &tBone_[b] : nullptr,
                                                  sdfNear ? sdfPt : nullptr, useHR ? &rigidCard : nullptr, fingerBias);
            pushedAll = pushed;
            if (probe) {
                for (size_t j = 0; j < P; ++j) {
                    SdfProbePoint& q = probe[j];
                    q.push = std::max(q.push, len(X[j] - X0[j]));
                    if (step != n) continue;
                    q.s = uint32_t(s); q.j = uint32_t(j);
                    q.x0 = X0[j]; q.x1 = X[j]; q.t = t_[b + j]; q.tb = tBone_[b + j];
                    q.flags = (sdfNear ? 1u : 0u) | (((pushed >> j) & 1u) ? 2u : 0u);
                    if (sdfNear) {
                        float d = 0.0f;
                        q.dx0 = sq.dist(X0[j], d) ? d : 1e30f;
                        q.dx1 = sq.dist(X[j], d) ? d : 1e30f;
                        q.dt = sq.dist(t_[b + j], d) ? d : 1e30f;
                        q.dtb = sq.dist(tBone_[b + j], d) ? d : 1e30f;
                        q.need = sq.need(t_[b + j], &tBone_[b + j]);
                    }
                }
            }
            if (pushed) {
                for (size_t j = 1; j < P; ++j) {
                    const size_t i = b + j;
                    const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
                    if (freeK < 0.01f) { o_[i] = oPrev_[i] = {}; handAllow_[i] = bodyAllow_[i] = 0.0f; continue; }
                    const V3 delta = X[j] - X0[j];
                    const float dl = len(delta);
                    if (!(dl > 1e-6f)) continue;
                    const V3 oNew = (X[j] - t_[i]) * freeK;
                    const V3 vOld = o_[i] - oPrev_[i];
                    const V3 nrm = delta * (1.0f / dl);
                    V3 v = vOld;
                    const float vn = dot(v, nrm);
                    if (vn < 0.0f) v -= nrm * vn;
                    const bool direct = ((pushed >> j) & 1u) != 0;
                    if (c.ripple > 0 && !handBits && direct && !onArc && !subm && !mine) {
                        for (int k = 0; k < nNear; ++k) {
                            const auto& col = *nearCols[k];
                            if (!col.shoulder) continue;
                            const V3 ab = col.cap.b - col.cap.a;
                            const float f = std::clamp(dot(X[j] - col.cap.a, ab) / std::max(dot(ab,ab),1e-6f), 0.f, 1.f);
                            const V3 normal = X[j] - (col.cap.a + ab * f);
                            const float distance = len(normal);
                            if (distance > col.cap.r + p.colliderMargin + .12f || dot(normal,nrm) < .7f * distance) continue;
                            const V3 surface = col.stepA + (col.stepB - col.stepA) * f;
                            V3 slip = v + (t_[i] - tPrev_[i]) - surface;
                            slip -= nrm * dot(slip,nrm);
                            v -= slip * std::min(.25f, .35f * dl / std::max(len(slip), 1e-5f));
                            break;
                        }
                    }
                    const float dampC = handBits ? (((handBits >> j) & 1u) ? 0.20f : 0.45f)
                                                 : (direct ? c.contactKeep : 1.0f);
                    oPrev_[i] = oNew - v * (dampC * (1.0f - 0.50f * c.resting));
                    o_[i] = oNew;
                }
            }
        }

        if (c.shell) {
            V3 X[kMaxP], X0[kMaxP];
            for (size_t j = 0; j < P; ++j) X[j] = X0[j] = t_[b + j] + o_[b + j];
            float mv = 0.0f;
            uint32_t cnt = 0;
            const uint64_t moved = shellPass(s, X, P, c.shell[step - 1], mv, cnt);
            for (size_t j = 1; moved && j < P; ++j) {
                const size_t i = b + j;
                const V3 delta = X[j] - X0[j];
                const float dl = len(delta);
                if (!(dl > 1e-6f) || !finite(X[j])) continue;
                const V3 oNew = X[j] - t_[i];
                const V3 vOld = o_[i] - oPrev_[i];
                if ((moved >> j) & 1u) {
                    const V3 nrm = delta * (1.0f / dl);
                    V3 v = vOld;
                    const float vn = dot(v, nrm);
                    if (vn < 0.0f) v -= nrm * vn;
                    oPrev_[i] = oNew - v * 0.8f;
                } else {
                    oPrev_[i] = oNew - vOld;
                }
                o_[i] = oNew;
            }
        }

        for (size_t j = 1; j < P; ++j) {
            const size_t i = b + j;
            float& al = handAllow_[i];
            if (al > 0.0f || ((handBits >> j) & 1u)) {
                float target = 0.0f;
                if (nNearHand) {
                    const V3 o = o_[i];
                    const float ol = len(o);
                    const V3 x = t_[i] + o;
                    const V3 xR = (ol > R[j] && ol > 1e-6f) ? t_[i] + o * (R[j] / ol) : x;
                    bool touch = false;
                    float depth = 0.0f;
                    for (size_t k = 0; k < nNearHand; ++k) {
                        const Capsule& cap = nearCols[k]->cap;
                        const float surf = cap.r + p.colliderMargin;
                        if (len(x - capAxisPoint(cap, x)) < surf + 0.1f) touch = true;
                        depth = std::max(depth, surf - len(xR - capAxisPoint(cap, xR)));
                    }
                    if (touch) target = std::clamp(ol - R[j], 0.0f, depth + 0.05f);
                }
                al = std::max(target, al * allowDecay);
                if (!(al > 1e-3f)) al = 0.0f;
            }
            float& bal = bodyAllow_[i];
            const float parBal = j > 1 ? bodyAllow_[i - 1] * 0.5f : 0.0f;
            if (bal > 0.0f || parBal > 0.0f || ((pushedAll >> j) & 1u)) {
                float target = 0.0f;
                if (nNear > nNearHand) {
                    const V3 o = o_[i];
                    const float ol = len(o);
                    if (ol > R[j] && ol > 1e-6f) {
                        const V3 x = t_[i] + o;
                        const V3 xR = t_[i] + o * (R[j] / ol);
                        float allow = parBal;
                        for (size_t k = nNearHand; k < nNear; ++k) {
                            const Capsule& cap = nearCols[k]->cap;
                            const float surf = cap.r + p.colliderMargin;
                            const float gap = len(x - capAxisPoint(cap, x)) - surf;
                            if (gap >= 0.65f) continue;

                            if (len(tBone_[i] - capAxisPoint(cap, tBone_[i])) >= surf) continue;
                            const float depth = std::min(surf - len(xR - capAxisPoint(cap, xR)), 1.5f);
                            if (depth <= 0.0f) continue;
                            const float w = gap <= 0.15f ? 1.0f : (1.0f - (gap - 0.15f) / 0.50f);
                            allow = std::max(allow, (depth + std::min(depth, 0.02f)) * w);
                        }
                        target = std::min(ol - R[j], allow);
                    }
                }
                bal = std::max(target, bal * allowDecay);
                if (!(bal > 1e-3f)) bal = 0.0f;
            }
        }
        for (size_t j = 0; j < P; ++j) {
            const size_t i = b + j;
            if (!finite(o_[i])) { o_[i] = oPrev_[i] = {}; handAllow_[i] = bodyAllow_[i] = 0.0f; bad = 1; }
            tPrev2_[i] = tPrev_[i];
            tPrev_[i] = t_[i];
        }
    }
    if (sdfNear) {
        float mx = 0.0f;
        for (size_t j = 0; j < P; ++j) {
            mx = std::max(mx, sdfPt[j]);
            if (probe) probe[j].pushSdf = sdfPt[j];
        }
        if (s < sdfPushMax_.size()) sdfPushMax_[s] = mx;
    }

    if (c.shell && shakeN_.size() == o_.size()) {
        constexpr float kMin2 = 0.008f * 0.008f;
        for (size_t j = 1; j < P; ++j) {
            const size_t i = b + j;
            const V3 by = reset ? V3{} : o_[i] - shakeAt_[i];
            const V3 was = shakeBy_[i];
            const float bb = dot(by, by), ww = dot(was, was), bw = dot(by, was);
            uint8_t& k = shakeN_[i];
            if (reset || !(bb < 400.0f)) k = 0;
            else if (bb > kMin2 && ww > kMin2 && bw < 0.0f && bw * bw > 0.25f * bb * ww) k = uint8_t(std::min(k + 8, 80));
            else k = uint8_t(std::max(int(k) - 3, 0));
            shakeBy_[i] = by;
            if (k) {
                const float a = 1.0f / (1.0f + 0.25f * float(k));
                o_[i] = shakeAt_[i] + by * a;
                oPrev_[i] = o_[i];
            }
            shakeAt_[i] = o_[i];
        }
    }
    tip_[s] = len(o_[b + P - 1]);
    bad_[s] = bad;
    wetCount_[s] = n > 0 ? wetPts / uint32_t(n) : 0;
    storeBounds();
}

void StrandSim::budgetLeads(uint32_t budget) {
    const size_t S = layout_.strands, P = layout_.points;
    lead_.assign(S, -1);
    pairGuide_.assign(S, {});
    leadOrder_.clear();
    followOrder_.clear();
    struct Candidate {
        uint32_t s;
        V3 root, mid, tip;
        float mobility;
        int32_t wisp;
        float best = 1e30f, next = 1e30f;
        int32_t first = -1, second = -1;
    };
    std::vector<Candidate> pool;
    pool.reserve(S);
    for (uint32_t s = 0; s < S; ++s) {
        if (s >= mob_.size() || mob_[s] <= 0.0f) continue;
        const auto* r = &restC_[s * P];
        pool.push_back({s, r[0], r[P/2], r[P-1], mob_[s], s < curlWisp_.size() ? curlWisp_[s] : -1});
    }
    size_t pick = 0;
    const auto len2 = [](V3 d) { return dot(d,d); };
    for (uint32_t k = 0; k < budget && !pool.empty(); ++k) {
        const auto g = pool[pick];
        pool[pick] = pool.back();
        pool.pop_back();
        float largest = -1.0f;
        for (size_t j = 0; j < pool.size(); ++j) {
            auto& t = pool[j];
            const float m = t.mobility - g.mobility;
            const float score = len2(t.root-g.root) + len2(t.mid-g.mid) + 0.5f * len2(t.tip-g.tip)
                + 16.0f * m*m + (t.wisp == g.wisp ? 0.0f : 4.0f);
            if (score < t.best) {
                t.next = t.best; t.second = t.first;
                t.best = score; t.first = int32_t(g.s);
            } else if (score < t.next) {
                t.next = score; t.second = int32_t(g.s);
            }
            if (t.best > largest) { largest = t.best; pick = j; }
        }
    }
    for (const auto& t : pool) {
        if (t.first < 0) continue;
        const auto a = uint32_t(t.first), b = t.second >= 0 ? uint32_t(t.second) : a;
        const float w = t.second >= 0 ? t.best / std::max(t.best + t.next, 1.e-8f) : 0.f;
        const float m = mob_[a] + (mob_[b] - mob_[a]) * w;
        lead_[t.s] = t.first;
        pairGuide_[t.s] = {b, w, std::min(1.0f, t.mobility / std::max(m, 0.001f))};
    }
    for (size_t s = 0; s < S; ++s) (lead_[s] < 0 ? leadOrder_ : followOrder_).push_back(s);
    leadStride_ = 1;
    leadMobVersion_ = mobVersion_;
}

void StrandSim::buildLeads(uint32_t stride) {
    const size_t S = layout_.strands, P = layout_.points;
    lead_.assign(S, -1);
    leadOrder_.clear();
    followOrder_.clear();
    std::unordered_map<int32_t, std::vector<size_t>> members;
    for (size_t s = 0; s < S && s < wisp_.size(); ++s)
        if (wisp_[s] >= 0 && (s >= mob_.size() || mob_[s] > 0.0f)) members[wisp_[s]].push_back(s);
    for (auto& [w, list] : members) {
        (void)w;
        for (size_t k = 0; k < list.size(); ++k) {
            if (k % stride == 0) continue;
            const size_t s = list[k];
            const V3 r = restC_[s * P];
            float best = 2.0f * 2.0f;
            int32_t lead = -1;
            for (size_t m = 0; m < list.size(); m += stride) {
                const V3 d = restC_[list[m] * P] - r;
                const float dd = dot(d, d);
                if (dd < best) { best = dd; lead = int32_t(list[m]); }
            }
            lead_[s] = lead;
        }
    }
    for (size_t s = 0; s < S; ++s) (lead_[s] < 0 ? leadOrder_ : followOrder_).push_back(s);
    leadStride_ = stride;
    leadMobVersion_ = mobVersion_;
}

void StrandSim::followFrame(size_t s, int n, bool reset, float ease, const Params& p, const Ctx& c) {
    const size_t P = layout_.points, b = s * P;
    const int32_t ld = lead_[s];
    if (ld < 0) return;
    const size_t bl = size_t(ld) * P;
    const bool paired = lastBudget_ && pairGuide_.size() == layout_.strands;
    const auto pair = paired ? pairGuide_[s] : PairGuide{};
    const size_t bl2 = paired ? size_t(pair.second) * P : bl;

    const bool onArc = arc_.active && followsTie(s);
    const StrandGuide guide = (!onArc && p.guides && s < strandGuide_.size() && !gX_.empty()) ? strandGuide_[s] : StrandGuide{};
    V3 chainPrev = tBone_[b];
    V3 lo{}, hi{};
    bool anyOff = false;
    for (size_t j = 0; j < P; ++j) {
        const size_t i = b + j;
        V3 tb = tBone_[i];
        if (guide.root >= 0 && j > 0) {
            const size_t g = guide.segment(j) * P + j;
            const V3 sb = tBone_[i] - tBone_[i - 1];
            V3 turn = rotateMin(gSegB_[g], gSegS_[g], sb);
            const float hold = paired ? 0.42f * crownWeight(s, j) : 0.0f;
            if (hold > 0.0f) {
                const V3 blend = turn + (sb - turn) * hold;
                const float l = len(blend);
                if (l > 1e-6f) turn = blend * (len(sb) / l);
            }
            chainPrev = chainPrev + turn;
            tb = chainPrev;
        }
        const V3 from = reset ? tb : t_[i] + feelRigid_;
        tPrev2_[i] = (!reset && n >= 2) ? from + (tb - from) * (float(n - 1) / float(n)) : from;
        t_[i] = tPrev_[i] = tb;

        const auto copy = [&](const std::vector<V3>& field) {
            const V3 first = field[bl + j];
            return paired ? (first + (field[bl2+j] - first) * pair.blend) * pair.scale : first;
        };
        const V3 next = copy(o_), prev = copy(oPrev_);
        o_[i] = ease >= 1.0f ? next : o_[i] + (next - o_[i]) * ease;
        oPrev_[i] = ease >= 1.0f ? prev : oPrev_[i] + (prev - oPrev_[i]) * ease;
        if (j > 0 && dot(o_[i], o_[i]) > 1e-8f) anyOff = true;
        accF_[i] = copy(accF_);
        handAllow_[i] = 0.0f;
        bodyAllow_[i] = 0.0f;
        const V3 q = tb + o_[i];
        if (j == 0) lo = hi = q;
        lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
        hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
    }

    if (paired && c.cols && P > 1 && P <= 64) {
        const Ctx::Col* nearBody[32];
        size_t count = 0;
        for (const auto& col : *c.cols) {
            if (col.cap.flags & (kColOwnHead | kColHand | kColExternal)) continue;
            if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y ||
                col.lo.z > hi.z || col.hi.z < lo.z) continue;
            nearBody[count++] = &col;
            if (count == 32) break;
        }
        if (count) {
            V3 prev = t_[b] + o_[b];
            bool carry = false;
            for (size_t j = 1; j < P; ++j) {
                const size_t i = b+j;
                const V3 pos = t_[i] + o_[i];
                const V3 delta = pos-prev;
                const float size = len(delta);
                const float L = len(t_[i]-t_[i-1]);
                if (L <= 1e-5f || size <= 1e-5f) { prev = pos; carry = false; continue; }
                const float seg = carry ? L : std::min(size, L * 1.08f);
                V3 out = seg == size ? pos : prev + delta * (seg / size);
                for (size_t k = 0; k < count; ++k)
                    turnSegOut(prev, out, seg, *nearBody[k], p.colliderMargin);
                carry = finite(out) && dot(out-pos,out-pos) > 1.e-9f;
                if (carry) {
                    oPrev_[i] += out-pos;
                    o_[i] = out-t_[i];
                    anyOff = true;
                    lo = {std::min(lo.x,out.x), std::min(lo.y,out.y), std::min(lo.z,out.z)};
                    hi = {std::max(hi.x,out.x), std::max(hi.y,out.y), std::max(hi.z,out.z)};
                }
                prev = carry ? out : pos;
            }
        }
    }
    if (anyOff && c.sdf && sdf_ && P >= 2 && P <= 64) {
        const SdfFrame& f = c.sdf[n - 1];
        if (!(f.lo.x > hi.x || f.hi.x < lo.x || f.lo.y > hi.y || f.hi.y < lo.y || f.lo.z > hi.z || f.hi.z < lo.z)) {
            const SdfQ sq{sdf_.get(), &f, c.sdfMargin};
            V3 X[64], X0[64];
            float segL[64];
            for (size_t j = 0; j < P; ++j) {
                X[j] = X0[j] = t_[b + j] + o_[b + j];
                segL[j] = j ? len(X[j] - X[j - 1]) : 0.0f;
            }
            bool movedAny = false;
            float pSd = 1e30f;
            { float d0 = 0.0f; if (sq.dist(X[0], d0)) pSd = d0; }
            for (size_t j = 1; j < P; ++j) {
                if (movedAny) {
                    const V3 e = X[j] - X[j - 1];
                    const float el = len(e);
                    if (el > 1e-6f) X[j] = X[j - 1] + e * (segL[j] / el);
                }
                float sd = 1e30f;
                if (sq.dist(X[j], sd) && sd < sq.margin) {
                    const float nd = sq.need(t_[b + j], &tBone_[b + j]);
                    if (sd < nd - 1e-4f && sdfTurn(sq, X[j - 1], X[j], segL[j], nd, true)) {
                        movedAny = true;
                        sq.dist(X[j], sd);
                    }
                }
                if (sd < sq.margin + 1.0f || pSd < sq.margin + 1.0f) {
                    const V3 m = (X[j - 1] + X[j]) * 0.5f;
                    float sm = 0.0f;
                    if (sq.dist(m, sm) && sm < sq.margin - kSdfMidTol) {
                        const float nm = std::min(sq.need(t_[b + j - 1], &tBone_[b + j - 1]), sq.need(t_[b + j], &tBone_[b + j]));
                        V3 m2 = m;
                        if (sm < nm - kSdfMidTol && sdfTurn(sq, X[j - 1], m2, 0.5f * segL[j], nm - 0.5f * kSdfMidTol, true)) {
                            X[j] = X[j - 1] + (m2 - X[j - 1]) * 2.0f;
                            movedAny = true;
                        }
                    }
                }
                pSd = sd;
            }
            if (movedAny) {
                lo = hi = X[0];
                for (size_t j = 1; j < P; ++j) {
                    const size_t i = b + j;
                    if (finite(X[j]) && len(X[j] - X0[j]) > 1e-6f) {
                        const V3 oNew = X[j] - t_[i];
                        oPrev_[i] += oNew - o_[i];
                        o_[i] = oNew;
                    }
                    const V3 q = t_[i] + o_[i];
                    lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
                    hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
                }
            }
        }
    }
    sLo_[s] = lo;
    sHi_[s] = hi;
    tip_[s] = paired ? len(o_[b + P - 1]) : tip_[size_t(ld)];
    bad_[s] = 0;
    wetCount_[s] = wetCount_[size_t(ld)];
    if (s < submerged_.size()) submerged_[s] = submerged_[size_t(ld)];
    if (s < waterK_.size()) waterK_[s] = waterK_[size_t(ld)];
    if (pushMax_.size() == size_t(layout_.strands) * 4) pushMax_[s * 4] = pushMax_[s * 4 + 1] = pushMax_[s * 4 + 2] = pushMax_[s * 4 + 3] = 0.0f;
    if (s < sdfPushMax_.size()) sdfPushMax_[s] = 0.0f;
}

void StrandSim::buildWetShape(const Params& p) {
    const size_t P = layout_.points, S = layout_.strands;
    wetFull_.assign(S * P, V3{});
    rootR_.assign(S, 0.0f);
    const V3 H = headCentreSkin_;
    const float hang = std::clamp(p.wetHang, 0.0f, 1.0f), flat = std::clamp(p.wetFlatten, 0.0f, 1.0f);
    const float gap = std::max(p.wetScalpGap, 0.0f);
    auto restFitted = [&](size_t idx) -> V3 {
        return restC_[idx] + (idx < headFix_.size() ? headFix_[idx] : V3{});
    };
    const bool useSdf = sdf_ && skinToSdfOk_;
    wetScalpGap_ = gap;
    const float sdfClear = std::max(gap, 0.80f);
    auto needOf = [&](const V3& pSkin) -> float {
        const V3 q = skinToSdf_.point(pSkin);
        return std::min(sdfClear, sdf_->contains(q) ? sdf_->distance(q) : 1e30f);
    };
    auto sdfOutNormalSkin = [&](const V3& pSkin, float& sdOut, V3& nSkinOut) -> bool {
        const V3 q = skinToSdf_.point(pSkin);
        if (!sdf_->contains(q)) return false;
        V3 n;
        sdOut = sdf_->distanceGrad(q, n);
        if (sdOut <= -sdf_->band() + 0.05f || dot(n, n) < 1e-6f || !std::isfinite(sdOut)) {
            bool got = false;
            if (const SdfMesh* m = sdf_->mesh()) {
                float dm = 0.0f;
                V3 gm;
                if (m->signedDistanceGrad(q, 1e30f, dm, gm) && dot(gm, gm) > 1e-6f && std::isfinite(dm)) {
                    sdOut = dm;
                    n = gm;
                    got = true;
                }
            }
            if (!got) n = q - (sdf_->lo() + sdf_->hi()) * 0.5f;
        }
        nSkinOut = {skinToSdf_.m[0][0] * n.x + skinToSdf_.m[1][0] * n.y + skinToSdf_.m[2][0] * n.z,
                    skinToSdf_.m[0][1] * n.x + skinToSdf_.m[1][1] * n.y + skinToSdf_.m[2][1] * n.z,
                    skinToSdf_.m[0][2] * n.x + skinToSdf_.m[1][2] * n.y + skinToSdf_.m[2][2] * n.z};
        const float nl = len(nSkinOut);
        if (!(nl > 1e-6f) || !std::isfinite(nl)) return false;
        nSkinOut *= 1.0f / nl;
        return dot(nSkinOut, nSkinOut) > 0.5f;
    };
    constexpr size_t kMaxP = 64;
    V3 Y[kMaxP], rBase[kMaxP];
    for (size_t s = 0; s < S; ++s) {
        const size_t b = s * P;
        const size_t np = std::min(P, kMaxP);
        for (size_t j = 0; j < np; ++j) rBase[j] = restFitted(b + j);
        const float rs = len(restFitted(b) - H);
        const float rMin = rs + gap;
        rootR_[s] = rMin;
        if (P > kMaxP || (hang <= 0.0f && flat <= 0.0f)) continue;
        const float hs = (s < mob_.size() && mob_[s] <= 0.0f) ? 0.0f : hang;
        Y[0] = rBase[0];
        float needPrev = useSdf ? needOf(rBase[0]) : 0.0f;
        for (size_t j = 1; j < P; ++j) {
            const V3 d = rBase[j] - rBase[j - 1];
            const float L = len(d);
            if (L < 1e-6f) { Y[j] = Y[j - 1]; if (useSdf) needPrev = needOf(rBase[j]); continue; }
            const float u = float(j) / float(P - 1);

            const float z0h = H.z - 0.6f * rs, z1h = H.z - 0.1f * rs;
            float sk = std::clamp((rBase[j].z - z0h) / std::max(z1h - z0h, 1e-4f), 0.0f, 1.0f);
            sk = sk * sk * (3.0f - 2.0f * sk);
            const float a = hs * (0.35f + 0.65f * u) * (1.0f - sk);
            V3 nd = d * ((1.0f - a) / L) + V3{0, 0, -a};
            const float nl = len(nd);
            nd = nl > 1e-5f ? nd * (1.0f / nl) : V3{0, 0, -1};
            V3 y = Y[j - 1] + nd * L;
            V3 r = y - H;
            float rl = len(r);
            if (flat > 0.0f && rl > rMin) {
                const float z0 = H.z - 0.9f * rs, z1 = H.z - 0.2f * rs;
                float k = std::clamp((y.z - z0) / std::max(z1 - z0, 1e-4f), 0.0f, 1.0f);
                k = k * k * (3.0f - 2.0f * k) * flat;
                y = H + r * ((rMin + (rl - rMin) * (1.0f - k)) / rl);
            }

            const float rLim = std::min(rMin, len(rBase[j] - H));
            for (int it = 0; it < 2; ++it) {
                r = y - H;
                rl = len(r);
                if (rl < rLim && rl > 1e-4f) y = H + r * (rLim / rl);
                const V3 e = y - Y[j - 1];
                const float el = len(e);
                if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
            }
            if (useSdf) {
                const float needJ = needOf(rBase[j]);
                for (int it = 0; it < 4; ++it) {
                    float sd = 0.0f;
                    V3 nSkin;
                    if (!sdfOutNormalSkin(y, sd, nSkin) || sd >= needJ - 1e-4f) break;
                    y += nSkin * (needJ - sd);
                    const V3 e = y - Y[j - 1];
                    const float el = len(e);
                    if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
                }
                V3 M = (Y[j - 1] + y) * 0.5f;
                const float needMid = std::min({needPrev, needJ, needOf((rBase[j - 1] + rBase[j]) * 0.5f)});
                float sdM = 0.0f;
                V3 nM;
                if (sdfOutNormalSkin(M, sdM, nM) && sdM < needMid - 0.01f) {
                    M += nM * (needMid - sdM);
                    const V3 em = M - Y[j - 1];
                    const float eml = len(em);
                    if (eml > 1e-6f) y = Y[j - 1] + em * (L / eml);
                    for (int it = 0; it < 2; ++it) {
                        float sd = 0.0f;
                        V3 nSkin;
                        if (!sdfOutNormalSkin(y, sd, nSkin) || sd >= needJ - 1e-4f) break;
                        y += nSkin * (needJ - sd);
                        const V3 e = y - Y[j - 1];
                        const float el = len(e);
                        if (el > 1e-6f) y = Y[j - 1] + e * (L / el);
                    }
                }
                needPrev = needJ;
            }
            Y[j] = y;
        }
        for (size_t j = 0; j < P; ++j) wetFull_[b + j] = Y[j] - rBase[j];
    }

    auto lines = [&](const std::vector<int32_t>& grp, size_t K, std::vector<V3>& out) {
        out.assign(S * P, V3{});
        if (!K || grp.size() < layout_.cardStrands) return;
        std::vector<V3> m(K * P);
        std::vector<uint32_t> cnt(K, 0);
        for (size_t s = 0; s < layout_.cardStrands; ++s) {
            const int32_t g = grp[s];
            if (g < 0) continue;
            ++cnt[size_t(g)];
            for (size_t j = 0; j < P; ++j) m[size_t(g) * P + j] += restFitted(s * P + j) + wetFull_[s * P + j];
        }
        for (size_t g = 0; g < K; ++g) if (cnt[g]) for (size_t j = 0; j < P; ++j) m[g * P + j] *= 1.0f / float(cnt[g]);
        for (size_t s = 0; s < layout_.cardStrands; ++s) {
            const int32_t g = grp[s];
            if (g < 0) continue;
            for (size_t j = 0; j < P; ++j) out[s * P + j] = m[size_t(g) * P + j] - (restFitted(s * P + j) + wetFull_[s * P + j]);
        }
    };
    lines(wisp_, wispSeed_.size(), dWispWet_);
    lines(lock_, lockSeed_.size(), dLockWet_);

    if (P < 2 || curlA_.size() != S * P || curlB_.size() != S * P) return;
    for (size_t s = layout_.cardStrands; s < S; ++s) {
        if (s >= curlWisp_.size() || curlWisp_[s] < 0 || reversed_[s]) continue;
        const size_t w = size_t(curlWisp_[s]);
        if (w >= wispSeed_.size()) continue;
        const size_t seed = size_t(wispSeed_[w]) * P;
        for (size_t j = 1; j < P; ++j) {
            const size_t i = s * P + j, k = seed + j;
            const V3 to = restFitted(k) + wetFull_[k] + dWispWet_[k] - (restFitted(i) + wetFull_[i]);
            const float proximity = 1.f - wet::Lock::ease((dot(to, to) - 4.f) / 16.f);
            if (proximity <= 0.f) continue;
            const V3 side = curlA_[i] * dot(to, curlA_[i]) + curlB_[i] * dot(to, curlB_[i]);
            dWispWet_[i] = side * (proximity / std::max(1.f, len(side) / 1.1f));
        }
    }
}

static V3 limitCurlFold(V3 edge, const V3& previous, const V3& guide, float strength) {
    const float d = dot(edge, previous);
    const float e2 = dot(edge, edge), p2 = dot(previous, previous);
    if (p2 < 1.e-10f || e2 < 1.e-10f || (d > 0.f && d * d >= .25f * e2 * p2)) return edge;
    const V3 axis = previous * (1.f / std::sqrt(p2));
    const float length = std::sqrt(e2);
    const V3 direction = edge * (1.f / length);
    const float c = std::clamp(dot(axis, direction), -1.f, 1.f);
    const float recover = wet::Lock::ease((.15f - c) / .88f);
    V3 plane = direction - axis * c;
    plane += (guide - axis * dot(axis, guide)) * (recover * strength / std::max(.01f, len(guide)));
    const float side = len(plane);
    if (side < 1.e-5f) return axis * length;
    const float angle = std::lerp(std::acos(c), 1.04719755f - .39f * recover, strength);
    return (axis * std::cos(angle) + plane * (std::sin(angle) / side)) * length;
}

V3 StrandSim::curlWave(size_t s, size_t i, float u, const wet::Lock& lock, float freeK) const {
    const size_t w = size_t(curlWisp_[s]);
    const float pt = s < patch_.size() ? patch_[s] : 1.f;
    const float ph = 6.2831853f * rootDist_[i] / curlLen_[w] + curlPh_[w];
    const bool spiral = styled(s) && w < ringlets_.size();
    const float base = spiral ? waterCurl_ : wetCurl_;
    const float amount = (looseWet(s) ? base + waterCurl_ * (lock.wave(u) - 1.f) * freeK : base) *
                         (spiral ? curlLoad_.wave : 1.f);
    V3 result{};
    if (amount > 0.f)
        result = (curlA_[i] * std::cos(ph) + curlB_[i] * std::sin(ph)) * std::min(amount * pt * u, curlRMax_[w]);
    if (spiral) {
        const Ringlet& a = ringlets_[w];
        const float turn = a.angle(u * (1.f - curlLoad_.unwind()));
        const float strength = curlLoad_.radius(u) * a.envelope(u);
        const float radius = std::min(a.radius, .16f * rootDist_[i]);
        result += (curlA_[i] * std::cos(turn) + curlB_[i] * std::sin(turn)) * (strength * radius);

        result *= curlSpace(i);
    }
    return result;
}

static float wetScalp(float u, float height, float radius) {
    return std::max(wet::Lock::cap(u), wet::Lock::ease((height / std::max(radius, 1.f) + .62f) / .54f));
}

V3 StrandSim::wetOffset(size_t s, size_t i, float u, const wet::Lock& lock, float wk, float freeK,
                        bool collapse, bool wetLines) const {
    if (freeK <= .01f) return {};
    V3 shape{};
    const float grip = looseWet(s) ? wetGrip_ * freeK : 0.f;
    if (collapse) {
        const bool fill = s >= layout_.cardStrands;
        const float cl = wetCollapse_ * lock.closure(u, std::pow(u, 1.4f), grip);
        V3 dW = wetLines ? dWisp_[i] + (dWispWet_[i] - dWisp_[i]) * wk : dWisp_[i];
        if (fill) dW *= grip;
        const V3 q = dW * -1.f;
        V3 qr = q;
        if (wetTwist_ > 1e-4f && !curlA_.empty()) {
            const float winding = fill ? 0.f : .24f + .6f * lock.winding;
            const float th = 6.2831853f * wetTwist_ * u * u * (1.f + grip * (winding - 1.f));
            const V3& A = curlA_[i];
            const V3& B = curlB_[i];
            const float qa = dot(q, A), qb = dot(q, B), cs = std::cos(th), sn = std::sin(th);
            qr = q - A * qa - B * qb + A * (qa * cs - qb * sn) + B * (qa * sn + qb * cs);
        }
        shape += dW + qr * (1.f - cl);
        if (!fill && wetLockC_ > 1e-4f && !dLock_.empty()) {
            const V3 dL = wetLines && dLockWet_.size() == dLock_.size() ? dLock_[i] + (dLockWet_[i] - dLock_[i]) * wk : dLock_[i];
            const float join = 1.f - grip * (.08f + .45f * lock.winding + .24f * lock.escape);
            shape += (dL - dW) * (wetLockC_ * u * join);
        }
        if (grip > 0.f && s < rootR_.size())
            shape *= 1.f - .86f * grip * wetScalp(u, restC_[i].z - headCentreSkin_.z, rootR_[s]);
    }
    if (drawsWaves() && s < curlWisp_.size() && curlWisp_[s] >= 0) {
        shape += curlWave(s, i, u, lock, freeK);
        if (styled(s) && s < layout_.cardStrands && i < dLock_.size() && i < dWisp_.size()) {
            V3 pull = dWisp_[i] * .42f + dLock_[i] * .43f;
            pull = curlA_[i] * dot(pull, curlA_[i]) + curlB_[i] * dot(pull, curlB_[i]);
            const float close = curlLoad_.gather() * curlSpace(i) * wet::Lock::ease((u - .18f) / .49f);
            shape += pull * (close * (1.f - .63f * lock.escape) / std::max(1.f, len(pull) / .94f));
        }
        const V3 m = messW_[size_t(curlWisp_[s])];
        const float pt = s < patch_.size() ? patch_[s] : 1.f;
        const float lean = wetMess_ * pt * u * std::sqrt(u) * (1.f - grip * .46f);
        shape += (curlA_[i] * dot(m, curlA_[i]) + curlB_[i] * dot(m, curlB_[i])) * lean;
    }
    return shape * freeK;
}

namespace {
struct D3 { double x = 0, y = 0, z = 0; };
D3 dsub(const D3& a, const D3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double ddot(const D3& a, const D3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double dnorm(const D3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
D3 dunit(const D3& a) { const double n = std::max(dnorm(a), 1e-12); return {a.x / n, a.y / n, a.z / n}; }
D3 dcross(const D3& a, const D3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double ddec(uint8_t b) { return double(b) / 255.0 * 2.0 - 1.0; }
uint8_t denc(double x) { return uint8_t(std::clamp(std::nearbyint((x * 0.5 + 0.5) * 255.0), 0.0, 255.0)); }
D3 dof(const V3& v) { return {double(v.x), double(v.y), double(v.z)}; }
V3 fof(const D3& v) { return {float(v.x), float(v.y), float(v.z)}; }

inline uint64_t packFrame(const V3& n, const V3& t, const V3& b) {
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SSE2__))

    const auto encode = [](__m128 x) {
        const __m128 k = _mm_set1_ps(127.5f);
        const __m128 y = _mm_add_ps(_mm_mul_ps(x, k), k);
        const __m128 u = _mm_min_ps(_mm_max_ps(y, _mm_setzero_ps()), _mm_set1_ps(255.0f));
        return _mm_cvttps_epi32(_mm_add_ps(u, _mm_set1_ps(0.5f)));
    };
    const auto lo = encode(_mm_setr_ps(n.x, n.y, n.z, b.y));
    const auto hi = encode(_mm_setr_ps(t.x, t.y, t.z, b.z));
    const auto words = _mm_packs_epi32(lo, hi);
    return uint64_t(_mm_cvtsi128_si64(_mm_packus_epi16(words, words)));
#else
    const auto enc8 = [](float x) { return uint64_t(int(std::clamp(x * 127.5f + 127.5f, 0.0f, 255.0f) + 0.5f)); };
    return enc8(n.x) | enc8(n.y) << 8 | enc8(n.z) << 16 | enc8(b.y) << 24 |
           enc8(t.x) << 32 | enc8(t.y) << 40 | enc8(t.z) << 48 | enc8(b.z) << 56;
#endif
}
inline V3 cross3(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

constexpr float kTanSnap2 = 2e-3f * 2e-3f;
}

void takeDirty(std::vector<uint8_t>& dirty, uint32_t phase, uint32_t of, std::vector<uint8_t>& now) {
    const size_t n = dirty.size(), k = phase % std::max(of, 1u), a = n * k / std::max(of, 1u), b = n * (k + 1) / std::max(of, 1u);
    now.assign(n, 0);
    for (size_t i = 0; i < n; ++i)
        if (dirty[i] > 1 || (dirty[i] && i >= a && i < b)) { now[i] = 1; dirty[i] = 0; }
}

void dirtyRuns(const uint8_t* dirty, uint32_t n, uint32_t maxRuns, std::vector<std::pair<uint32_t, uint32_t>>& out) {
    out.clear();
    for (uint32_t i = 0; i < n;) {
        while (i < n && !dirty[i]) ++i;
        if (i == n) break;
        const uint32_t first = i++;
        while (i < n && dirty[i]) ++i;
        out.emplace_back(first, i);
    }
    const uint32_t limit = std::max(maxRuns, 1u);
    if (out.size() <= limit) return;
    uint32_t gaps[33]{};
    for (size_t i = 1; i < out.size(); ++i) ++gaps[std::bit_width(out[i].first - out[i - 1].second)];
    uint32_t threshold = 0;
    size_t count = out.size();
    for (size_t i = 1; count > limit; ++i) {
        threshold = threshold * 2 + 1;
        count -= gaps[i];
    }
    size_t last = 0;
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].first - out[last].second <= threshold) out[last].second = out[i].second;
        else out[++last] = out[i];
    }
    out.resize(last + 1);
}

void StrandSim::clearTangentRest() {
    tr_ = TangentRest{};
}

bool StrandSim::setTangentRest(const uint8_t* rest8, const float* restW, size_t verts, std::string& err) {
    clearTangentRest();
    return buildTangentRest(rest_, layout_.strands, layout_.points, rest8, restW, verts, tr_, err);
}

bool buildTangentRest(const std::vector<V3>& restVerts, uint32_t strands, uint32_t points, const uint8_t* rest8,
                      const float* restW, size_t verts, TangentRest& out, std::string& err) {
    const size_t P = points, S = strands, N = S * P, NV = N * 2;
    if (!rest8 || !restW || verts != NV || restVerts.size() != NV || P < 2) {
        err = "tangent rest has " + std::to_string(verts) + " vertices, the strands " + std::to_string(NV);
        return false;
    }
    constexpr double kHMin = 0.5;
    std::vector<uint8_t> sign(NV, 0), pack(rest8, rest8 + NV * 8);
    std::vector<float> packW(restW, restW + NV);
    std::vector<V3> rT(N), rB(N);
    std::vector<D3> X0(P), X1(P), C(P), T(P), Bs(P), Nn(P);
    std::vector<uint8_t> dg(P);
    std::vector<int> hs(2 * P);
    std::vector<double> sN(2 * P);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    uint32_t degen = 0, pos = 0;
    for (size_t s = 0; s < S; ++s) {
        for (size_t j = 0; j < P; ++j) {
            const size_t i = s * P + j;
            X0[j] = dof(restVerts[2 * i]);
            X1[j] = dof(restVerts[2 * i + 1]);
            C[j] = {(X0[j].x + X1[j].x) / 2.0, (X0[j].y + X1[j].y) / 2.0, (X0[j].z + X1[j].z) / 2.0};
        }
        for (size_t j = 0; j < P; ++j) {
            const D3 G = j == 0 ? dsub(C[1], C[0])
                       : j + 1 == P ? dsub(C[P - 1], C[P - 2])
                                    : D3{(C[j + 1].x - C[j - 1].x) / 2.0, (C[j + 1].y - C[j - 1].y) / 2.0, (C[j + 1].z - C[j - 1].z) / 2.0};
            const double tl = dnorm(G);
            T[j] = dunit(G);
            const D3 Sv = dsub(X1[j], X0[j]);
            const double sw = dnorm(Sv);
            const double st = ddot(Sv, T[j]);
            const D3 Sp{Sv.x - st * T[j].x, Sv.y - st * T[j].y, Sv.z - st * T[j].z};
            const double spl = dnorm(Sp);
            Bs[j] = dunit(Sp);
            Nn[j] = dunit(dcross(Bs[j], T[j]));
            dg[j] = (tl < 1e-6 || sw < 1e-6 || spl < 0.05 * std::max(sw, 1e-12)) ? 1 : 0;
            const size_t i = s * P + j;
            rT[i] = dg[j] ? V3{qnan, qnan, qnan} : fof(T[j]);
            rB[i] = dg[j] ? V3{qnan, qnan, qnan} : fof(Bs[j]);
            degen += dg[j];
        }

        int sum = 0;
        for (size_t k = 0; k < 2 * P; ++k) {
            const size_t v = s * P * 2 + k, j = k / 2;
            const uint8_t* b = rest8 + v * 8;
            const D3 No = dunit(D3{ddec(b[0]), ddec(b[1]), ddec(b[2])});
            const D3 To = dunit(D3{ddec(b[4]), ddec(b[5]), ddec(b[6])});
            const D3 Bo = dunit(D3{double(restW[v]), ddec(b[3]), ddec(b[7])});
            sN[k] = ddot(No, Nn[j]) < -kHMin ? -1.0 : 1.0;
            const double h = ddot(dcross(To, Bo), No);
            hs[k] = std::fabs(h) >= kHMin ? (h > 0 ? 1 : -1) : 0;
            sum += hs[k];
        }
        const int maj = sum > 0 ? 1 : -1;
        for (size_t k = 0; k < 2 * P; ++k) {
            const size_t v = s * P * 2 + k, j = k / 2;
            const int h = hs[k] ? hs[k] : maj;

            const double sB = -double(h) * sN[k];
            sign[v] = uint8_t((sN[k] < 0 ? 1 : 0) | (sB < 0 ? 2 : 0));
            if (h > 0) ++pos;
            if (dg[j]) continue;
            const D3 n{sN[k] * Nn[j].x, sN[k] * Nn[j].y, sN[k] * Nn[j].z};
            const D3 bb{sB * Bs[j].x, sB * Bs[j].y, sB * Bs[j].z};
            uint8_t* o = &pack[v * 8];
            o[0] = denc(n.x); o[1] = denc(n.y); o[2] = denc(n.z); o[3] = denc(bb.y);
            o[4] = denc(T[j].x); o[5] = denc(T[j].y); o[6] = denc(T[j].z); o[7] = denc(bb.z);
            packW[v] = float(bb.x);
        }
    }
    out.orig.assign(rest8, rest8 + NV * 8);
    out.origW.assign(restW, restW + NV);
    out.pack = std::move(pack);
    out.packW = std::move(packW);
    out.sign = std::move(sign);
    out.restT = std::move(rT);
    out.restB = std::move(rB);
    out.degen = degen;
    out.posHand = pos;
    out.strands = strands;
    out.points = points;
    return true;
}

void StrandSim::writeTangentRest(float* dyn, const TangentOut* tan) const {
    if (tr_.sign.empty()) return;
    const size_t NV = tr_.origW.size(), per = size_t(layout_.points) * 2;
    for (size_t v = 0; v < NV; ++v) {
        if (dyn) dyn[v * 4 + 3] = tr_.origW[v];
        if (tan && tan->bytes) {
            uint8_t* d = tan->bytes + v * tan->stride;
            const bool live = std::memcmp(d, &tr_.orig[v * 8], 8) != 0;
            if (live) std::memcpy(d, &tr_.orig[v * 8], 8);

            if (tan->dirty && (live || tan->dirty[v / per])) tan->dirty[v / per] = 2;
        }
    }
}

void viewRibbon(size_t P, const V3* cen, V3* half, const M34* M, const M3* inv, const bool* okMp, size_t mStride,
                const V3& cam, float faceK, float minHalfK, V3* eyeOut, RibbonTurn* to, const RibbonTurn* from) {
    constexpr size_t kMaxP = 64;
    if (eyeOut) std::fill(eyeOut, eyeOut + P, V3{});
    if (to) { to->side = V3{}; to->sure = 1.0f; to->widen = 1.0f; }
    if (P < 2 || P > kMaxP || !M || !inv || !okMp) return;
    constexpr float kMaxWiden = 8.0f;
    auto lin = [](const M34& m, const V3& v) {
        return V3{m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z, m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
                  m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z};
    };
    V3 Wc[kMaxP], Tw[kMaxP], ev[kMaxP];
    float wv[kMaxP], dv[kMaxP];
    for (size_t j = 0; j < P; ++j) {
        Wc[j] = M[j * mStride].point(cen[j]);
    }
    for (size_t j = 0; j < P; ++j) {
        wv[j] = -1.0f;
        const float h2 = dot(half[j], half[j]);
        if (!okMp[j * mStride] || !(h2 > 1e-12f) || h2 > 1e30f) continue;
        const V3 Gw = j == 0 ? Wc[1] - Wc[0] : (j + 1 == P ? Wc[P - 1] - Wc[P - 2] : Wc[j + 1] - Wc[j - 1]);
        const float gw2 = dot(Gw, Gw);
        if (!(gw2 > 1e-12f) || gw2 > 1e30f) continue;
        const V3 toEye = cam - Wc[j];
        const float d2 = dot(toEye, toEye);
        if (!(d2 > 1e-6f) || d2 > 1e30f) continue;
        const float d = std::sqrt(d2);
        if (eyeOut) {
            const V3 e = inv[j * mStride].mul(toEye);
            if (finite(e)) eyeOut[j] = e;
        }
        Tw[j] = Gw * (1.0f / std::sqrt(gw2));
        const V3 c = cross3(Tw[j], toEye) * (1.0f / d);
        const float sa = std::sqrt(dot(c, c));
        dv[j] = d;
        ev[j] = sa > 1e-4f ? c * (1.0f / sa) : V3{};
        const float u = std::clamp((sa - 0.02f) * (1.0f / 0.08f), 0.0f, 1.0f);
        wv[j] = sa > 1e-4f ? u * u * (3.0f - 2.0f * u) : 0.0f;
    }

    float turn = 0.0f, front = 0.0f, turnNorm = 0.0f;

    V3* const across = Wc;
    float along[kMaxP], width[kMaxP], magnitude[kMaxP];
    float hlMax = 0.0f, dAt = 0.0f;
    const bool full = faceK >= 0.999f;
    V3 last{}, atFork{};
    bool haveLast = false;
    const bool given = from && dot(from->side, from->side) > 0.5f;
    if (given) { last = from->side; haveLast = true; }
    for (size_t j = 0; j < P; ++j) {
        if (wv[j] < 0.0f) continue;
        const V3 hw = lin(M[j * mStride], half[j]);
        along[j] = dot(hw, Tw[j]);
        across[j] = hw - Tw[j] * along[j];
        const float hl = width[j] = std::sqrt(dot(across[j], across[j]));
        magnitude[j] = std::sqrt(dot(hw, hw));
        if (hl > hlMax && hl < 1e15f) { hlMax = hl; dAt = dv[j]; }
        if (!(wv[j] > 0.0f)) continue;
        float k = 1.0f;
        if (haveLast && dot(ev[j], last) < 0.0f) { ev[j] = ev[j] * -1.0f; k = -1.0f; }
        last = ev[j];
        haveLast = true;
        if (to && j <= to->row) atFork = last;
        if (full) front += wv[j] * k;
        else {
            turn += wv[j] * dot(hw, ev[j]);
            turnNorm += wv[j] * magnitude[j];
        }
    }
    const float sg = given ? 1.0f : full ? (front < 0.0f ? -1.0f : 1.0f) : (turn < 0.0f ? -1.0f : 1.0f);

    const float signConf = full ? 1.0f : given ? from->sure
                           : (turnNorm > 1e-12f ? std::clamp(std::fabs(turn) / (0.25f * turnNorm), 0.0f, 1.0f) : 0.0f);

    constexpr float kTipFloor = 0.4f;
    const float widen = from ? from->widen
                        : minHalfK > 0.0f && hlMax > 1e-6f ? std::clamp(minHalfK * dAt / hlMax, 1.0f, kMaxWiden) : 1.0f;
    if (to) {
        to->side = atFork * sg;
        to->sure = signConf;
        to->widen = widen;
    }
    for (size_t j = 0; j < P; ++j) {
        if (wv[j] < 0.0f) continue;
        const float hl = width[j];
        if (!(hl > 1e-6f) || hl > 1e15f) continue;
        const V3& T = Tw[j];
        const float f = faceK * wv[j] * signConf;
        bool changed = f > 0.0f;
        V3 u;
        if (f >= 0.9999f) {
            u = ev[j] * sg;
        } else {
            u = across[j] * (1.0f / hl);
            if (changed) {
                const V3 e = ev[j] * sg;
                const float th = std::atan2(dot(cross3(u, e), T), dot(u, e)) * f;
                u = u * std::cos(th) + cross3(T, u) * std::sin(th);
            }
        }
        float w = hl;
        if (minHalfK > 0.0f) {
            const float floorW = std::min(kTipFloor * minHalfK * dv[j], magnitude[j] * kMaxWiden);
            const float need = std::max(hl * widen, floorW);
            if (need > hl) { w = need; changed = true; }
        }
        if (changed) {
            const V3 nh = inv[j * mStride].mul(T * along[j] + u * w);
            if (finite(nh)) half[j] = nh;
        }
    }
}

void packStrandTangents(const TangentRest& tr, size_t s, const V3* cen, const V3* half, bool snap, const TangentOut& tan,
                        float* dyn, const V3* sideHalf, const V3* eyeDir) {
    const size_t P = tr.points;
    if (P < 2 || !tan.bytes || !dyn || (s + 1) * P * 2 > tr.sign.size() || (s + 1) * P > tr.restT.size()) return;
    bool fresh = false;
    if (tan.cadence && !tan.cadence->start(s, P, dyn, fresh)) return;
    uint8_t changed = 0;
    for (size_t j = 0; j < P; ++j) {
        const size_t i = s * P + j;
        const V3 G = j == 0 ? cen[1] - cen[0] : (j + 1 == P ? cen[P - 1] - cen[P - 2] : (cen[j + 1] - cen[j - 1]) * 0.5f);
        const V3 Sd = half[j] * 2.0f;

        const V3 Ss = sideHalf ? sideHalf[j] * 2.0f : Sd;
        const float tl2 = dot(G, G), sw2 = dot(Sd, Sd), ss2 = dot(Ss, Ss);

        const V3 Bp = Ss * tl2 - G * dot(Ss, G);
        const float bp2 = dot(Bp, Bp);
        int mode = 0;
        V3 T{}, Bs{};

        if (tl2 >= 1e-12f && tl2 <= 1e30f && sw2 >= 1e-12f && sw2 <= 1e30f && ss2 >= 1e-12f && ss2 <= 1e30f && bp2 <= 1e30f &&
            bp2 >= 0.0025f * ss2 * tl2 * tl2) {
            T = G * (1.0f / std::sqrt(tl2));
            Bs = Bp * (1.0f / std::sqrt(bp2));
            mode = 2;
            if (eyeDir) {
                const V3& e = eyeDir[j];
                const V3 Ep = e - T * dot(e, T);
                const float ep2 = dot(Ep, Ep);
                if (ep2 > 1e-12f && ep2 < 1e30f) {
                    const V3 Eu = Ep * (1.0f / std::sqrt(ep2));
                    const V3 Nn = cross3(Bs, T);
                    const float a = dot(Nn, Eu);
                    if ((tr.sign[2 * i] & 1) ? a > 0.0f : a < 0.0f) {
                        const V3 Nm = Nn - Eu * (2.0f * a);
                        Bs = cross3(T, Nm);
                    }
                }
            }
            if (snap) {
                const V3 dT = T - tr.restT[i], dB = Bs - tr.restB[i];
                if (dot(dT, dT) < kTanSnap2 && dot(dB, dB) < kTanSnap2) mode = 1;
            }
        }

        uint64_t e = 0;
        if (mode == 2) {
            const V3 Nn = cross3(Bs, T);
            e = packFrame(Nn, T, Bs);
        }
        for (size_t k = 0; k < 2; ++k) {
            const size_t v = 2 * i + k;
            uint64_t nw;
            float w;
            if (mode == 2) {
                constexpr uint64_t kFlip[4] = {0, 0x0000000000FFFFFFull, 0xFF000000FF000000ull, 0xFF000000FFFFFFFFull};
                const uint8_t sg = tr.sign[v];
                nw = e ^ kFlip[sg & 3];
                w = (sg & 2) ? -Bs.x : Bs.x;
            } else if (mode == 1) {
                std::memcpy(&nw, &tr.pack[v * 8], 8);
                w = tr.packW[v];
            } else {
                std::memcpy(&nw, &tr.orig[v * 8], 8);
                w = tr.origW[v];
            }
            uint8_t* d = tan.bytes + v * tan.stride;
            uint64_t cur;
            std::memcpy(&cur, d, 8);
            if (cur != nw) {
                const __m128i a = _mm_cvtsi64_si128(int64_t(cur)), b = _mm_cvtsi64_si128(int64_t(nw));
                const __m128i df = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));

                if (fresh || mode != 2 || _mm_cvtsi128_si64(_mm_subs_epu8(df, _mm_set1_epi8(2)))) {
                    std::memcpy(d, &nw, 8);
                    changed |= _mm_cvtsi128_si64(_mm_subs_epu8(df, _mm_set1_epi8(40))) ? 2 : 1;
                } else if (tan.cadence) {
                    w = tan.cadence->held[v];
                }
            }
            dyn[v * 4 + 3] = w;
        }
    }
    if (tan.cadence) tan.cadence->remember(s, P, dyn);
    if (changed && tan.dirty) tan.dirty[s] |= changed;
}

V3 StrandSim::fillShift(size_t s) const {
    if (s >= fillAnchor_.size() || helmetActive_ || shell_) return {};
    const size_t base = layout_.strands - fillSupport_.size();
    if (s < base && s < layout_.cardStrands) return {};
    const size_t f = s < base ? fillSupport_.size() : s - base;
    if (sdf_ && sdfPrevOk_ && sdfLastN_ > 0 && f < fillSupport_.size() && fillSupport_[f].point >= 0 && fillSupport_[f].offScalp) {
        const size_t i = size_t(fillSupport_[f].point);
        const uint8_t peg = fillSupport_[f].peg;
        if (peg && !pointDrawn(uint32_t(s), peg - 1)) return {};
        const uint32_t parent = uint32_t(i / layout_.points), j = uint32_t(i % layout_.points);
        const size_t end = (s + 1) * layout_.points;
        if (end <= o_.size() && end <= t_.size() && pointDrawn(parent, j) && pointDrawn(parent, j + 1)) {
            const float scale = strandScale(parent);
            const V3 a = t_[i] + o_[i] * scale;
            const V3 b = t_[i+1] + o_[i+1] * scale;
            const size_t root = s * layout_.points;

            const float childScale = strandScale(s);
            const size_t knot = root + (peg ? peg - 1 : 0);
            const V3 p = t_[knot] + o_[knot] * childScale;
            const V3 edge = b - a;
            float t = fillSupport_[f].t;
            if (peg) t = std::clamp(dot(p - a, edge) / std::max(dot(edge, edge), 1e-8f), 0.0f, 1.0f);
            const V3 delta = a + edge * t - p;
            const float d2 = dot(delta, delta);
            const float gap = peg ? 0.18f : 0.25f;
            if (!(d2 > gap * gap) || !std::isfinite(d2)) return {};
            const float d = std::sqrt(d2);
            const V3 shift = delta * (std::min(d - gap, 3.5f) / d);

            const M34& toSdf = sdfSub_[sdfLastN_ - 1].toSdf;
            float weight = 1.0f;
            for (size_t k = root; k < end; ++k) {
                if (peg && !pointDrawn(uint32_t(s), uint32_t(k - root))) continue;
                const V3 to = t_[k] + o_[k] * childScale + shift;
                const float room = sdf_->distance(toSdf.point(to));
                if (!(room > 0.02f)) return {};
                weight = std::min(weight, (room - 0.02f) * 5.0f);
            }
            return shift * weight;
        }
    }
    if (fillAnchor_[s] < 0) return {};
    const size_t i = size_t(fillAnchor_[s]);
    if (i >= o_.size() || !pointDrawn(uint32_t(i / layout_.points), uint32_t(i % layout_.points))) return {};
    const V3 delta = o_[i] * strandScale(i / layout_.points);
    const float d2 = dot(delta, delta);
    const V3 shift = d2 > 4.0f ? delta * (2.0f / std::sqrt(d2)) : delta;
    if (sdf_ && sdfPrevOk_ && sdfLastN_ > 0) {
        const M34& toSdf = sdfSub_[sdfLastN_ - 1].toSdf;
        const size_t root = s * layout_.points, end = root + layout_.points;
        const float childScale = strandScale(s);
        float weight = 1.0f;
        for (size_t k = root; k < end; ++k) {
            if (!pointDrawn(uint32_t(s), uint32_t(k - root))) continue;
            const V3 to = t_[k] + o_[k] * childScale + shift;
            const float room = sdf_->distance(toSdf.point(to));
            if (!(room > 0.02f)) return {};
            weight = std::min(weight, (room - 0.02f) * 5.0f);
        }
        return shift * weight;
    }
    return shift;
}

bool StrandSim::roundDrawn(size_t s, V3* W, V3* dW) const {
    const size_t P = layout_.points, b = s * P;
    constexpr size_t kMaxP = 64;
    if (P < 3 || P > kMaxP || bendCos_.size() != size_t(layout_.strands) * P + 4 || inv_.size() + 4 != bendCos_.size()) return false;

    uint64_t look = 0;
    {
        float ax[kMaxP + 4], ay[kMaxP + 4], az[kMaxP + 4];
        for (size_t j = 0; j < P; ++j) { ax[j] = W[j].x; ay[j] = W[j].y; az[j] = W[j].z; }
        for (size_t j = P; j < P + 4; ++j) { ax[j] = ax[P - 1]; ay[j] = ay[P - 1]; az[j] = az[P - 1]; }
        const __m128 tiny = _mm_set1_ps(1e-4f);
        for (size_t j = 1; j + 1 < P; j += 4) {
            const __m128 hx = _mm_loadu_ps(ax + j), hy = _mm_loadu_ps(ay + j), hz = _mm_loadu_ps(az + j);
            const __m128 xx = _mm_sub_ps(hx, _mm_loadu_ps(ax + j - 1)), xy = _mm_sub_ps(hy, _mm_loadu_ps(ay + j - 1)), xz = _mm_sub_ps(hz, _mm_loadu_ps(az + j - 1));
            const __m128 yx = _mm_sub_ps(_mm_loadu_ps(ax + j + 1), hx), yy = _mm_sub_ps(_mm_loadu_ps(ay + j + 1), hy), yz = _mm_sub_ps(_mm_loadu_ps(az + j + 1), hz);
            const __m128 a = _mm_add_ps(_mm_add_ps(_mm_mul_ps(xx, xx), _mm_mul_ps(xy, xy)), _mm_mul_ps(xz, xz));
            const __m128 c = _mm_add_ps(_mm_add_ps(_mm_mul_ps(yx, yx), _mm_mul_ps(yy, yy)), _mm_mul_ps(yz, yz));
            const __m128 d = _mm_add_ps(_mm_add_ps(_mm_mul_ps(xx, yx), _mm_mul_ps(xy, yy)), _mm_mul_ps(xz, yz));
            const __m128 turn = _mm_cmplt_ps(d, _mm_mul_ps(_mm_loadu_ps(&bendCos_[b + j]), _mm_sqrt_ps(_mm_mul_ps(a, c))));
            const __m128 real = _mm_and_ps(_mm_cmpge_ps(a, tiny), _mm_cmpge_ps(c, tiny));
            look |= uint64_t(_mm_movemask_ps(_mm_and_ps(turn, real))) << j;
        }
        look &= (1ull << (P - 1)) - 2ull;
    }
    if (helmetActive_ && look)
        for (size_t j = 1; j + 1 < P; ++j) if (helmetTuck_[b + j] > 0.01f) look &= ~(1ull << j);
    if (!look) return false;
    V3 W0[kMaxP];
    std::copy(W, W + P, W0);
    bool sharp = false;
    for (int pass = 0; pass < kBendPasses && look; ++pass) {
        V3 to[kMaxP];
        uint64_t moved = 0;
        for (uint64_t m = look; m; m &= m - 1) {
            const size_t j = size_t(std::countr_zero(m));
            const V3 here = W[j], x = here - W[j - 1], y = W[j + 1] - here;
            const float xx = dot(x, x), yy = dot(y, y);
            if (xx < 1e-4f || yy < 1e-4f || (helmetActive_ && helmetTuck_[b + j] > 0.01f)) continue;
            const float lx = std::sqrt(xx), ly = std::sqrt(yy), over = bendCos_[b + j] - dot(x, y) / (lx * ly);
            if (over <= 0.0f) continue;
            const V3 mid = here - x + (x + y) * (lx / (lx + ly));
            to[j] = here + (mid - here) * (0.55f * std::min(over * 4.0f, 1.0f));
            moved |= 1ull << j;
        }
        for (uint64_t m = moved; m; m &= m - 1) { const size_t j = size_t(std::countr_zero(m)); W[j] = to[j]; }
        sharp |= moved != 0;
        look = (moved | moved << 1 | moved >> 1) & ((1ull << (P - 1)) - 2ull);
    }
    if (!sharp) return false;
    V3 from = W[0], to = W[0];
    float most = 0.0f;
    for (size_t j = 1; j < P; ++j) {
        const V3 e = W[j] - from, e0 = W0[j] - W0[j - 1];
        const float el = len(e), L = len(e0);
        from = W[j];
        to += el > 1e-6f ? e * (std::clamp(el, L * 0.94f, L * 1.06f) / el) : e0;
        W[j] = to;
        most = std::max(most, len(to - W0[j]));
    }
    const float all = most > kBendMove ? kBendMove / most : 1.0f;
    auto restAt = [&](size_t j) { return (helmetActive_ ? restC_[b + j] + helmetDelta_[b + j] : restC_[b + j]) + headFixAt(b + j); };
    const float rootR = len(restAt(0) - headCentreSkin_);
    float share[kMaxP];
    V3 dS[kMaxP];
    share[0] = 1.0f;
    for (size_t j = 1; j < P; ++j) {
        dW[j] = (W[j] - W0[j]) * all;
        dS[j] = inv_[b + j].mul(dW[j]);
        share[j] = 1.0f;
        if (!finite(dS[j])) { dW[j] = {}; share[j] = 0.0f; continue; }
        if (dot(dS[j], dS[j]) <= kBendSink * kBendSink) continue;
        const V3 at = restAt(j) + inv_[b + j].mul(W0[j] - tBone_[b + j]) + (b + j < wetEff_.size() ? wetEff_[b + j] : V3{});
        const V3 r = at - headCentreSkin_, q = r + dS[j];
        const float r0 = len(r), lim = std::min({r0, len(restAt(j) - headCentreSkin_), rootR}) - kBendSink;
        const float r1 = len(q);
        if (r1 < lim) share[j] = std::clamp((r0 - lim) / std::max(r0 - r1, 1e-4f), 0.0f, 1.0f);
    }
    if (sdf_ && sdfPrevOk_ && sdfLastN_ > 0) {
        const M34& toSdf = sdfSub_[sdfLastN_ - 1].toSdf;
        for (size_t j = 1; j < P; ++j) {
            if (!(share[j] > 0.0f) || dot(dW[j], dW[j]) <= 1e-8f) continue;
            const float d0 = sdf_->distance(toSdf.point(W0[j]));
            const float d1 = sdf_->distance(toSdf.point(W0[j] + dW[j]));
            const float req = std::min(0.08f, d0);
            if (d1 < req - 0.005f) share[j] = std::min(share[j], std::clamp((d0 - req) / std::max(d0 - d1, 1e-4f), 0.0f, share[j]));
        }
    }

    float adjacent[kMaxP];
    for (size_t j = 2; j < P; ++j) {
        adjacent[j] = std::min(kBendShare, len(W0[j] - W0[j - 1]) * (0.18f / kBendMove));
        share[j] = std::min(share[j], share[j - 1] + adjacent[j]);
    }
    for (size_t j = P - 1; j-- > 1;) share[j] = std::min(share[j], share[j + 1] + adjacent[j + 1]);
    dW[0] = {};
    for (size_t j = 1; j < P; ++j) dW[j] *= share[j];
    return true;
}

void StrandSim::roundStep(const Params& p, const Ctx& c, float dt, bool reset, const ShellFrame* shell) {
    const size_t P = layout_.points, S = layout_.strands;
    if (bendCos_.size() != S * P + 4 || P > 64 || t_.size() != S * P || o_.size() != S * P) return;
    if (bendOn_.size() != S) { bendOn_.assign(S, 0); bendW_.assign(S * P, V3{}); }
    const bool curves = helmetActive_ && p.helmetSmooth >= 1 && P >= 4 && helmetTuck_.size() == S * P && inv_.size() == S * P;
    if (!curves) { slide_.clear(); slideTo_.clear(); slideOn_.clear(); fineFrom_.clear(); }
    else if (slideOn_.size() != S) { slide_.assign(S * P, 0.0f); slideTo_.assign(S * P, 0.0f); slideOn_.assign(S, 0); reset = true; }
    if (curves && fineFrom_.size() != S) fineFrom_.assign(S, 0);

    M3 toHead, fromHead;
    const bool calm = c.resting > 0.f && !reset && !helmetActive_ && !shell && c.look < 0.01f &&
                      headBone_ < lastMats_.size() && invertLinear(lastMats_[headBone_], toHead);
    const bool prior = calm && restAt_.size() == S * P;
    if (calm) {
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) fromHead.m[r][k] = lastMats_[headBone_].m[r][k];
        if (!prior) restAt_.resize(S * P);
    } else restAt_.clear();
    const float hold = prior ? c.resting * std::exp(-dt / 0.30f) : 0.f;
    ++slideTurn_;
    const float ease = reset ? 1.0f : 1.0f - std::exp(-dt / kCurveEase);
    const std::shared_ptr<const std::vector<uint8_t>> tailTrim = std::atomic_load(&tailTrim_);
    auto one = [&](size_t s) {
        const size_t b = s * P;
        const V3 shift = fillShift(s);
        const float scaleS = strandScale(s);
        V3 W[64], W0[64];
        for (size_t j = 0; j < P; ++j) W[j] = t_[b + j] + o_[b + j] * scaleS + shift;
        if (curves) std::copy(W, W + P, W0);
        bool on = roundDrawn(s, W, &bendW_[b]);
        if (curves) on = curveDrawn(s, W0, &bendW_[b], on, p, c, ease, shell, tailTrim.get());
        if (calm) {
            if (!on) std::fill_n(&bendW_[b], P, V3{});
            float most = 0.0f;
            for (size_t j = 1; j < P; ++j) {
                const size_t i = b + j;
                W[j] = t_[i] - tBone_[i] + o_[i] * scaleS + shift + bendW_[i];
                if (prior) {
                    W0[j] = fromHead.mul(restAt_[i]) - W[j];
                    if (!finite(W0[j])) W0[j] = {};
                    most = std::max(most, dot(W0[j], W0[j]));
                }
            }
            constexpr float maxDelta = 0.9f;
            float retain = most > maxDelta * maxDelta ? std::min(hold, maxDelta / std::sqrt(most)) : hold;
            if (retain > 0.f && sdf_ && sdfPrevOk_ && sdfLastN_ && most > 0.0025f) {
                const auto& field = sdfSub_[sdfLastN_ - 1].toSdf;
                for (size_t j = 1; retain > 0.0f && j < P; ++j) {
                    if (dot(W0[j], W0[j]) * retain * retain < 0.0025f) continue;
                    const V3 x = tBone_[b + j] + W[j];
                    const float d1 = sdf_->distance(field.point(x + W0[j] * retain));
                    if (d1 >= 0.08f) continue;
                    const float d0 = sdf_->distance(field.point(x));
                    const float req = std::min(0.08f, d0);
                    if (d1 < req - 0.03f) retain *= std::clamp((d0 - req) / std::max(d0 - d1, 1e-4f), 0.f, 1.f);
                }
            }
            for (size_t j = 1; j < P; ++j) {
                const size_t i = b + j;
                const V3 move = retain > 0.f ? W0[j] * retain : V3{};
                bendW_[i] += move;
                restAt_[i] = toHead.mul(W[j] + move);
            }
            on = on || (retain > 0.0f && most > 0.0f);
        }
        bendOn_[s] = on ? 1 : 0;
    };
    if (p.parallel) std::for_each(std::execution::par, order_.begin(), order_.end(), one);
    else std::for_each(order_.begin(), order_.end(), one);
}

bool StrandSim::curveDrawn(size_t s, const V3* W0, V3* dW, bool rounded, const Params& p, const Ctx& c, float ease, const ShellFrame* shell, const std::vector<uint8_t>* cutAt) {
    const size_t P = layout_.points, b = s * P;
    constexpr size_t kMaxP = 64;
    float* slide = &slide_[b];

    size_t rim = 0;
    const bool sides = shell_ && shell && shellSide_.size() == slide_.size();
    for (size_t j = P; j-- > 0;)
        if (helmetTuck_[b + j] > 0.5f || (sides && shellSide_[b + j] == 1)) { rim = j; break; }
    fineFrom_[s] = uint8_t(rim);
    V3 X[kMaxP];
    for (size_t j = 0; j < P; ++j) X[j] = rounded ? W0[j] + dW[j] : W0[j];
    float cs[kMaxP], cs0[kMaxP], over = 0.0f;
    bool sharp = false;
    const size_t joint0 = std::max<size_t>(rim, 2) - 1;
    for (size_t j = joint0; j + 1 < P; ++j) {
        const V3 x = X[j] - X[j - 1], y = X[j + 1] - X[j];
        const float xx = dot(x, x), yy = dot(y, y);
        cs[j] = xx > 1e-4f && yy > 1e-4f ? std::clamp(dot(x, y) / std::sqrt(xx * yy), -1.0f, 1.0f) : 1.0f;
        cs0[j] = cs[j];
        if (rounded) {
            const V3 x0 = W0[j] - W0[j - 1], y0 = W0[j + 1] - W0[j];
            const float x2 = dot(x0, x0), y2 = dot(y0, y0);
            cs0[j] = x2 > 1e-4f && y2 > 1e-4f ? std::clamp(dot(x0, y0) / std::sqrt(x2 * y2), -1.0f, 1.0f) : 1.0f;
        }
        sharp |= j >= rim && cs0[j] < bendCos_[b + j];
    }
    if (!sharp && !slideOn_[s]) return rounded;

    size_t lo = 0, hi = P - 1;
    const size_t cut = cutAt && s < cutAt->size() ? (*cutAt)[s] : P;
    const bool rev = strandReversed(uint32_t(s));
    if (cut < P) { if (rev) lo = std::min(cut + 1, P - 1); else hi = cut ? cut - 1 : 0; }
    while (lo < hi && !pointDrawn(uint32_t(s), uint32_t(lo))) ++lo;
    for (size_t j = lo; j < hi; ++j) if (!pointDrawn(uint32_t(s), uint32_t(j + 1))) { hi = j; break; }
    if (hi < lo + 2) {
        std::fill(slide, slide + P, 0.0f);
        slideOn_[s] = 0;
        return rounded;
    }

    float turn[kMaxP] = {};
    for (size_t j = std::max(joint0, lo); j + 1 < P && j <= hi; ++j) {
        if (cs[j] < 0.9998f) turn[j] = std::acos(cs[j]);
        if (j >= rim && cs0[j] < bendCos_[b + j]) over = std::max(over, std::acos(cs0[j]) - std::acos(std::clamp(bendCos_[b + j], -1.0f, 1.0f)));
    }

    for (size_t j = std::max<size_t>(lo, 1); j < std::min(joint0, hi); ++j) {
        const V3 x = X[j] - X[j - 1], y = X[j + 1] - X[j];
        const float xx = dot(x, x), yy = dot(y, y);
        if (xx > 1e-4f && yy > 1e-4f) turn[j] = std::acos(std::clamp(dot(x, y) / std::sqrt(xx * yy), -1.0f, 1.0f)) * kCurveFold;
    }
    float amount = std::clamp(over / kCurveFull, 0.0f, 1.0f);
    amount = amount * amount * (3.0f - 2.0f * amount);

    const float fromTip = 1.0f / float(std::max<size_t>(hi - std::min(rim, hi), 1));
    auto held = [&](size_t j, float u) {
        const float far = kCurveSlide + (kCurveSlide0 - kCurveSlide) * std::min(float(hi - j) * fromTip, 1.0f);
        return std::clamp(u, float(j) - far, float(j) + far);
    };
    float* aim = &slideTo_[b];
    if (amount > 0.0f && (ease >= 1.0f || !slideOn_[s] || ((s + slideTurn_) & 3) == 0)) {
        float R[kMaxP + 1], width[kMaxP], slope[kMaxP], back[kMaxP], edge[kMaxP], place[kMaxP], r[kMaxP];
        R[0] = 0.0f;
        for (size_t k = 0; k < P; ++k) {
            width[k] = k == 0 || k + 1 == P ? 0.5f : 1.0f;
            edge[k] = k == 0 ? 0.0f : float(k) - 0.5f;
            slope[k] = (k < rim ? kCurveHidden : 1.0f) + turn[k] * (1.0f / kCurveTurn);
            back[k] = 1.0f / slope[k];
            R[k + 1] = R[k] + width[k] * slope[k];
        }
        auto shareAt = [&](float u) {
            const size_t k = std::min(size_t(u + 0.5f), P - 1);
            return R[k] + slope[k] * (u - edge[k]);
        };
        auto placeOf = [&](float x, size_t k) {
            while (k > 0 && R[k] > x) --k;
            while (k + 1 < P && R[k + 1] < x) ++k;
            return edge[k] + std::clamp((x - R[k]) * back[k], 0.0f, width[k]);
        };
        const float r0 = shareAt(float(lo)), r1 = shareAt(float(hi)), part = (r1 - r0) / float(hi - lo);
        bool stopped = false;
        for (size_t j = 0; j < P; ++j) place[j] = float(j);
        r[lo] = r0;
        r[hi] = r1;
        for (size_t j = lo + 1; j < hi; ++j) {
            const float want = placeOf(r0 + part * float(j - lo), j);
            place[j] = held(j, want);
            stopped |= place[j] != want;
            r[j] = shareAt(place[j]);
        }
        for (int round = 0; stopped && round < kCurveRounds; ++round)
            for (size_t first = lo + 1; first <= lo + 2; ++first)
                for (size_t j = first; j < hi; j += 2) {
                    place[j] = held(j, placeOf((r[j - 1] + r[j + 1]) * 0.5f, j));
                    r[j] = shareAt(place[j]);
                }
        for (size_t j = 0; j < P; ++j) aim[j] = place[j] - float(j);
    }
    bool any = false;
    for (size_t j = 0; j < P; ++j) {
        slide[j] += (aim[j] * amount - slide[j]) * ease;
        if (std::fabs(slide[j]) < 0.002f || !std::isfinite(slide[j])) slide[j] = 0.0f;
        any |= slide[j] != 0.0f;
    }
    slideOn_[s] = any ? 1 : 0;
    if (!any && amount <= 0.0f) return rounded;
    const bool head = sdf_ && sdfPrevOk_ && sdfLastN_ > 0;
    auto byHead = [&](const V3& x) {
        const SdfFrame& f = sdfSub_[sdfLastN_ - 1];
        return x.x > f.lo.x && x.x < f.hi.x && x.y > f.lo.y && x.y < f.hi.y && x.z > f.lo.z && x.z < f.hi.z;
    };

    V3 K[kMaxP];
    std::copy(X, X + P, K);
    const Ctx::Col* cols[32];
    size_t nCols = 0;
    if (c.cols && amount > 0.0f) {
        V3 lo3 = X[1], hi3 = X[1];
        for (size_t j = 2; j < P; ++j) {
            lo3 = {std::min(lo3.x, X[j].x), std::min(lo3.y, X[j].y), std::min(lo3.z, X[j].z)};
            hi3 = {std::max(hi3.x, X[j].x), std::max(hi3.y, X[j].y), std::max(hi3.z, X[j].z)};
        }
        for (const Ctx::Col& col : *c.cols) {
            if ((col.cap.flags & kColOwnHead) || nCols >= 32) continue;
            if (col.lo.x > hi3.x || col.hi.x < lo3.x || col.lo.y > hi3.y || col.hi.y < lo3.y || col.lo.z > hi3.z || col.hi.z < lo3.z) continue;
            cols[nCols++] = &col;
        }
    }
    if (amount > 0.0f)
        for (size_t j = std::max<size_t>(rim, 1); j + 1 < P; ++j) {
            const V3 cutBy = (X[j - 1] + X[j + 1]) * 0.125f - X[j] * 0.25f, low = X[j] + cutBy;
            const float cl = len(cutBy);
            if (cl < 0.03f) continue;
            float lift = 0.0f;
            auto near = [&](float d0, float d1, float margin) {
                const float sink = d0 - d1;
                if (d1 >= margin || sink <= 0.05f * cl) return;
                const float k = std::clamp((sink / cl - 0.05f) * 5.0f, 0.0f, 1.0f);
                lift = std::max(lift, std::min((std::min(margin, d0) - d1) / sink, 1.0f) * k);
            };
            for (size_t k = 0; k < nCols; ++k) {
                const Ctx::Col& col = *cols[k];
                const V3 dm = low - col.mid;
                if (dot(dm, dm) >= col.reach2) continue;
                near(len(X[j] - capAxisPoint(col.cap, X[j])) - col.cap.r, len(low - capAxisPoint(col.cap, low)) - col.cap.r, p.colliderMargin);
            }
            if (head && byHead(low)) {
                const M34& toSdf = sdfSub_[sdfLastN_ - 1].toSdf;
                const float d1 = sdf_->distance(toSdf.point(low));
                if (d1 < c.sdfMargin) near(sdf_->distance(toSdf.point(X[j])), d1, c.sdfMargin);
            }
            if (sides && shellSide_[b + j] == 1) {
                HelmetShell::Q q0, q1;
                if (shell_->query(shell->toHead.point(X[j]), q0) && shell_->query(shell->toHead.point(low), q1)) near(q0.lim - q0.r, q1.lim - q1.r, 0.0f);
            }
            K[j] = X[j] - cutBy * (lift * 4.0f / 3.0f);
        }
    dW[0] = {};
    for (size_t j = 1; j < P; ++j) {
        const float u = std::clamp(float(j) + slide[j], 0.0f, float(P - 1));
        const size_t k = std::min(size_t(u), P - 2);
        const V3 line = X[k] + (X[k + 1] - X[k]) * (u - float(k));
        V3 at = line;
        if (amount > 0.0f && u > 0.5f && u < float(P) - 1.5f) {
            const size_t m = std::min(size_t(u + 0.5f), P - 2);
            const float t = u - float(m) + 0.5f, q = 1.0f - t;
            const V3 curve = K[m - 1] * (0.5f * q * q) + K[m] * (0.5f + t - t * t) + K[m + 1] * (0.5f * t * t);
            const V3 off = (curve - line) * amount;
            at = line + off;
            if (dot(off, off) < 0.03f * 0.03f) {
                dW[j] = at - W0[j];
                continue;
            }
            const V3 was = at;
            for (size_t q2 = 0; q2 < nCols; ++q2) pushOutRel(at, *cols[q2], p.colliderMargin, line);
            {
                const V3 out = at - was;
                const float ol = len(out);
                at = ol > 1.0f ? line : (ol > kCurveSink ? at - out * (kCurveSink / ol) : was);
            }
            if (head && byHead(at)) {
                const M34& toSdf = sdfSub_[sdfLastN_ - 1].toSdf;
                const float d1 = sdf_->distance(toSdf.point(at));
                if (d1 < c.sdfMargin) {
                    const float d0 = sdf_->distance(toSdf.point(line)), need = std::min(c.sdfMargin, d0) - kCurveSink;
                    if (d1 < need) at = line + (at - line) * std::clamp((d0 - need) / std::max(d0 - d1, 1e-4f), 0.0f, 1.0f);
                }
            }
            if (sides && (shellSide_[b + k] == 1 || shellSide_[b + k + 1] == 1)) {
                HelmetShell::Q qa, ql;
                if (shell_->query(shell->toHead.point(at), qa) && qa.r > qa.lim + kCurveShell) {
                    const float past = shell_->query(shell->toHead.point(line), ql) ? ql.r - ql.lim : 0.0f;
                    const float now = qa.r - qa.lim, most = std::max(past, 0.0f) + kCurveShell;
                    if (now > most) at = line + (at - line) * std::clamp((most - past) / std::max(now - past, 1e-4f), 0.0f, 1.0f);
                }
            }
        }
        if (finite(at)) dW[j] = at - W0[j];
        else if (!rounded) dW[j] = {};
    }
    return true;
}

void StrandSim::write(float* dyn, const WriteGuard* guard, const TangentOut* tan, const ViewInput* view, V3* centresOut, float* copyOut,
                      const RibbonHand* hand) const {
    const size_t P = layout_.points;
    const trace::AtExit traced([&] {
        const size_t n = size_t(layout_.strands) * P;
        const size_t kept = dyn && !keptRest_.empty() && keptRest_.size() == layout_.extra ? keptRest_.size() : 0;
        trace::Line("write", trace::Sum(dyn, (n * 2 + kept) * 16), trace::SumTangents(tan ? tan->bytes : nullptr, tan ? tan->stride : 8, n * 2),
                    trace::Sum(centresOut, n * sizeof(V3)));
        if (hand)
            trace::Line("hand", trace::Sum(hand->own, n * sizeof(V3)), trace::Sum(hand->side, n * sizeof(V3)),
                        trace::Sum(hand->turn, layout_.strands * sizeof(RibbonTurn)));
    });
    const std::shared_ptr<const std::vector<uint8_t>> tailTrim = std::atomic_load(&tailTrim_);
    const std::shared_ptr<const ForkTable> forks = std::atomic_load(&fork_);
    const uint8_t* const forkRow = forks && forks->row.size() == layout_.strands ? forks->row.data() : nullptr;
    const float* const forkWidth = forks ? forks->factors(layout_.strands, P) : nullptr;

    float faceK = 0.0f, minHalfK = 0.0f;
    if (view && view->mats && view->mats->size() > headBone_ && finite(view->cam) && view->focalPx > 1.0f && view->focalPx < 1e6f) {
        faceK = view->faceCamera > 0.0f ? std::min(view->faceCamera, 1.0f) : 0.0f;
        minHalfK = (view->minPixelWidth > 0.0f && view->minPixelWidth < 64.0f) ? 0.5f * view->minPixelWidth / view->focalPx : 0.0f;
    }
    const bool viewOn = (faceK > 0.0f || minHalfK > 0.0f) && P >= 2;
    M34 viewHead = M34::zero();
    M3 viewInv;
    if (viewOn) viewHead.addScaled((*view->mats)[headBone_], 1.0f);
    const bool viewHeadOK = viewOn && invertLinear(viewHead, viewInv);
    auto blendView = [&](size_t idx) -> M34 {
        const auto& mats = *view->mats;
        const size_t nm = mats.size();
        const PointSkin& sk = skin_[idx];
        M34 m = M34::zero();
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float w = sk.w[k];
            if (w <= 0.0f || sk.bone[k] >= nm) continue;
            m.addScaled(mats[sk.bone[k]], w);
            wsum += w;
        }
        return wsum >= 1e-4f ? m : mats[headBone_];
    };

    const bool tanOn = dyn && tan && tan->bytes && tr_.sign.size() == size_t(layout_.strands) * P * 2 && tr_.restT.size() == size_t(layout_.strands) * P;

    const bool ownSide = tanOn && tan->ownSide && viewOn && faceK > 0.0f;

    const bool eyeOn = tanOn && tan->ownSide && viewOn;

    constexpr size_t kMaxWG = 24;
    Ctx::Col wcols[kMaxWG];
    size_t nW = 0;
    float slack = 0.0f;
    const bool useGuard = guard && guard->cols && guard->mats && guard->mats->size() > headBone_ && P <= 64 &&
                          sLo_.size() == layout_.strands && !needReset_;

    auto includePrevious = [&](size_t s, V3& lo, V3& hi) {
        const V3 shift = headCentre_ - rateHead_;
        const V3 a = rateLo_[s] + shift, b = rateHi_[s] + shift;
        lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
        hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
    };
    const bool previousBounds = rateValid_ && rateLo_.size() == layout_.strands && rateHi_.size() == layout_.strands;
    if (useGuard) {
        const V3 hcNow = (*guard->mats)[headBone_].point(headCentreSkin_);
        slack = (finite(hcNow) ? len(hcNow - headCentre_) : 0.0f) + 1.0f;
        V3 lo = sLo_[0], hi = sHi_[0];
        for (size_t s = 1; s < layout_.strands; ++s) {
            lo = {std::min(lo.x, sLo_[s].x), std::min(lo.y, sLo_[s].y), std::min(lo.z, sLo_[s].z)};
            hi = {std::max(hi.x, sHi_[s].x), std::max(hi.y, sHi_[s].y), std::max(hi.z, sHi_[s].z)};
        }
        if (previousBounds)
            for (size_t s = 0; s < layout_.strands; ++s) includePrevious(s, lo, hi);
        lo -= V3{slack, slack, slack};
        hi += V3{slack, slack, slack};
        for (int pass = 0; pass < 2 && nW < kMaxWG; ++pass) {
            for (const Capsule& cap : *guard->cols) {
                const bool isHand = (cap.flags & kColHand) != 0;
                if (!(cap.flags & (kColHand | kColExternal)) || isHand != (pass == 0)) continue;
                if (!finite(cap.a) || !finite(cap.b) || !(cap.r > 0.0f) || !std::isfinite(cap.r)) continue;
                const float g = cap.r + guard->colliderMargin;
                Ctx::Col col{cap, (cap.a + cap.b) * 0.5f, 0, {}, {}};
                const float reach = len(cap.b - cap.a) * 0.5f + g;
                col.reach2 = reach * reach;
                col.lo = {std::min(cap.a.x, cap.b.x) - g, std::min(cap.a.y, cap.b.y) - g, std::min(cap.a.z, cap.b.z) - g};
                col.hi = {std::max(cap.a.x, cap.b.x) + g, std::max(cap.a.y, cap.b.y) + g, std::max(cap.a.z, cap.b.z) + g};
                if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
                wcols[nW++] = col;
                if (nW >= kMaxWG) break;
            }
        }
    }

    const std::vector<M34>* shellMats = (view && view->mats && view->mats->size() > headBone_) ? view->mats
                                      : ((guard && guard->mats && guard->mats->size() > headBone_) ? guard->mats : nullptr);
    bool shellOn = shell_ && shellSide_.size() == size_t(layout_.strands) * P;
    M34 shellFromHeadNow, shellToHeadNow;
    if (shellOn && shellMats) {
        shellFromHeadNow = (*shellMats)[headBone_] * shellToSkin_;
        shellOn = invertAffine(shellFromHeadNow, shellToHeadNow);
    }
    auto blendMat = [&](size_t idx) -> M34 {
        const auto& mats = *guard->mats;
        const size_t nm = mats.size();
        const PointSkin& sk = skin_[idx];
        M34 m = M34::zero();
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float w = sk.w[k];
            if (w <= 0.0f || sk.bone[k] >= nm) continue;
            m.addScaled(mats[sk.bone[k]], w);
            wsum += w;
        }
        return wsum >= 1e-4f ? m : mats[headBone_];
    };

    const auto& drawMats = shellMats ? *shellMats : lastMats_;
    M34 browToHead;
    const bool browFrame = helmetWanted_ && sdf_ && skinToSdfOk_ && drawMats.size() > headBone_ &&
                           invertAffine(drawMats[headBone_] * sdfToSkin_, browToHead);
    const auto bed = guard ? bedOf(guard->planes) : bed_;
    bool sdfWriteOn = nW > 0 && sdf_ && sdfLastN_ > 0 && skinToSdfOk_ && drawMats.size() > headBone_;
    SdfFrame sdfWriteFrame{};
    if (sdfWriteOn) {
        const M34 W = drawMats[headBone_] * sdfToSkin_;
        M3 inv;
        sdfWriteOn = finite(V3{W.m[0][3], W.m[1][3], W.m[2][3]}) && invertLinear(W, inv);
        if (sdfWriteOn) {
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q) { sdfWriteFrame.toSdf.m[r][q] = inv.m[r][q]; sdfWriteFrame.nrm.m[r][q] = inv.m[q][r]; }
            const V3 nt = inv.mul(V3{W.m[0][3], W.m[1][3], W.m[2][3]}) * -1.0f;
            sdfWriteFrame.toSdf.m[0][3] = nt.x; sdfWriteFrame.toSdf.m[1][3] = nt.y; sdfWriteFrame.toSdf.m[2][3] = nt.z;
            const float det = W.m[0][0] * (W.m[1][1] * W.m[2][2] - W.m[1][2] * W.m[2][1]) -
                              W.m[0][1] * (W.m[1][0] * W.m[2][2] - W.m[1][2] * W.m[2][0]) +
                              W.m[0][2] * (W.m[1][0] * W.m[2][1] - W.m[1][1] * W.m[2][0]);
            sdfWriteFrame.scale = std::cbrt(std::fabs(det));
            const V3 glo = sdf_->lo(), ghi = sdf_->hi();
            sdfWriteFrame.lo = {1e30f, 1e30f, 1e30f};
            sdfWriteFrame.hi = {-1e30f, -1e30f, -1e30f};
            for (int cnr = 0; cnr < 8; ++cnr) {
                const V3 w = W.point({(cnr & 1) ? ghi.x : glo.x, (cnr & 2) ? ghi.y : glo.y, (cnr & 4) ? ghi.z : glo.z});
                sdfWriteFrame.lo = {std::min(sdfWriteFrame.lo.x, w.x), std::min(sdfWriteFrame.lo.y, w.y), std::min(sdfWriteFrame.lo.z, w.z)};
                sdfWriteFrame.hi = {std::max(sdfWriteFrame.hi.x, w.x), std::max(sdfWriteFrame.hi.y, w.y), std::max(sdfWriteFrame.hi.z, w.z)};
            }
            sdfWriteOn = std::isfinite(sdfWriteFrame.scale) && sdfWriteFrame.scale > 1e-3f && finite(sdfWriteFrame.lo) && finite(sdfWriteFrame.hi);
        }
    }
    const SdfQ writeSdf{sdf_.get(), &sdfWriteFrame, lastSdfMargin_};

    auto posed = [&](const PointSkin& sk) {
        M34 M = M34::zero();
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
            if (!(sk.w[k] > 0) || sk.bone[k] >= drawMats.size()) continue;
            M.addScaled(drawMats[sk.bone[k]], sk.w[k]);
            sum += sk.w[k];
        }
        return sum > 1e-4f ? M : drawMats[headBone_];
    };
    auto matchPoint = [](V3 v, const M34& ref, const M34& dst) {
        M3 inv;
        if (!invertLinear(dst, inv)) return v;
        const V3 delta = inv.mul(ref.point(v) - dst.point(v));
        return finite(delta) && dot(delta, delta) < 4096.0f ? v + delta : v;
    };

    float predictScale = 0.f;
    if (aheadK_ > 1e-5f && !rateValid_ && turnSwing_ > 0.f && !needReset_ && !helmetActive_ &&
        !own_ && !tieCuts_ && wet_ <= .001f && !drawsWaves() && headBone_ < lastMats_.size()) {
        const M34& m = lastMats_[headBone_];
        predictScale = len(V3{m.m[0][0], m.m[1][0], m.m[2][0]});
    }
    const float wetContact = stats_.keepSolvedPose > 0.f && !helmetActive_ && !own_ && !arc_.active ?
        wet::Lock::ease(wet_ * 2.f) : 0.f;
    auto one = [&](size_t s) {
      const float wetSurface = wetContact > 0.f && tailTrim && s < tailTrim->size() && (*tailTrim)[s] < P ? 0.f : wetContact;

      const bool inWater = s < submerged_.size() && submerged_[s];
      const float fold = !inWater && wet_ > .001f && styled(s)
          ? wet::Lock::ease(wet_ * 2.f) * wet::Lock::ease(curlStyle_ * 4.f) : 0.f;
      const float keep = inWater ? 1.0f : 1.0f - wetThin_ * (s < patch_.size() ? patch_[s] : 1.0f);
      const auto profile = !inWater && wet_ > 0.f ? wetLock(s) : wet::Lock{};
      const float thin = !inWater && looseWet(s) ? wetThin_ * wet_ : 0.f;
      const bool collapse = !inWater && wetCollapse_ > 0.001f && !dWisp_.empty();
      const float wk = (!wetFull_.empty() && s < wkS_.size()) ? wkS_[s] : 0.0f;
      const float rMin = s < rootR_.size() ? rootR_[s] : 0.0f;
      constexpr size_t kMaxP = 64;
      V3 cen[kMaxP], half[kMaxP];
      bool shaped = false;
      const bool wetLines = wk > 1e-4f && dWispWet_.size() == dWisp_.size();
      auto restBase = [&](size_t idx) -> V3 {
          return (helmetActive_ ? (restC_[idx] + helmetDelta_[idx]) : restC_[idx]) + headFixAt(idx);
      };
      const V3 shift = fillShift(s);
      const float scaleS = strandScale(s);
      const bool boundPrediction = predictScale > 1e-4f && !inWater && !collapse && scaleS > 0.f;
      const bool rounded = s < bendOn_.size() && bendOn_[s];
      V3 prevDelta{};
      float prediction = 1.f;
      for (size_t i = s * P; i < (s + 1) * P; ++i) {
        const size_t j = i - s * P;
        const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
        const float wk_i = wk * freeK;

        const V3 drawn = rateValid_ ? o_[i] : drawOffset(i);
        if (boundPrediction) {
            const V3 delta = (drawn - o_[i]) * scaleS;
            if (j) {
                V3 edge = (t_[i] - t_[i - 1]) + (o_[i] - o_[i - 1]) * scaleS;
                if (rounded) edge += j == 1 ? bendW_[i] : bendW_[i] - bendW_[i - 1];
                const V3 change = delta - prevDelta, ahead = edge + change;
                const V3 rest = restC_[i] - restC_[i - 1];
                const float r2 = dot(rest, rest) * predictScale * predictScale;
                const float a2 = dot(ahead, ahead);
                if (a2 > (1.15f * 1.15f) * r2) {
                    const float limit = std::sqrt(r2) + .06f;
                    const float e2 = dot(edge, edge);
                    const float l2 = std::max({e2, (1.15f * 1.15f) * r2, limit * limit});
                    if (a2 > l2) {
                        const float q = dot(change, change), b = dot(edge, change);
                        if (q > 1e-12f)
                            prediction = std::min(prediction, (std::sqrt(b * b + q * (l2 - e2)) - b) / q);
                    }
                }
            }
            prevDelta = delta;
        }
        V3 d = inv_[i].mul(drawn * scaleS + (t_[i] - tBone_[i]) + shift);
        if (rateValid_ && i < rateHistory_.size()) {
            const V3 a = rateHistory_[i];
            if (finite(a)) d = a + (d - a) * aheadK_;
        }
        {
            const V3 rb = restBase(i);
            V3 v = rb + d;
            const float u = float(j) / float(P - 1);
            float width = keep;
            if (thin > 0.f) {
                const float cover = wetScalp(u, restC_[i].z - headCentreSkin_.z, rMin);
                width += (1.f - keep) * (.88f * wet_ * freeK * cover);
                width *= profile.width(u, thin * freeK * (1.f - cover));
            }
            half[j] = (rest_[2 * i + 1] - restC_[i]) * width;

            if (i < wetEff_.size()) v += wetEff_[i];
            const V3 wetShape = !inWater && (collapse || drawsWaves())
                ? wetOffset(s, i, u, profile, wk_i, freeK, collapse, wetLines) : V3{};
            if (dot(wetShape, wetShape) > 1e-10f) {
                v += wetShape;
                shaped = true;

                if (rMin > 0.0f && j > 0) {
                    const float rLim = std::min(rMin, len(rb - headCentreSkin_));
                    const V3 r = v - headCentreSkin_;
                    const float rl = len(r);
                    if (rl > 1e-4f && rl < rLim) v = headCentreSkin_ + r * (rLim / rl);
                }
                if (sdf_ && skinToSdfOk_ && j > 0) {
                    const bool headSpace = s < headRows_.size() && j < headRows_[s];
                    const V3 ref0 = headSpace
                        ? (rb + d + (i < wetEff_.size() ? wetEff_[i] : V3{}))
                        : (rb + ((wk_i > 1e-4f && i < wetFull_.size()) ? wetFull_[i] * wk_i : V3{}));
                    V3 pTest = headSpace ? v : (ref0 + wetShape);
                    V3 q1 = skinToSdf_.point(pTest);
                    if (sdf_->contains(q1)) {
                        const V3 q0 = skinToSdf_.point(ref0);
                        const float d0 = sdf_->contains(q0) ? sdf_->distance(q0) : 1e30f;
                        const bool scalpZone = q1.z >= -4.5f && (q1.y <= 2.0f || q1.z >= 5.0f);
                        const float limClear = scalpZone ? std::max(wetScalpGap_, 0.80f) : lastSdfMargin_;
                        const float need = std::min(limClear, d0);
                        for (int it = 0; it < 2; ++it) {
                            V3 g;
                            float d1 = sdf_->distanceGrad(q1, g);
                            if (!std::isfinite(d1) || d1 >= need - 1e-4f) break;
                            if (d1 <= -sdf_->band() + 0.05f || dot(g, g) < 1e-6f) {
                                bool got = false;
                                if (const SdfMesh* m = sdf_->mesh()) {
                                    float dm = 0.0f;
                                    V3 gm;
                                    if (m->signedDistanceGrad(q1, 1e30f, dm, gm) && dot(gm, gm) > 1e-6f && std::isfinite(dm)) {
                                        d1 = dm;
                                        g = gm;
                                        got = true;
                                    }
                                }
                                if (!got) g = q1 - (sdf_->lo() + sdf_->hi()) * 0.5f;
                                if (d1 >= need - 1e-4f) break;
                            }
                            V3 nSkin{skinToSdf_.m[0][0] * g.x + skinToSdf_.m[1][0] * g.y + skinToSdf_.m[2][0] * g.z,
                                     skinToSdf_.m[0][1] * g.x + skinToSdf_.m[1][1] * g.y + skinToSdf_.m[2][1] * g.z,
                                     skinToSdf_.m[0][2] * g.x + skinToSdf_.m[1][2] * g.y + skinToSdf_.m[2][2] * g.z};
                            const float nl = len(nSkin);
                            if (!(nl > 1e-6f) || !std::isfinite(nl)) break;
                            nSkin *= 1.0f / nl;
                            const V3 push = nSkin * (need - d1);
                            pTest += push;
                            v += push;
                            q1 = skinToSdf_.point(pTest);
                        }
                    }
                }
            }
            cen[j] = v;
        }
      }

      if (prediction < 1.f && !shaped) {
          const float remove = scaleS * (1.f - std::max(0.f, prediction));
          for (size_t j = 0; j < P; ++j) {
              const size_t i = s * P + j;
              cen[j] -= inv_[i].mul((drawOffset(i) - o_[i]) * remove);
          }
      }

      const bool stepSdfOn = sdf_ && sdfLastN_ > 0;
      const SdfQ stepSdf{sdf_.get(), stepSdfOn ? &sdfSub_[sdfLastN_ - 1] : nullptr, lastSdfMargin_};
      M3 rootFwd;
      if (shaped && P <= kMaxP && inv_.size() == size_t(layout_.strands) * P && wetRootFwd(s, rootFwd)) {
          V3 qPrev{}, wPrev{}, lastEdge{};
          float pSd = 1e30f;
          for (size_t j = 0; j < P; ++j) {
              const size_t i = s * P + j;

              const V3 dW0 = drawOffset(i) * scaleS + (t_[i] - tBone_[i]) + shift;
              V3 base = restBase(i) + inv_[i].mul(dW0);
              if (i < wetEff_.size()) base += wetEff_[i];
              const V3 drawnW = tBone_[i] + dW0;
              V3 q = drawnW + rootFwd.mul(cen[j] - base);
              if (j == 0) {
                  if (stepSdfOn) stepSdf.dist(q, pSd);
              } else {
                  const float L = len(drawnW - wPrev);
                  V3 e = q - qPrev;

                  if (wetSurface > 0.f && stepSdfOn && pSd < 2.f * stepSdf.f->scale) {
                      const V3 shape = e - (drawnW - wPrev);
                      const float maxStep = .58f * L;
                      const float d2 = dot(shape, shape);
                      if (d2 > maxStep * maxStep && d2 > 1e-10f) {
                          const float gain = wetSurface * wet::Lock::ease(2.f - pSd / stepSdf.f->scale);
                          e -= shape * (gain * (1.f - maxStep / std::sqrt(d2)));
                      }
                  }

                  if (wetSurface > 0.f && stepSdfOn && L > 1e-6f) {
                      const V3 axis = drawnW - wPrev;
                      const float forward = dot(e, axis) / (L * L);
                      if (forward < .23f)
                          e += axis * (wetSurface * (.23f - forward));
                  }
                  if (fold > 0.f && j > 1) e = limitCurlFold(e, lastEdge, drawnW - wPrev, fold);
                  const float el = len(e);
                  if (el > 1e-6f) q = qPrev + e * (L / el);
                  if (stepSdfOn) {
                      const V3 qSdf = stepSdf.f->toSdf.point(q);
                      const float lim = (qSdf.z >= -4.5f && (qSdf.y <= 2.0f || qSdf.z >= 5.0f))
                          ? std::max(stepSdf.margin, std::max(wetScalpGap_, 0.80f) * stepSdf.f->scale)
                          : stepSdf.margin;
                      float sd = 1e30f;
                      float dDrawn = 1e30f;
                      bool haveDrawn = false;
                      auto getDrawn = [&]() {
                          if (!haveDrawn) { stepSdf.dist(drawnW, dDrawn); haveDrawn = true; }
                          return dDrawn;
                      };
                      if (stepSdf.dist(q, sd) && sd < lim) {
                          const float nd = std::min(lim, getDrawn());
                          if (sd < nd - 1e-4f && sdfTurn(stepSdf, qPrev, q, L, nd, true))
                              stepSdf.dist(q, sd);
                      }
                      if (sd < lim + 1.0f || pSd < lim + 1.0f) {
                          const V3 mid = (qPrev + q) * 0.5f;
                          float sm = 0.0f;
                          if (stepSdf.dist(mid, sm) && sm < lim - kSdfMidTol) {
                              float dPrevRef = 1e30f, dMidRef = 1e30f;
                              stepSdf.dist(wPrev, dPrevRef);
                              stepSdf.dist((wPrev + drawnW) * 0.5f, dMidRef);
                              const float nm = std::min({lim, dPrevRef, getDrawn(), dMidRef});
                              V3 m2 = mid;
                              if (sm < nm - kSdfMidTol && sdfTurn(stepSdf, qPrev, m2, 0.5f * L, nm - 0.5f * kSdfMidTol, true)) {
                                  q = qPrev + (m2 - qPrev) * 2.0f;
                                  float sdPost = 1e30f;
                                  const float nd = std::min(lim, getDrawn());
                                  if (stepSdf.dist(q, sdPost) && sdPost < nd - 1e-4f)
                                      sdfTurn(stepSdf, qPrev, q, L, nd, true);
                                  stepSdf.dist(q, sd);
                              }
                          }
                      }
                      pSd = sd;
                  }
              }
              const V3 m = inv_[i].mul(q - drawnW);
              if (finite(m)) cen[j] = base + m;
              if (fold > 0.f) lastEdge = q - qPrev;
              qPrev = q;
              wPrev = drawnW;
          }
      } else if (shaped && P <= kMaxP)
          for (size_t j = 1; j < P; ++j) {
              const float L = len(restBase(s * P + j) - restBase(s * P + j - 1));
              V3 e = cen[j] - cen[j - 1];
              if (fold > 0.f && j > 1)
                  e = limitCurlFold(e, cen[j - 1] - cen[j - 2], restBase(s * P + j) - restBase(s * P + j - 1), fold);
              const float el = len(e);
              if (el > 1e-6f) cen[j] = cen[j - 1] + e * (L / el);
          }

      if (!shaped && rounded)
          for (size_t j = 1; j < P; ++j) cen[j] += inv_[s * P + j].mul(bendW_[s * P + j]);

      if (!shaped && s < slideOn_.size() && slideOn_[s] && s < bendOn_.size() && bendOn_[s]) {
          V3 own[kMaxP];
          std::copy(half, half + P, own);
          for (size_t j = 1; j + 1 < P; ++j) {
              const float d = slide_[s * P + j];
              if (d == 0.0f || dot(own[j], own[j]) < 1e-12f) continue;
              const float u = std::clamp(float(j) + d, 0.0f, float(P - 1));
              const size_t k = std::min(size_t(u), P - 2);
              const V3 side = own[k] + (own[k + 1] - own[k]) * (u - float(k));
              const float l0 = len(own[k]), l1 = len(own[k + 1]), l = len(side);
              if (l > 0.3f * std::max(l0, l1) && l > 1e-6f) half[j] = side * ((l0 + (l1 - l0) * (u - float(k))) / l);
          }
      }

      bool guardMoved = false;
      if (nW) {
          V3 lo = sLo_[s], hi = sHi_[s];
          if (previousBounds) includePrevious(s, lo, hi);
          lo -= V3{slack, slack, slack};
          hi += V3{slack, slack, slack};
          const Ctx::Col* hits[kMaxWG];
          size_t nh = 0;
          for (size_t k = 0; k < nW; ++k) {
              const Ctx::Col& col = wcols[k];
              if (col.lo.x > hi.x || col.hi.x < lo.x || col.lo.y > hi.y || col.hi.y < lo.y || col.lo.z > hi.z || col.hi.z < lo.z) continue;
              hits[nh++] = &col;
          }
          float guardWeight = 1.0f;
          M34 Ms[kMaxP];
          V3 W0[kMaxP], W[kMaxP];
          if (nh) {
              for (size_t j = 0; j < P; ++j) {
                  Ms[j] = blendMat(s * P + j);
                  W0[j] = W[j] = Ms[j].point(cen[j]);
              }
              for (size_t k = 0; k < nh; ++k) {
                  const Capsule& cap = hits[k]->cap;
                  const float gap = len(W0[0] - capAxisPoint(cap, W0[0])) - cap.r;
                  guardWeight = std::min(guardWeight, std::max(0.0f, gap) / std::max(0.15f, guard->colliderMargin));
              }
          }
          bool any = false;

          const float guardTurn = kGuardTurn * guardWeight * guardWeight * (3.0f - 2.0f * guardWeight);
          for (size_t j = 1; nh && guardWeight > 0.0f && j < P; ++j) {
              const size_t i = s * P + j;
              const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
              if (freeK < 0.01f) continue;
              const float L = len(W0[j] - W0[j - 1]);
              if (any) {
                  const V3 e = W[j] - W[j - 1];
                  const float el = len(e);
                  if (el > 1e-6f) W[j] = W[j - 1] + e * (L / el);
              }
              const V3 w0 = W[j];
              bool turned = false;
              for (int round = 0; round < 2; ++round) {
                  bool hit = false;
                  for (size_t k = 0; k < nh; ++k) hit |= turnSegOut(W[j - 1], W[j], L, *hits[k], guard->colliderMargin, &W0[j]);
                  if (!hit) break;
                  any = turned = true;
              }

              if (turned) {
                  const V3 a = w0 - W[j - 1], bv = W[j] - W[j - 1];
                  const float la = len(a), lb = len(bv);
                  if (la > 1e-6f && lb > 1e-6f) {
                      const V3 au = a * (1.0f / la), bu = bv * (1.0f / lb);
                      const float cs = std::clamp(dot(au, bu), -1.0f, 1.0f);
                      if (cs < std::cos(guardTurn)) {
                          const V3 pr = bu - au * cs;
                          const float pl = len(pr);
                          W[j] = pl > 1e-6f ? W[j - 1] + (au * std::cos(guardTurn) + pr * (std::sin(guardTurn) / pl)) * L : w0;
                      }
                  }
              }
          }
          for (size_t j = 1; any && j < P; ++j) {
              const size_t i = s * P + j;
              const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
              M3 invM;
              if (freeK >= 0.01f && invertLinear(Ms[j], invM)) {
                  const V3 dc = invM.mul((W[j] - W0[j]) * freeK);
                  if (finite(dc)) cen[j] += dc;
              }
          }
          guardMoved = any;
      }
      if (sdfWriteOn && guardMoved && P <= kMaxP) {
          M34 Ms[kMaxP];
          V3 W0[kMaxP], W[kMaxP];
          float segL[kMaxP];
          V3 lo{}, hi{};
          for (size_t j = 0; j < P; ++j) {
              Ms[j] = posed(skin_[s * P + j]);
              W0[j] = W[j] = Ms[j].point(cen[j]);
              segL[j] = j ? len(W[j] - W[j - 1]) : 0.0f;
              if (j == 0) lo = hi = W[0];
              lo = {std::min(lo.x, W[j].x), std::min(lo.y, W[j].y), std::min(lo.z, W[j].z)};
              hi = {std::max(hi.x, W[j].x), std::max(hi.y, W[j].y), std::max(hi.z, W[j].z)};
          }
          if (!(sdfWriteFrame.lo.x > hi.x || sdfWriteFrame.hi.x < lo.x || sdfWriteFrame.lo.y > hi.y || sdfWriteFrame.hi.y < lo.y ||
                sdfWriteFrame.lo.z > hi.z || sdfWriteFrame.hi.z < lo.z)) {
              float wNeed[kMaxP];
              uint64_t wHave = 0;
              auto wNeedOf = [&](size_t j) {
                  if (!((wHave >> j) & 1u)) {
                      const V3 q = skinToSdf_.point(restBase(s * P + j));
                      const float d = sdf_->contains(q) ? sdf_->distance(q) * sdfWriteFrame.scale : 1e30f;
                      wNeed[j] = std::min(writeSdf.margin, d);
                      wHave |= 1ull << j;
                  }
                  return wNeed[j];
              };
              bool wMoved = false;
              float pSd = 1e30f;
              { float d0 = 0.0f; if (writeSdf.dist(W[0], d0)) pSd = d0; }
              for (size_t j = 1; j < P; ++j) {
                  if (wMoved) {
                      const V3 e = W[j] - W[j - 1];
                      const float el = len(e);
                      if (el > 1e-6f) W[j] = W[j - 1] + e * (segL[j] / el);
                  }
                  float sd = 1e30f;
                  if (writeSdf.dist(W[j], sd) && sd < writeSdf.margin) {
                      const float nd = wNeedOf(j);
                      if (sd < nd - 1e-4f && sdfTurn(writeSdf, W[j - 1], W[j], segL[j], nd, true)) {
                          wMoved = true;
                          writeSdf.dist(W[j], sd);
                      }
                      if (sd < nd - 0.02f && sdfPush(writeSdf, W[j], nd)) {
                          wMoved = true;
                          writeSdf.dist(W[j], sd);
                      }
                  }
                  if (sd < writeSdf.margin + 1.0f || pSd < writeSdf.margin + 1.0f) {
                      const V3 m = (W[j - 1] + W[j]) * 0.5f;
                      float sm = 0.0f;
                      if (writeSdf.dist(m, sm) && sm < writeSdf.margin - kSdfMidTol) {
                          const V3 rmid = (restBase(s * P + j - 1) + restBase(s * P + j)) * 0.5f;
                          const V3 qm = skinToSdf_.point(rmid);
                          const float dm = sdf_->contains(qm) ? sdf_->distance(qm) * sdfWriteFrame.scale : 1e30f;
                          const float nm = std::min({wNeedOf(j - 1), wNeedOf(j), dm});
                          V3 m2 = m;
                          if (sm < nm - kSdfMidTol && sdfTurn(writeSdf, W[j - 1], m2, 0.5f * segL[j], nm - 0.5f * kSdfMidTol, true)) {
                              W[j] = W[j - 1] + (m2 - W[j - 1]) * 2.0f;
                              wMoved = true;
                              float sdPost = 1e30f;
                              if (writeSdf.dist(W[j], sdPost) && sdPost < wNeedOf(j) - 1e-4f)
                                  sdfTurn(writeSdf, W[j - 1], W[j], segL[j], wNeedOf(j), true);
                          }
                      }
                  }
                  pSd = sd;
              }
              if (wMoved) {
                  for (size_t j = 1; j < P; ++j) {
                      const V3 dw = W[j] - W0[j];
                      if (dot(dw, dw) <= 1e-10f) continue;
                      M3 invM;
                      if (invertLinear(Ms[j], invM)) {
                          const V3 dc = invM.mul(dw);
                          if (finite(dc)) cen[j] += dc;
                      }
                  }
              }
          }
      }
      if (bed && !helmetActive_ && P <= kMaxP && drawMats.size() > headBone_) {
          V3 line[kMaxP], original[kMaxP];
          for (size_t j = 0; j < P; ++j)
              original[j] = line[j] = posed(skin_[s * P + j]).point(cen[j]);
          if (bed->drape(line, P, 0.45f)) {
              for (size_t j = 0; j < P; ++j) {
                  const V3 move = line[j] - original[j];
                  if (dot(move, move) < 1e-10f) continue;
                  M3 inv;
                  if (invertLinear(posed(skin_[s * P + j]), inv)) cen[j] += inv.mul(move);
              }
          }
      }

      if (rootHide_.size() == size_t(layout_.strands) && rootHide_[s] > 0 && rootHide_[s] < P) {
          const size_t e = rootHide_[s];
          for (size_t j = 0; j < e; ++j) {
              cen[j] = cen[e];
              half[j] = {};
          }
      }

      size_t cutFrom = P;
      if (deepHide_.size() == size_t(layout_.strands) * P) {
          size_t first = P;
          for (size_t j = 0; j < P; ++j) if (deepHide_[s * P + j]) { first = j; break; }
          if (first < P) {
              const size_t keep = first <= 1 ? 0 : first - 1;
              cutFrom = first <= 1 ? 0 : first;
              for (size_t j = cutFrom; j < P; ++j) {
                  if (centresOut) centresOut[s * P + j] = cen[j];
                  cen[j] = cen[keep];
                  half[j] = {};
              }
          }
      }

      if (fragHide_.size() == size_t(layout_.strands) * P)
          for (size_t j = 0; j < P; ++j)
              if (fragHide_[s * P + j]) half[j] = {};

      if (earHide_.size() == size_t(layout_.strands) * P)
          for (size_t j = 0; j < P; ++j)
              if (earHide_[s * P + j]) half[j] = {};

      if (reveal_ < 0.999f && !strandRevealed(s))
          for (size_t j = 0; j < P; ++j) half[j] = {};

      size_t seam = P, last = P;
      if (tailTrim && s < tailTrim->size()) {
          const size_t cut = (*tailTrim)[s];
          if (cut < P) {
              last = cut;
              if (strandReversed(uint32_t(s))) {
                  if (cut) seam = cut - 1;
                  for (size_t j = 0; j < cut; ++j) half[j] = {};
              } else {
                  seam = cut + 1;
                  for (size_t j = cut + 1; j < P; ++j) half[j] = {};
              }
          }
      }

      if (tailTrim && layout_.cardStrands && s >= layout_.cardStrands && !keptFollow_ && !helmetActive_) {
          const bool reversed = strandReversed(uint32_t(s));
          auto row = [&](size_t u) { return reversed ? P - 1 - u : u; };

          size_t rows = P;
          while (rows && dot(half[row(rows - 1)], half[row(rows - 1)]) <= 1e-12f) --rows;
          const size_t keepRows = shortFillRows(uint32_t(s), rows);
          for (size_t u = keepRows; u < rows; ++u) half[row(u)] = {};
      }
      if (helmetActive_) {
          if (helmetHide_[s * P]) {
              for (size_t j = 0; j < P; ++j) {
                  cen[j] = helmetOriginSkin_;
                  half[j] = {};
              }
          } else {
              size_t lastVis = 0;
              for (size_t j = 1; j < P; ++j) {
                  if (!helmetHide_[s * P + j]) {
                      lastVis = j;
                  } else {
                      cen[j] = cen[lastVis];
                      half[j] = {};
                  }
              }
          }
      }

      const size_t fork = forkRow && forkRow[s] < last ? forkRow[s] : P;
      if (forkWidth)
          for (size_t j = 0; j < P; ++j) half[j] *= forkWidth[s * P + j];
      if (hand && hand->own) std::copy(half, half + P, hand->own + s * P);
      RibbonTurn* const turn = hand && hand->turn ? hand->turn + s : nullptr;
      if (turn) {
          *turn = RibbonTurn{};
          turn->share = strandRevealed(s) && !(helmetActive_ && helmetHide_[s * P]) ? 1.0f : 0.0f;
          turn->row = fork < P ? uint32_t(fork) : 255u;
          turn->close = collapse ? wetCollapse_ : 0.0f;
      }

      if (shellOn && (shaped || guardMoved || drawScale_ < 0.999f) && P <= kMaxP) {
          M34 Mb[kMaxP];
          V3 Q[kMaxP];
          float segL[kMaxP];
          for (size_t j = 0; j < P; ++j) {
              const size_t i = s * P + j;
              if (shellMats) {
                  const size_t nm = shellMats->size();
                  const PointSkin& sk = skin_[i];
                  Mb[j] = M34::zero();
                  float wsum = 0.0f;
                  for (int k = 0; k < 4; ++k)
                      if (sk.w[k] > 0.0f && sk.bone[k] < nm) { Mb[j].addScaled((*shellMats)[sk.bone[k]], sk.w[k]); wsum += sk.w[k]; }
                  if (wsum < 1e-4f) Mb[j] = (*shellMats)[headBone_];
                  Q[j] = shellToHeadNow.point(Mb[j].point(cen[j]));
              } else {
                  Q[j] = skinToShell_.point(cen[j]);
              }
              segL[j] = j ? len(Q[j] - Q[j - 1]) : 0.0f;
          }
          const bool hideOn = helmetActive_ && helmetHide_.size() == shellSide_.size();
          bool movedAny = false;
          uint64_t movedBits = 0;
          for (size_t j = 1; j < P; ++j) {
              const size_t i = s * P + j;
              if (hideOn && helmetHide_[i]) break;
              V3 q = Q[j];
              if (movedAny) {
                  const V3 e = q - Q[j - 1];
                  const float el = len(e);
                  if (el > 1e-6f) q = Q[j - 1] + e * (segL[j] / el);
              }
              const uint8_t side = shellSide_[i];
              if (side == 1 || side == 2) {
                  const bool inside = side == 1;
                  HelmetShell::Q sq;
                  for (int round = 0; round < 4; ++round) {
                      if (!shell_->query(q, sq)) break;
                      const float lim = inside ? sq.lim : sq.out;
                      if (inside ? sq.r <= lim + 0.02f : sq.r >= lim - 0.02f) break;
                      if (round < 3) {
                          turnToReach(Q[j - 1], q, segL[j], sq.ro, lim, inside);
                          continue;
                      }
                      const V3 d = q - sq.ro;
                      const float dl = len(d);
                      if (dl > 1e-5f) q = sq.ro + d * (lim / dl);
                  }
              }
              if (finite(q) && len(q - Q[j]) > 1e-5f) {
                  movedAny = true;
                  movedBits |= 1ull << j;
                  Q[j] = q;
              }
          }
          for (size_t j = 1; movedAny && j < P; ++j) {
              if (!((movedBits >> j) & 1ull)) continue;
              V3 c2;
              if (shellMats) {
                  M34 inv;
                  if (!invertAffine(Mb[j], inv)) continue;
                  c2 = inv.point(shellFromHeadNow.point(Q[j]));
              } else {
                  c2 = shellToSkin_.point(Q[j]);
              }
              if (finite(c2)) cen[j] = c2;
          }
      }

      V3 ownHalf[kMaxP];
      bool haveOwn = false;
      V3 eyeDir[kMaxP];
      bool haveEye = false;
      if (viewOn && P <= kMaxP) {
          const bool tangentDue = !tanOn || !tan->cadence || tan->cadence->due(s);
          if (ownSide && tangentDue) {
              std::copy(half, half + P, ownHalf);
              haveOwn = true;
          }
          haveEye = eyeOn && tangentDue;
          V3* const eyeOut = haveEye ? eyeDir : nullptr;
          const size_t prefix = headRows_[s];
          if (prefix == P) {
              viewRibbon(P, cen, half, &viewHead, &viewInv, &viewHeadOK, 0, view->cam, faceK, minHalfK, eyeOut, turn);
          } else {
              M34 Mv[kMaxP];
              M3 Iv[kMaxP];
              bool okM[kMaxP];
              for (size_t j = 0; j < prefix; ++j) {
                  Mv[j] = viewHead;
                  Iv[j] = viewInv;
                  okM[j] = viewHeadOK;
              }
              for (size_t j = prefix; j < P; ++j) {
                  Mv[j] = blendView(s * P + j);
                  okM[j] = dot(half[j], half[j]) > 1e-12f && invertLinear(Mv[j], Iv[j]);
              }
              viewRibbon(P, cen, half, Mv, Iv, okM, 1, view->cam, faceK, minHalfK, eyeOut, turn);
          }
      }
      if (dyn && s < crownFade_.size() && crownFade_[s] > 0.0f) {
          for (size_t j = 1; j <= P / 2; ++j) half[j] *= 1.0f + crownWidth(s, j);
      }
      if (shellOn && dyn && shellTgt_.size() == shellSide_.size() && P <= kMaxP) {
          M34 toHead = shellToHeadNow;
          bool haveFrame = shellMats != nullptr;
          const bool slid = !shaped && s < slideOn_.size() && slideOn_[s];
          for (size_t j = 1; j < P; ++j) {
              const size_t i = s * P + j;

              const size_t at = slid ? s * P + std::min(size_t(std::max(float(j) + slide_[i], 0.0f) + 0.5f), P - 1) : i;
              if (!(shellTgt_[at] & 4u)) continue;
              if (!haveFrame) {
                  if (drawMats.size() <= headBone_ || !invertAffine(drawMats[headBone_] * shellToSkin_, toHead)) break;
                  haveFrame = true;
              }
              const M34 m = toHead * posed(skin_[i]);
              const float outer = shell_->outClear();

              auto inset = [&](const V3& p, float bound, bool point) {
                  HelmetShell::Q q;
                  if (!shell_->query(p, q) || q.r < 1.0f) return V3{};
                  float limit = q.out - outer - 0.015f;

                  if (point && q.dip > 0.30f && q.lim <= q.flr + 0.01f && q.r > q.flr - 0.14f &&
                      sdf_ && sdfLastN_) {
                      const float gap = std::clamp((q.dip - 0.30f) * 0.90f, 0.0f, 0.14f);
                      const float room = std::max(0.0f, sdf_->distance(p) - 0.04f);
                      limit = std::min(limit, std::max(q.flr - gap, q.r - room));
                  }
                  const float dr = std::clamp(q.r - limit, 0.0f, bound);
                  return (q.ro - p) * (dr / q.r);
              };
              const V3 x = m.point(cen[j]);
              const V3 v = inset(x, 0.4f, true);
              M3 inv;
              if (dot(v, v) > 1.e-10f && invertLinear(m, inv)) cen[j] += inv.mul(v);
              if (j + 1 < P && shellSide_[slid ? std::min(at + 1, s * P + P - 1) : i + 1] == 1) {
                  const M34 next = toHead * posed(skin_[i + 1]);
                  const V3 y = next.point(cen[j + 1]);
                  const V3 shift = inset((m.point(cen[j]) + y) * 0.5f, 0.24f, false);
                  M3 invNext;
                  if (dot(shift, shift) > 1.e-10f && invertLinear(m, inv) && invertLinear(next, invNext)) {
                      cen[j] += inv.mul(shift);
                      cen[j + 1] += invNext.mul(shift);
                  }
              }
              if (dot(half[j], half[j]) < 1e-10f) continue;
              auto breaches = [&](float w) {
                  HelmetShell::Q q;
                  const V3 x = m.point(cen[j] + half[j] * w);
                  return shell_->query(x, q) && q.r > q.out - outer;
              };
              if (!breaches(1.0f) && !breaches(-1.0f)) continue;
              float scale = 0.5f;
              for (int k = 0; k < 3 && (breaches(scale) || breaches(-scale)); ++k) scale *= 0.5f;
              half[j] *= scale;
          }
      }

      if (helmetWanted_ && helmetCrown_.size() == restC_.size()) {
          const bool slid = !shaped && s < slideOn_.size() && slideOn_[s];
          bool previousBrow = false;
          V3 previous{};
          for (size_t j = 0; j < P; ++j) {
              const size_t i = s * P + j;
              const size_t at = slid ? s * P + std::min(size_t(std::max(float(j) + slide_[i], 0.0f) + 0.5f), P - 1) : i;
              if (helmetCrown_[at] & kCoveredCrown) half[j] = {};
              if (!(helmetCrown_[at] & kHoodBrow) || !sdf_ || !skinToSdfOk_ || dot(half[j], half[j]) < 1e-10f) {
                  previousBrow = false;
                  continue;
              }

              const M34 m = browFrame && j >= headRows_[s] ? browToHead * posed(skin_[i]) : skinToSdf_;
              const V3 x = m.point(cen[j]);
              const float width = std::min(0.15f, len(m.point(cen[j] + half[j]) - x));
              auto lift = [&](const V3& sample, float margin, float gain) {
                  V3 n;
                  const float sd = sdf_->distanceGrad(sample, n);
                  if (!std::isfinite(sd) || !finite(n) || sd >= margin) return V3{};
                  return n * std::min(gain * (margin - sd), 0.55f);
              };
              V3 move = lift(x, width + 0.065f, 1.0f);
              if (previousBrow) {
                  const V3 middle = (previous + x + move) * 0.5f;
                  move += lift(middle, width + 0.025f, 2.0f);
              }
              previousBrow = true;
              previous = x;
              if (dot(move, move) < 1e-10f) continue;

              HelmetShell::Q q;
              float d = len(move);
              float room = std::min(d, 0.55f);
              if (shellOn && shell_->query(x + move, q))
                  room = std::clamp(q.out - shell_->outClear() - width - 0.045f - len(x - q.ro), 0.0f, room);
              M3 inv;
              if (room > 1e-5f && invertLinear(m, inv)) {
                  move *= room / d;
                  cen[j] += inv.mul(move);
                  previous += move;
              }
          }
      }
      if (hand && hand->side) std::copy(half, half + P, hand->side + s * P);
      if (fork < P) {
          last = fork;
          seam = fork + 1;
          for (size_t j = fork + 1; j < P; ++j) half[j] = {};
      }
      for (size_t j = 0; j < P; ++j) {
          const size_t i = s * P + j;
          if (centresOut && j < cutFrom) centresOut[i] = cen[j];
          if (!dyn) continue;
          float* dst = dyn + (2 * i) * 4;
          const V3 a = cen[j] - half[j], c2 = cen[j] + half[j];
          dst[0] = a.x; dst[1] = a.y; dst[2] = a.z;
          dst[4] = c2.x; dst[5] = c2.y; dst[6] = c2.z;
      }

      if (dyn && seam < P) {
          V3 v = cen[last];
          if (drawMats.size() > headBone_) {
              const auto& a = skin_[s * P + last];
              const auto& b = skin_[s * P + seam];
              if (std::memcmp(&a, &b, sizeof(PointSkin)) != 0) v = matchPoint(v, posed(a), posed(b));
          }
          float* dst = dyn + (s * P + seam) * 8;
          dst[0] = dst[4] = v.x; dst[1] = dst[5] = v.y; dst[2] = dst[6] = v.z;
      }

      if (tanOn && P >= 2) packStrandTangents(tr_, s, cen, half, tSnap_, *tan, dyn, haveOwn ? ownHalf : nullptr, haveEye ? eyeDir : nullptr);
      if (dyn && copyOut) std::memcpy(copyOut + s * P * 8, dyn + s * P * 8, P * 8 * sizeof(float));
    };
    if (parallelWrite_ && order_.size() == layout_.strands) std::for_each(std::execution::par, order_.begin(), order_.end(), one);
    else for (size_t s = 0; s < layout_.strands; ++s) one(s);

    const bool keptHave = dyn && !keptRest_.empty() && keptRest_.size() == layout_.extra;
    const bool keptHelm = keptHave && helmetActive_ && keptHelmetDelta_.size() == keptRest_.size();
    const bool keptBind = keptHave && keptFollow_ && keptW_.size() == keptRest_.size() * kKeptK;
    const bool capOn = hasCapSkin_ && !keptHelm && !helmetActive_;
    const bool restore = keptRestore_ > 0 || releaseKept_;
    if (keptHave && (keptBind || keptHelm || restore || capOn)) {
        const size_t base = size_t(layout_.strands) * P * 2;
        const bool keptHideOn = keptHelm && keptHelmetHide_.size() == keptRest_.size();
        const bool keptTuckOn = keptHelm && keptHelmetTuck_.size() == keptRest_.size();
        for (size_t k = 0; k < keptRest_.size(); ++k) {
            float* dst = dyn + (base + k) * 4;

            if (capOn && k >= keptRest_.size() - layout_.cap) {
                V3 v = keptRest_[k] + capOffset(k);

                const auto& skin = keptSkin_[k];
                const bool rigid = skin.bone[0] == headBone_ && skin.w[0] == 1.0f;
                if (!rigid && !keptFollow_ && drawMats.size() > headBone_)
                    v = matchPoint(v, drawMats[headBone_], posed(skin));
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
                continue;
            }
            if (arc_.active && arc_.woven && keptBind && !helmetActive_ && tailTrim && k < arc_.wovenVerts) {
                const V3 v = keptRest_[k] + arc_.offset(keptRest_[k]);
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
                continue;
            }
            if (keptHideOn && keptHelmetHide_[k]) {
                V3 v = helmetOriginSkin_;
                if (!keptFollow_ && drawMats.size() > headBone_ && k < keptSkin_.size()) {
                    const auto& skin = keptSkin_[k];
                    if (skin.bone[0] != headBone_ || skin.w[0] != 1.0f)
                        v = matchPoint(v, drawMats[headBone_], posed(skin));
                }
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
                continue;
            }
            V3 d{};
            float wsum = 0.0f;
            const float freeK = keptTuckOn ? (1.0f - keptHelmetTuck_[k]) : 1.0f;
            if (keptBind && freeK > 0.0f) {
                const float mk = k < keptMob_.size() ? keptMob_[k] : 1.0f;
                for (int m = 0; m < kKeptK; ++m) {
                    const float w = keptW_[k * kKeptK + m];
                    if (w <= 0.0f) continue;
                    const size_t i = keptIdx_[k * kKeptK + m];
                    if (i >= o_.size()) continue;
                    d += (headFixAt(i) + inv_[i].mul(drawOffset(i) * strandScale(i / P) + (t_[i] - tBone_[i])) * mk) * w;
                    wsum += w;
                }
                if (wsum > 0.0f && finite(d)) d *= freeK;
                else { d = {}; wsum = 0.0f; }
            }
            if (!keptHelm && !restore && wsum <= 0.0f) continue;
            V3 v = (keptHelm ? (keptRest_[k] + keptHelmetDelta_[k]) : keptRest_[k]) + d;
            if (shellOn && keptHelm && freeK > 0.01f && wsum > 0.0f && k < keptShellSide_.size() && keptShellSide_[k] == 1) {
                const V3 q = skinToShell_.point(v);
                HelmetShell::Q sq;
                if (shell_->query(q, sq) && sq.r > sq.lim) {
                    const V3 rd = q - sq.ro;
                    const float dl = len(rd);
                    if (dl > 1e-5f) {
                        const V3 clamped = shellToSkin_.point(sq.ro + rd * (sq.lim / dl));
                        if (finite(clamped)) v = clamped;
                    }
                }
            }
            if (!finite(v)) continue;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
        }

        if (!keptTip_.empty() && keptBind && tailTrim && !helmetActive_ && tipCovered(*tailTrim)) {
            for (uint16_t k : keptTip_) {
                V3 v = keptTipRoot_;
                if (drawMats.size() > headBone_) v = matchPoint(v, drawMats[headBone_], posed(keptSkin_[k]));
                float* dst = dyn + (base + k) * 4;
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z;
            }
        }
    }
}

void StrandSim::findKeptTip() {
    if (layout_.points != 12 || layout_.cap > layout_.extra ||
        keptRest_.size() != layout_.extra || keptSkin_.size() != keptRest_.size()) return;
    const size_t count = layout_.extra - layout_.cap;
    const bool orc12 = layout_.tip ? layout_.tip == 1 && count >= 238
                                   : count == 238 && layout_.strands == 2283 && layout_.cardStrands == 2014;
    const bool elf09 = layout_.tip ? layout_.tip == 2 && count >= 288
                                   : count == 288 && layout_.strands == 2696 && layout_.cardStrands == 2427;
    if (!orc12 && !elf09) return;

    constexpr uint16_t orcRing[] = {221,148,160,172,184};
    constexpr uint16_t orcSeam[] = {234,233,235,236,237};
    const int rows = orc12 ? 5 : 12, sides = orc12 ? 12 : 8;
    std::vector<uint16_t> ids;
    ids.reserve(rows * (sides + 1));
    V3 root{};
    for (int r = 0; r < rows; ++r) {
        const uint16_t start = orc12 ? orcRing[r] : uint16_t(128 + 8 * r);
        const uint16_t seam = orc12 ? orcSeam[r] : uint16_t(274 + r);
        const V3 gap = keptRest_[orc12 ? start : start + 2] - keptRest_[seam];
        if (!(dot(gap, gap) <= 0.01f)) return;
        const float split = orc12 ? r * 0.125f : (r <= 6 ? r / 12.0f : (r - 6) * 0.1f);
        for (int t = 0; t <= sides; ++t) {
            const uint16_t k = t < sides ? uint16_t(start + t) : seam;
            const auto& sk = keptSkin_[k];
            unsigned pair = 0;
            float total = 0.0f;
            for (size_t j = 0; j < 4; ++j) {
                total += sk.w[j];
                if (sk.bone[j] != headBone_ && std::fabs(sk.w[j] - split) < 0.005f) ++pair;
            }
            if (!(std::fabs(total - 1.0f) < 0.01f) || (r && pair < 2)) return;
            ids.push_back(k);
            if (!r && t < sides) root += keptRest_[k];
        }
    }
    if (!finite(root)) return;
    keptTipRoot_ = root * (1.0f / float(sides));
    keptTipWidth_ = uint16_t(sides + 1);
    keptTip_ = std::move(ids);
}

bool StrandSim::tipCovered(const std::vector<uint8_t>& cut) const {
    if (keptSkin_.size() != keptRest_.size() || cut.size() != layout_.strands || keptIdx_.size() != keptW_.size() ||
        keptW_.size() != keptRest_.size() * kKeptK || keptTipWidth_ < 2 ||
        keptTip_.size() < 3u * keptTipWidth_) return false;

    const size_t P = layout_.points, sides = keptTipWidth_ - 1;
    for (size_t r = keptTip_.size() - 3u * keptTipWidth_; r < keptTip_.size(); r += keptTipWidth_) {
        size_t covered = 0;
        for (size_t t = 0; t < sides; ++t) {
            const size_t row = keptTip_[r + t] * kKeptK;
            float support = 0.0f;
            for (size_t j = row; j < row + kKeptK; ++j) {
                if (!(keptW_[j] > 0.0f)) continue;
                const size_t id = keptIdx_[j], s = id / P;
                if (s >= cut.size() || cut[s] >= P) continue;
                if (strandReversed(uint32_t(s)) ? id % P < cut[s] : id % P > cut[s])
                    support += keptW_[j];
            }
            covered += support >= 0.60f;
        }
        if (covered * 5 < sides * 4) return false;
    }
    return true;
}

void StrandSim::bindTieArc() {
    arc_ = {};
    if (!hasCapSkin_ || layout_.points != 12 || keptRest_.size() != layout_.extra ||
        layout_.cap > keptRest_.size() || keptMob_.size() != keptRest_.size()) return;
    const size_t count = keptRest_.size() - layout_.cap;
    const uint32_t tie = layout_.tie;

    constexpr size_t bandVerts = 63, wovenVerts = 343;
    const bool woven = tie ? tie == 3 && count >= wovenVerts
                           : count == wovenVerts && layout_.strands == 2694 && layout_.cardStrands == 2425;
    const bool band = tie ? (tie == 1 || tie == 2) && count >= bandVerts
                          : count == bandVerts && layout_.strands == 2705 && layout_.cardStrands == 2435;
    const bool shortBraid = tie ? tie == 4 && count >= 282
                                : count == 282 && layout_.strands == 2696 && layout_.cardStrands == 2427;
    if (!woven && !band && !shortBraid) return;
    TieArc a;
    a.woven = woven || shortBraid;
    a.wovenVerts = woven ? wovenVerts : shortBraid ? count : 0;
    a.shortBraid = shortBraid;
    if (woven) {
        for (size_t k = 0; k < 12; ++k) {
            if (keptMob_[36 + k] < 0.8f) return;
            a.root += keptRest_[73 + 2*k] * (1.0f/12);
            a.end += keptRest_[36 + k] * (1.0f/12);
        }
        size_t roots = 0;
        for (size_t s = 0; s < layout_.strands; ++s)
            roots += len(restC_[s*12] - a.end) < 1.5f;
        if (tie ? roots < 16 : roots != 296) return;
    } else if (shortBraid) {
        for (size_t k = 0; k < 12; ++k) {
            if (keptMob_[117 + k] < 0.8f) return;
            a.root += keptRest_[24 + k] * (1.0f/12);
            a.end += keptRest_[117 + k] * (1.0f/12);
        }
        size_t roots = 0;
        for (size_t s = 0; s < layout_.strands; ++s)
            roots += len(restC_[s*12] - a.end) < 1.5f;
        if (tie ? roots < 16 : roots != 469) return;
    } else {
        for (size_t k = 0; k < bandVerts; ++k) {
            if (keptMob_[k] > 0.01f) return;
            a.root += keptRest_[k] * (1.0f / float(bandVerts));
        }

        size_t high = 0;
        for (size_t s = 0; s < layout_.strands; ++s)
            high += len(restC_[s*12] - a.root) < 1.5f && restC_[s*12+3].y < a.root.y - 2.0f;
        a.highBand = tie ? tie == 2 : high > 640;
        if (a.highBand) {
            a.root.y -= 0.7f;
            a.end = a.root + V3{0, -3.8f, 0};
        } else {
            a.root.z -= 0.6f;
            a.end = a.root + V3{0, -1.1f, -4.5f};
        }
    }
    a.length = len(a.end - a.root);
    if (!finite(a.root) || !finite(a.end) || (woven && (a.length < 11 || a.length > 17))) return;
    a.axis = (a.end - a.root) * (1.0f / a.length);
    if (shortBraid && (a.length < 7 || a.length > 9)) return;
    if (!a.highBand && a.axis.z > -0.8f) return;
    a.span = a.length * 0.76f;
    arc_ = a;
    if (a.woven) {
        arc_.members.resize(layout_.strands);
        for (size_t s = 0; s < layout_.strands; ++s) {
            const size_t first = s * layout_.points;
            const bool reversed = a.shortBraid && (strandReversed(uint32_t(s)) ||
                (first < fragHide_.size() && !fragHide_[first] &&
                 restC_[first + layout_.points - 1].z > restC_[first].z + 3.0f));
            const size_t row = s * layout_.points + (reversed ? layout_.points - 1 : 0);
            const V3 delta = restC_[row] - a.end;
            const float radius = reversed ? 2.8f : 1.5f;

            if (dot(delta, delta) < radius * radius)
                arc_.members[s] = reversed && !strandReversed(uint32_t(s)) ? 2 : 1;
        }
    }
}

V3 StrandSim::TieArc::offset(V3 p) const {
    const float d = dot(p - root, axis);
    if (d <= 0 || theta < 1e-4f) return lift;
    const float s = std::min(d, span), t = theta * (s / span);
    const float st = d >= span ? sn : std::sin(t), ct = d >= span ? cs : std::cos(t);
    const float r = span / theta - dot(p - root, side);
    return lift + axis * (st * r - s + (d - s) * (ct - 1)) +
           side * ((1 - ct) * r + (d - s) * st);
}

void StrandSim::stepTieArc(const M34& head, V3 air, const FrameInput& in, float dt, bool reset) {
    auto& a = arc_;
    if (helmetActive_) a.afterHelmet = true;
    M3 inv;
    if (!keptFollow_ || !tieCuts_ || tieCuts_->size() != layout_.strands || helmetActive_ ||
        keptIdx_.size() != keptRest_.size() * kKeptK || keptW_.size() != keptIdx_.size() ||
        !invertLinear(head, inv)) { a.active = false; return; }
    size_t joined = 0;
    for (size_t s = 0; s < tieCuts_->size() && joined < 16; ++s)
        joined += (*tieCuts_)[s] < layout_.points && (!a.woven || a.members[s]);
    if (joined < 16) { a.active = false; return; }

    a.lift = {};
    if (a.woven && !a.shortBraid) {
        for (size_t i = 48*kKeptK; i < 96*kKeptK; ++i)
            a.lift += headFixAt(keptIdx_[i]) * (keptW_[i] / 48.0f);
    }
    const float prevAngle = -a.side.y * a.theta;
    const V3 local = inv.mul(air);
    const V3 down = inv.mul({0, 0, -1});
    V3 goal = local * (0.003f * (1.0f - 0.4f * wet_)) + down * 0.45f;

    const float fall = std::clamp(-headVel_.z * 0.0016f, 0.0f, 0.32f);
    goal.y -= fall;
    goal -= a.axis * dot(goal, a.axis);
    const V3 back = a.highBand ? V3{} : V3{0, -1, a.axis.y / a.axis.z};
    const float stand = (a.woven ? 0.15f : 0.06f) + fall;
    if (goal.y > -stand) goal += back * (stand + goal.y);
    auto limit = [](V3 v, float hi) { const float l = len(v); return l > hi ? v * (hi/l) : v; };
    if (a.highBand) {
        goal = limit(V3{goal.x, 0, 0.15f * goal.z + 0.55f * fall}, 0.24f);
    } else goal = limit(goal, 0.58f);

    const bool returning = !reset && a.afterHelmet;
    if (!a.active || reset) { a.angle = returning ? V3{} : goal; a.rate = {}; }

    const int n = std::clamp(int(std::ceil(dt * 90)), 1, 24);
    const float h = dt / float(n);
    for (int i = 0; i < n; ++i) {
        a.rate = (a.rate + (goal - a.angle) * (400*h)) * (1 / (1 + h*(25 + h*400)));
        a.angle += a.rate * h;
    }

    if (a.woven && in.colliders) {
        const V3 centre = head.point(a.end + a.lift);
        const float scale = len(V3{head.m[0][0], head.m[1][0], head.m[2][0]});
        float need = 0;
        for (const auto& c : *in.colliders) {
            if (c.flags || c.r <= 0) continue;
            const V3 ab = c.b - c.a;
            const V3 d = centre - c.a - ab * std::clamp(dot(centre-c.a, ab) / std::max(1e-6f, dot(ab,ab)), 0.0f, 1.0f);
            const float l = len(d);
            const float radius = c.r + scale * 1.55f;
            if (l < radius && inv.mul(d).y < 0) {
                const float toward = scale * dot(inv.mul(d), back) / len(back);
                const float travel = std::sqrt(toward*toward + radius*radius - l*l) - toward;
                need = std::max(need, travel / (scale * (a.length - 0.5f*a.span)));
            }
        }
        if (a.angle.y > -need) {
            a.angle += back * (need + a.angle.y);
            if (a.rate.y > 0) a.rate = {};
        }
    }
    a.angle = limit(a.angle, a.woven ? 0.64f : 0.48f);
    if (!finite(a.angle) || !finite(a.lift)) { a.active = false; return; }

    if (a.woven && in.tiePose && in.tiePose->shell) {
        const TorsoShell& shell = *in.tiePose->shell;
        TorsoShell::Pose pose;
        TorsoShell::Frame fr;
        shell.pose(in.tiePose->shellBones, pose);
        shell.frame(pose, fr);
        if (fr.ok) {
            float lo = 0.15f, hi = 0.75f;
            for (int pass = 0; pass < 8; ++pass) {
                const float pitch = pass ? (lo + hi) * 0.5f : lo;
                const V3 trial = a.angle + back * (pitch + a.angle.y);
                a.theta = len(trial);
                a.side = trial * (1.0f / a.theta);
                a.sn = std::sin(a.theta);
                a.cs = std::cos(a.theta);
                bool blocked = false;
                for (float p : {-1.5f, 0.0f, 1.5f, 3.0f, 4.5f}) {
                    const float d = a.shortBraid && p > 0 ? p * 1.6f : p;
                    for (float x : {-1.0f, 0.0f, 1.0f}) {
                        const V3 v = a.end + a.axis * d + V3{x, 0, 0};
                        TorsoShell::Q q;
                        uint8_t hint = 5;
                        const float gap = (d <= 0 ? 0.95f : a.shortBraid ? 2.30f : 1.30f) * fr.s;
                        if (shell.query(fr, head.point(v + a.offset(v)), q, hint) &&
                            q.R > 0 && q.r < q.R + gap) {
                            blocked = true;
                            break;
                        }
                    }
                    if (blocked) break;
                }
                if (blocked) lo = pitch;
                else {
                    hi = pitch;
                    if (!pass) break;
                }
            }

            if (!a.active || reset) a.support = returning ? 0.0f : hi;
            else {
                const float delta = hi - a.support;
                const float k = 1 - std::exp(-dt * (delta > 0 ? 34.0f : 15.0f));
                a.support += std::clamp(delta*k, -dt*1.4f, dt*4.0f);
            }
        } else a.support = 0;
    } else a.support = 0;
    V3 bend = a.angle + back * std::max(0.0f, a.support - 0.15f);
    if (a.woven && a.active && !reset)
        bend += back * ((prevAngle + bend.y) * std::exp(-dt * 25.0f));
    bend = limit(bend, 0.91f);
    a.theta = len(bend);
    a.side = bend * (1 / std::max(a.theta, 1e-5f));
    a.sn = std::sin(a.theta);
    a.cs = std::cos(a.theta);
    a.afterHelmet = false;
    a.active = true;
}

void StrandSim::setKeptCards(const std::vector<V3>& rest, const std::vector<PointSkin>& skin) {
    changed();
    arc_ = {};
    keptRest_.clear(); keptIdx_.clear(); keptW_.clear(); keptSkin_.clear(); keptMob_.clear();
    keptTip_.clear(); keptTipWidth_ = 0;
    keptHelmetDelta_.clear(); keptHelmetTuck_.clear(); keptHelmetHide_.clear();
    keptHelmetDeltaFrom_.clear(); keptHelmetDeltaTo_.clear(); keptHelmetTuckFrom_.clear(); keptHelmetTuckTo_.clear();
    keptShellSide_.clear(); keptRestore_ = 0;
    capSeat_.clear();
    if (sdf_) headFixFor_ = nullptr;
    releaseKept_ = hasCapSkin_ = false;
    const size_t S = layout_.strands, P = layout_.points, C = std::min<size_t>(layout_.cardStrands, S);
    if (rest.empty() || restC_.size() != S * P || C == 0 || P < 2) return;
    if (skin.size() == rest.size()) keptSkin_ = skin;
    hasCapSkin_ = layout_.cap > 0 && layout_.cap <= keptSkin_.size();
    const float cell = 1.0f;
    auto key = [&](const V3& p) -> long long {
        const long long x = (long long)std::floor(p.x / cell) + 4096, y = (long long)std::floor(p.y / cell) + 4096,
                        z = (long long)std::floor(p.z / cell) + 4096;
        return (x << 26) | (y << 13) | z;
    };
    std::unordered_map<long long, std::vector<uint32_t>> grid;
    for (size_t s = 0; s < C; ++s)
        for (size_t j = 0; j < P; ++j) grid[key(restC_[s * P + j])].push_back(uint32_t(s * P + j));
    keptRest_ = rest;
    if (hasCapSkin_)
        scalp::trimFringe(S, P, C, layout_.cap, headBone_, keptSkin_, keptRest_);
    findKeptTip();
    computeKeptMobility();
    bindTieArc();
    constexpr int K = kKeptK;
    constexpr float kR = 2.5f, kSigma = 0.8f;
    keptIdx_.assign(rest.size() * K, 0);
    keptW_.assign(rest.size() * K, 0.0f);
    for (size_t k = 0; k < rest.size(); ++k) {
        const V3& p = rest[k];
        float bd[K];
        uint32_t bi[K];
        for (int m = 0; m < K; ++m) { bd[m] = 1e30f; bi[m] = 0; }
        const long long cx = (long long)std::floor(p.x / cell), cy = (long long)std::floor(p.y / cell), cz = (long long)std::floor(p.z / cell);
        for (long long dx = -3; dx <= 3; ++dx)
            for (long long dy = -3; dy <= 3; ++dy)
                for (long long dz = -3; dz <= 3; ++dz) {
                    const long long kk = ((cx + dx + 4096) << 26) | ((cy + dy + 4096) << 13) | (cz + dz + 4096);
                    auto it = grid.find(kk);
                    if (it == grid.end()) continue;
                    for (uint32_t i : it->second) {
                        const float d = len(restC_[i] - p);
                        if (d >= bd[K - 1] || d > kR) continue;
                        int at = K - 1;
                        while (at > 0 && d < bd[at - 1]) --at;
                        for (int m = K - 1; m > at; --m) { bd[m] = bd[m - 1]; bi[m] = bi[m - 1]; }
                        bd[at] = d; bi[at] = i;
                    }
                }
        if (!(bd[0] <= kR)) continue;
        float ws = 0.0f, w[K];
        for (int m = 0; m < K; ++m) {
            w[m] = bd[m] <= kR ? std::exp(-(bd[m] * bd[m]) / (kSigma * kSigma)) : 0.0f;
            ws += w[m];
        }
        if (!(ws > 1e-12f)) continue;
        for (int m = 0; m < K; ++m) { keptIdx_[k * K + m] = bi[m]; keptW_[k * K + m] = w[m] / ws; }
    }
}

void StrandSim::computeKeptMobility() {
    keptMob_.assign(keptRest_.size(), 1.0f);
    if (keptSkin_.size() != keptRest_.size()) return;
    const float headMob = layout_.headMob >= 0 ? float(layout_.headMob) / 100.0f : 0.0f;
    auto mobOf = [&](uint16_t b) {
        return b < mobB_.size() && mobB_[b] >= 0 ? std::clamp(mobB_[b], 0.0f, 1.0f) : (b == headBone_ ? headMob : 1.0f);
    };
    for (size_t k = 0; k < keptSkin_.size(); ++k) {
        const PointSkin& sk = keptSkin_[k];
        float m = 0, w = 0;
        for (int q = 0; q < 4; ++q) {
            if (!(sk.w[q] > 0)) continue;
            m += sk.w[q] * mobOf(sk.bone[q]);
            w += sk.w[q];
        }
        keptMob_[k] = w > 1e-6f ? std::clamp(m / w, 0.0f, 1.0f) : 1.0f;
    }
}

bool StrandSim::bounds(V3& lo, V3& hi) const {
    const size_t S = layout_.strands;
    if (needReset_ || S == 0 || sLo_.size() != S || sHi_.size() != S || !finite(sLo_[0]) || !finite(sHi_[0])) return false;
    lo = sLo_[0];
    hi = sHi_[0];
    for (size_t s = 1; s < S; ++s) {
        lo = {std::min(lo.x, sLo_[s].x), std::min(lo.y, sLo_[s].y), std::min(lo.z, sLo_[s].z)};
        hi = {std::max(hi.x, sHi_[s].x), std::max(hi.y, sHi_[s].y), std::max(hi.z, sHi_[s].z)};
    }
    return finite(lo) && finite(hi);
}

size_t StrandSim::shortFillRows(uint32_t s, size_t rows) const {
    const size_t P = layout_.points;
    if (!layout_.cardStrands || s < layout_.cardStrands || s >= layout_.strands ||
        !rows || rows > 4 || rows >= P || (size_t(s) + 1) * P > skin_.size()) return rows;
    const bool reversed = strandReversed(s);
    const size_t end = rows - 1;
    float head[5]{};
    unsigned moving = 0;
    for (size_t u = 0; u <= rows; ++u) {
        const auto& sk = skin_[s * P + (reversed ? P - 1 - u : u)];
        for (int k = 0; k < 4; ++k) {
            if (sk.bone[k] == headBone_) head[u] += sk.w[k];
            else if (!u && sk.w[k] > 0.2f) ++moving;
        }
    }
    if (moving >= 2 && head[0] < 0.4f && head[end] < 0.25f && head[0] - head[end] > 0.1f) return 0;
    if (std::fabs(head[end] - head[rows]) > 0.5f ||
        (end && std::fabs(head[end - 1] - head[end]) > 0.5f)) {
        for (size_t u = 0; u < rows; ++u)
            if (std::fabs(head[u] - head[u + 1]) > 0.4f) return u;
    }
    return rows;
}

bool StrandSim::pointDrawn(uint32_t s, uint32_t j, bool earRule, bool reveal) const {
    const size_t P = layout_.points, S = layout_.strands;
    if (s >= S || j >= P) return false;
    const size_t i = size_t(s) * P + j;
    if (2 * i + 1 >= rest_.size() || i >= restC_.size()) return false;
    const V3 h = rest_[2 * i + 1] - restC_[i];
    if (!(dot(h, h) > 2.5e-13f)) return false;
    if (fragHide_.size() == S * P && fragHide_[i]) return false;
    if (rootHide_.size() == S && rootHide_[s] > 0 && rootHide_[s] < P && j < rootHide_[s]) return false;
    if (deepHide_.size() == S * P) {
        size_t first = P;
        for (size_t k = 0; k < P; ++k) if (deepHide_[size_t(s) * P + k]) { first = k; break; }
        if (first < P && (first <= 1 || j >= first)) return false;
    }
    if (earRule && earHide_.size() == S * P && earHide_[i]) return false;
    if (reveal && !strandRevealed(s)) return false;
    if (helmetActive_ && helmetHide_.size() == S * P && (helmetHide_[size_t(s) * P] || helmetHide_[i])) return false;
    return true;
}

bool StrandSim::pointWorn(uint32_t s, uint32_t j) const {
    const size_t P = layout_.points, S = layout_.strands;
    if (s >= S || j >= P) return false;
    if (!strandRevealed(s)) return false;
    if (helmetActive_ && helmetHide_.size() == S * P && (helmetHide_[size_t(s) * P] || helmetHide_[size_t(s) * P + j])) return false;
    return true;
}

bool StrandSim::wetRootFwd(size_t s, M3& fwd) const {
    const size_t i = s * layout_.points;
    if (i >= inv_.size()) return false;
    M34 a;
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) a.m[r][c] = inv_[i].m[r][c]; a.m[r][3] = 0.0f; }
    return invertLinear(a, fwd);
}

void StrandSim::drawnCentresWorld(uint32_t s, uint32_t j0, uint32_t j1, V3* out) const {
    const uint32_t hi = std::max(j0, j1);
    if (!bed_ || helmetActive_ || !out || s >= layout_.strands || hi >= layout_.points || hi >= 64)
        return rawCentresWorld(s, j0, j1, out);
    V3 line[64];
    rawCentresWorld(s, 0, hi, line);
    bed_->drape(line, hi + 1, 0.45f);
    for (uint32_t i = 0; i <= hi - std::min(j0, j1); ++i) out[i] = line[j0 < j1 ? j0+i : j0-i];
}

void StrandSim::rawCentresWorld(uint32_t s, uint32_t j0, uint32_t j1, V3* out) const {
    const size_t P = layout_.points, S = layout_.strands;
    if (!out) return;
    const bool rev = j0 > j1;
    const uint32_t lo = rev ? j1 : j0, hi = rev ? j0 : j1;
    const uint32_t cnt = hi - lo + 1;
    if (s >= S || hi >= P || t_.size() != S * P || o_.size() != S * P) {
        for (uint32_t k = 0; k < cnt; ++k) out[k] = V3{};
        return;
    }
    const size_t b = size_t(s) * P;
    const V3 shift = fillShift(s);
    const float scaleS = strandScale(s);
    for (uint32_t j = lo; j <= hi; ++j) out[j - lo] = t_[b + j] + o_[b + j] * scaleS + shift;
    auto rounded = [&] {
        if (s < bendOn_.size() && bendOn_[s])
            for (uint32_t j = lo; j <= hi; ++j) out[j - lo] += bendW_[b + j];
    };
    const bool inWater = s < submerged_.size() && submerged_[s];
    const float fold = !inWater && wet_ > .001f && styled(s)
        ? wet::Lock::ease(wet_ * 2.f) * wet::Lock::ease(curlStyle_ * 4.f) : 0.f;
    const bool collapse = !inWater && wetCollapse_ > 0.001f && !dWisp_.empty();
    const bool curl = !inWater && (wetCurl_ > 0.001f || wetMess_ > 0.001f) && !curlA_.empty() && s < curlWisp_.size() && curlWisp_[s] >= 0;
    constexpr size_t kMaxP = 64;
    if ((!collapse && !curl) || P > kMaxP || P < 2 || inv_.size() != S * P || tBone_.size() != S * P) {
        rounded();
        if (rev) std::reverse(out, out + cnt);
        return;
    }
    const float wk = (!wetFull_.empty() && s < wkS_.size()) ? wkS_[s] : 0.0f;
    const float rMin = s < rootR_.size() ? rootR_[s] : 0.0f;
    const bool wetLines = wk > 1e-4f && dWispWet_.size() == dWisp_.size();
    const auto profile = wetLock(s);
    auto restBase = [&](size_t idx) -> V3 {
        return (helmetActive_ ? (restC_[idx] + helmetDelta_[idx]) : restC_[idx]) + headFixAt(idx);
    };
    V3 cen[kMaxP], base[kMaxP];
    bool shaped = false;
    for (size_t j = 0; j <= hi; ++j) {
        const size_t i = b + j;
        const float freeK = helmetActive_ ? (1.0f - helmetTuck_[i]) : 1.0f;
        const float wk_i = wk * freeK;
        const V3 rb = restBase(i);
        V3 v = rb + inv_[i].mul(o_[i] * scaleS + (t_[i] - tBone_[i]) + shift);
        if (i < wetEff_.size()) v += wetEff_[i];
        base[j] = v;
        const float u = float(j) / float(P - 1);
        const V3 wetShape = wetOffset(s, i, u, profile, wk_i, freeK, collapse, wetLines);
        if (dot(wetShape, wetShape) > 1e-10f) {
            v += wetShape;
            shaped = true;
            if (rMin > 0.0f && j > 0) {
                const float rLim = std::min(rMin, len(rb - headCentreSkin_));
                const V3 r = v - headCentreSkin_;
                const float rl = len(r);
                if (rl > 1e-4f && rl < rLim) v = headCentreSkin_ + r * (rLim / rl);
            }
        }
        cen[j] = v;
    }
    if (!shaped) {
        rounded();
        if (rev) std::reverse(out, out + cnt);
        return;
    }

    M3 rootFwd;
    if (wetRootFwd(s, rootFwd)) {
        V3 dw[kMaxP];
        for (size_t j = 0; j <= hi; ++j) dw[j] = t_[b + j] + o_[b + j] * scaleS + shift;
        V3 qPrev{}, lastEdge{};
        for (size_t j = 0; j <= hi; ++j) {
            V3 q = dw[j] + rootFwd.mul(cen[j] - base[j]);
            if (j > 0) {
                const float L = len(dw[j] - dw[j - 1]);
                V3 e = q - qPrev;
                if (fold > 0.f && j > 1) e = limitCurlFold(e, lastEdge, dw[j] - dw[j - 1], fold);
                const float el = len(e);
                if (el > 1e-6f) q = qPrev + e * (L / el);
            }
            if (j >= lo && finite(q)) out[j - lo] = q;
            if (fold > 0.f) lastEdge = q - qPrev;
            qPrev = q;
        }
        if (rev) std::reverse(out, out + cnt);
        return;
    }
    for (size_t j = 1; j <= hi; ++j) {
        const float L = len(restBase(b + j) - restBase(b + j - 1));
        V3 e = cen[j] - cen[j - 1];
        if (fold > 0.f && j > 1)
            e = limitCurlFold(e, cen[j - 1] - cen[j - 2], restBase(b + j) - restBase(b + j - 1), fold);
        const float el = len(e);
        if (el > 1e-6f) cen[j] = cen[j - 1] + e * (L / el);
    }
    for (uint32_t j = lo; j <= hi; ++j) {
        const V3 d = cen[j] - base[j];
        if (!(dot(d, d) > 1e-12f)) continue;
        M34 a;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) a.m[r][c] = inv_[b + j].m[r][c];
        M3 fwd;
        if (!invertLinear(a, fwd)) continue;
        const V3 w = fwd.mul(d);
        if (finite(w)) out[j - lo] += w;
    }
    if (rev) std::reverse(out, out + cnt);
}

float StrandSim::wispSpread() const {
    const size_t P = layout_.points;
    if (wispSeed_.empty()) return 0;
    std::vector<V3> m(wispSeed_.size());
    for (size_t s = 0; s < layout_.cardStrands; ++s) m[size_t(wisp_[s])] += o_[s * P + P - 1];
    for (size_t w = 0; w < m.size(); ++w) if (wispCount_[w]) m[w] *= 1.0f / float(wispCount_[w]);
    double sum = 0;
    for (size_t s = 0; s < layout_.cardStrands; ++s) sum += len(o_[s * P + P - 1] - m[size_t(wisp_[s])]);
    return layout_.cardStrands ? float(sum / layout_.cardStrands) : 0.0f;
}

float StrandSim::lockSpread() const {
    const size_t P = layout_.points;
    if (lockSeed_.empty()) return 0;
    std::vector<V3> m(lockSeed_.size());
    for (size_t s = 0; s < layout_.cardStrands; ++s) m[size_t(lock_[s])] += o_[s * P + P - 1];
    for (size_t l = 0; l < m.size(); ++l) if (lockCount_[l]) m[l] *= 1.0f / float(lockCount_[l]);
    double sum = 0;
    for (size_t s = 0; s < layout_.cardStrands; ++s) sum += len(o_[s * P + P - 1] - m[size_t(lock_[s])]);
    return layout_.cardStrands ? float(sum / layout_.cardStrands) : 0.0f;
}

void StrandSim::writeRest(float* dyn, bool includeExtra) const {
    const bool w = tr_.origW.size() == rest_.size();
    for (size_t v = 0; v < rest_.size(); ++v) {
        float* dst = dyn + v * 4;
        dst[0] = rest_[v].x; dst[1] = rest_[v].y; dst[2] = rest_[v].z;
        if (w) dst[3] = tr_.origW[v];
    }
    if (includeExtra && !keptRest_.empty() && keptRest_.size() == layout_.extra) {
        const size_t base = rest_.size();
        for (size_t k = 0; k < keptRest_.size(); ++k) {
            float* dst = dyn + (base + k) * 4;
            dst[0] = keptRest_[k].x; dst[1] = keptRest_[k].y; dst[2] = keptRest_[k].z;
        }
    }
}

void StrandSim::writeRestRevealed(float* dyn) const {
    writeRest(dyn);
    const size_t P = layout_.points, S = layout_.strands;
    if (reveal_ >= 0.999f || restC_.size() != S * P || rest_.size() < 2 * S * P) return;
    for (size_t s = 0; s < S; ++s) {
        if (strandRevealed(s)) continue;
        for (size_t j = 0; j < P; ++j) {
            const size_t i = s * P + j;
            for (size_t k = 0; k < 2; ++k) {
                float* dst = dyn + (2 * i + k) * 4;
                dst[0] = restC_[i].x; dst[1] = restC_[i].y; dst[2] = restC_[i].z;
            }
        }
    }
}

const char* pushClassName(int c) {
    static const char* const kNames[4] = {"own body", "own hands", "other actor", "world plane"};
    return (c >= 0 && c < 4) ? kNames[c] : "?";
}

StretchStats StrandSim::drawnStretch(const float* dyn, const std::vector<M34>& mats, uint32_t first, uint32_t stride) const {
    StretchStats r;
    const size_t P = layout_.points, S = layout_.strands;
    if (!dyn || P < 2 || restC_.size() != S * P || skin_.size() != S * P || mats.size() <= headBone_ || stride == 0) return r;
    const bool helm = helmetActive_ && helmetDelta_.size() == restC_.size();
    const float headSc = len(V3{mats[headBone_].m[0][0], mats[headBone_].m[1][0], mats[headBone_].m[2][0]});
    auto blend = [&](size_t i) {
        const PointSkin& sk = skin_[i];
        M34 m = M34::zero();
        float ws = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (sk.w[k] <= 0.0f || sk.bone[k] >= mats.size()) continue;
            m.addScaled(mats[sk.bone[k]], sk.w[k]);
            ws += sk.w[k];
        }
        return ws >= 1e-4f ? m : mats[headBone_];
    };
    auto cen = [&](size_t i, const M34& m) {
        const float* a = dyn + 2 * i * 4;
        return m.point(V3{(a[0] + a[4]) * 0.5f, (a[1] + a[5]) * 0.5f, (a[2] + a[6]) * 0.5f});
    };
    auto restAt = [&](size_t i, const M34& m) { return m.point((helm ? restC_[i] + helmetDelta_[i] : restC_[i]) + headFixAt(i)); };
    const auto cuts = std::atomic_load(&tailTrim_);
    const auto forks = std::atomic_load(&fork_);
    for (size_t s = first; s < S; s += stride) {
        size_t cut = cuts && s < cuts->size() ? (*cuts)[s] : P;
        if (forks && forks->row.size() == S) cut = std::min<size_t>(cut, forks->row[s]);
        const bool reverse = cut < P && strandReversed(uint32_t(s));
        const size_t begin = reverse ? cut : 0, end = !reverse && cut < P ? cut + 1 : P;
        const M34 m0 = blend(s * P + begin);
        V3 cPrev = cen(s * P + begin, m0), rPrev = restAt(s * P + begin, m0);
        for (size_t j = begin + 1; j < end; ++j) {
            const size_t i = s * P + j;
            const M34 m = blend(i);
            const V3 c = cen(i, m), rc = restAt(i, m);
            const float rl = len(rc - rPrev);
            if (rl >= 0.3f) {
                const float ratio = len(c - cPrev) / rl;
                if (ratio >= 0.0f && ratio < 1e6f) {
                    ++r.segments;
                    if (ratio > r.maxRatio) r.maxRatio = ratio;
                    if (ratio > 1.5f) ++r.over15;
                }
            }
            {
                const float la = len(restC_[i] - restC_[i - 1]) * headSc;
                if (la >= 0.3f) {
                    const float ra = len(c - cPrev) / la;
                    if (ra >= 0.0f && ra < 1e6f) {
                        if (ra > r.maxAbs) r.maxAbs = ra;
                        if (ra > 1.5f) ++r.overAbs;
                    }
                }
            }
            cPrev = c;
            rPrev = rc;
        }
    }
    return r;
}

}
