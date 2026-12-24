// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>
#include "strand_sim.h"

namespace hs {
struct KeptPieces {
    std::vector<int32_t> of;
    std::vector<float> area;
    std::vector<uint32_t> tri;
    uint32_t count = 0;
};

namespace kept_detail {
inline float pointTri2(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { const V3 q = ap - ab * (d1 / std::max(d1 - d3, 1e-12f)); return dot(q, q); }
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { const V3 q = ap - ac * (d2 / std::max(d2 - d6, 1e-12f)); return dot(q, q); }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) {
        const V3 q = bp - (c - b) * ((d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f));
        return dot(q, q);
    }
    const float dn = 1.0f / std::max(va + vb + vc, 1e-12f);
    const V3 q = ap - ab * (vb * dn) - ac * (vc * dn);
    return dot(q, q);
}
struct Joined {
    std::vector<uint32_t> p;
    explicit Joined(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t root(uint32_t i) { while (p[i] != i) i = p[i] = p[p[i]]; return i; }
    void join(uint32_t a, uint32_t b) { a = root(a); b = root(b); if (a != b) p[std::max(a, b)] = std::min(a, b); }
};
struct Cells {
    float size;
    std::vector<std::pair<uint64_t, uint32_t>> in;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> at;
    explicit Cells(float s) : size(s) {}
    int cell(float v) const { return int(std::floor(v / size)); }
    static uint64_t key(int x, int y, int z) {
        return (uint64_t(uint32_t(x + (1 << 20))) << 42) ^ (uint64_t(uint32_t(y + (1 << 20))) << 21) ^ uint64_t(uint32_t(z + (1 << 20)));
    }
    void add(const V3& v, uint32_t i) { in.emplace_back(key(cell(v.x), cell(v.y), cell(v.z)), i); }
    void done() {
        std::sort(in.begin(), in.end());
        at.reserve(in.size());
        for (uint32_t a = 0, b = 0; a < in.size(); a = b) {
            while (b < in.size() && in[b].first == in[a].first) ++b;
            at.emplace(in[a].first, std::make_pair(a, b));
        }
    }
    template <class F> bool any(const V3& lo, const V3& hi, F&& f) const {
        for (int x = cell(lo.x); x <= cell(hi.x); ++x)
            for (int y = cell(lo.y); y <= cell(hi.y); ++y)
                for (int z = cell(lo.z); z <= cell(hi.z); ++z)
                    if (auto it = at.find(key(x, y, z)); it != at.end())
                        for (uint32_t i = it->second.first; i < it->second.second; ++i)
                            if (f(in[i].second)) return true;
        return false;
    }
    template <class F> void within(const V3& lo, const V3& hi, F&& f) const {
        any(lo, hi, [&](uint32_t k) { f(k); return false; });
    }
};
struct Box {
    V3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
    void add(const V3& v) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
    bool meets(const Box& o, float r) const {
        return lo.x <= o.hi.x + r && o.lo.x <= hi.x + r && lo.y <= o.hi.y + r && o.lo.y <= hi.y + r && lo.z <= o.hi.z + r && o.lo.z <= hi.z + r;
    }
};
struct Level {
    std::array<float, 8> x;
    Level() { x.fill(-1e9f); }
    void add(const V3& v) {
        constexpr float kDir[4][2] = {{1.0f, 0.0f}, {0.70710678f, 0.70710678f}, {0.0f, 1.0f}, {-0.70710678f, 0.70710678f}};
        for (size_t d = 0; d < 4; ++d) {
            const float s = v.x * kDir[d][0] + v.y * kDir[d][1];
            x[d * 2] = std::max(x[d * 2], s);
            x[d * 2 + 1] = std::max(x[d * 2 + 1], -s);
        }
    }
    float widest() const { return std::max({x[0] + x[1], x[2] + x[3], x[4] + x[5], x[6] + x[7], 0.0f}); }
};
}

inline bool keptSound(const V3& v) { return finite(v) && std::fabs(v.x) < 1e3f && std::fabs(v.y) < 1e3f && std::fabs(v.z) < 1e3f; }
constexpr float kKeptTouch = 0.35f;

inline bool findKeptPieces(const std::vector<V3>& rest, uint32_t cap, const std::vector<uint32_t>& tris, KeptPieces& out) {
    using namespace kept_detail;
    out = {};
    const uint32_t K = uint32_t(rest.size()), n = K - std::min(K, cap);
    if (n < 3 || tris.size() < 3) return false;
    for (uint32_t k = 0; k < n; ++k) if (!keptSound(rest[k])) return false;
    out.of.assign(K, -1);
    out.area.assign(K, 0.0f);
    Joined all(n);
    std::vector<uint32_t> use;
    use.reserve(tris.size() / 3);
    std::vector<uint8_t> used(n, 0);
    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t a = tris[t], b = tris[t + 1], c = tris[t + 2];
        if (a >= n || b >= n || c >= n || a == b || b == c || a == c) continue;
        all.join(a, b);
        all.join(a, c);
        const V3 e = rest[b] - rest[a], f = rest[c] - rest[a];
        const V3 x{e.y * f.z - e.z * f.y, e.z * f.x - e.x * f.z, e.x * f.y - e.y * f.x};
        const float s = len(x) / 6.0f;
        for (uint32_t k : {a, b, c}) { out.area[k] += s; used[k] = 1; }
        use.push_back(uint32_t(t));
        for (uint32_t k : {a, b, c}) out.tri.push_back(k);
    }
    if (use.empty()) return false;

    const V3 r{kKeptTouch, kKeptTouch, kKeptTouch};
    Cells g(kKeptTouch * 2.0f);
    for (uint32_t k = 0; k < n; ++k) if (used[k]) g.add(rest[k], k);
    g.done();
    for (uint32_t k = 0; k < n; ++k)
        if (used[k]) g.within(rest[k] - r, rest[k] + r, [&](uint32_t o) {
            if (o >= k || all.root(o) == all.root(k)) return;
            const V3 d = rest[o] - rest[k];
            if (dot(d, d) < kKeptTouch * kKeptTouch) all.join(o, k);
        });
    std::unordered_map<uint32_t, Box> box;
    for (uint32_t k = 0; k < n; ++k) if (used[k]) box[all.root(k)].add(rest[k]);
    if (box.size() > 1) {
        const std::vector<std::pair<uint32_t, Box>> parts(box.begin(), box.end());
        for (uint32_t t : use) {
            const V3 &a = rest[tris[t]], &b = rest[tris[t + 1]], &c = rest[tris[t + 2]];
            Box q;
            q.add(a); q.add(b); q.add(c);
            const uint32_t me = all.root(tris[t]);
            bool close = false;
            for (auto& [o, bx] : parts) if (all.root(o) != me && bx.meets(q, kKeptTouch)) { close = true; break; }
            if (!close) continue;
            g.within(q.lo - r, q.hi + r, [&](uint32_t k) {
                if (all.root(k) == all.root(tris[t])) return;
                if (pointTri2(rest[k], a, b, c) < kKeptTouch * kKeptTouch) all.join(k, tris[t]);
            });
        }
    }
    std::vector<int32_t> no(n, -1);
    for (uint32_t k = 0; k < n; ++k) {
        if (!used[k]) continue;
        const uint32_t q = all.root(k);
        if (no[q] < 0) no[q] = int32_t(out.count++);
        out.of[k] = no[q];
    }
    return true;
}

struct KeptEnd {
    float area = 0, lo = 1e9f, hi = -1e9f, wide = 0;
};
struct KeptLeft {
    float area = 0, open = 0, lo = 1e9f, hi = -1e9f;
    std::vector<KeptEnd> ends;
};

template <class Metal>
inline std::vector<uint8_t> keptOpen(const KeptPieces& p, const std::vector<V3>& head, const V3& O, Metal&& metal) {
    std::vector<uint8_t> open(head.size(), 0);
    if (p.of.size() != head.size()) return open;
    for (size_t k = 0; k < head.size(); ++k) {
        if (p.of[k] < 0 || !keptSound(head[k])) continue;
        const V3 ro{O.x, O.y, std::min(O.z, head[k].z)};
        const V3 d = head[k] - ro;
        const float l = len(d);
        float t = 0.0f;
        if (l > 1e-3f) open[k] = metal(ro, d * (1.0f / l), 60.0f, t) ? 0 : 1;
    }
    return open;
}

inline std::vector<KeptLeft> keptLeft(const KeptPieces& p, const std::vector<V3>& head, const std::vector<uint8_t>& open,
                                      std::vector<int32_t>& endOf) {
    using namespace kept_detail;
    const uint32_t K = uint32_t(p.of.size());
    endOf.assign(K, -1);
    if (head.size() != K || open.size() != K || p.area.size() != K) return {};
    for (const V3& v : head) if (!keptSound(v)) return {};
    std::vector<KeptLeft> L(p.count);
    constexpr float kApart = 1.0f;
    Cells g(kApart);
    for (uint32_t k = 0; k < K; ++k) {
        if (p.of[k] < 0) continue;
        KeptLeft& l = L[size_t(p.of[k])];
        l.area += p.area[k];
        l.lo = std::min(l.lo, head[k].z);
        l.hi = std::max(l.hi, head[k].z);
        if (open[k]) { l.open += p.area[k]; g.add(head[k], k); }
    }
    g.done();
    Joined j(K);
    const V3 r{kApart, kApart, kApart};
    for (uint32_t k = 0; k < K; ++k)
        if (p.of[k] >= 0 && open[k]) g.within(head[k] - r, head[k] + r, [&](uint32_t o) {
            if (o >= k || p.of[o] != p.of[k] || j.root(o) == j.root(k)) return;
            const V3 d = head[o] - head[k];
            if (dot(d, d) < kApart * kApart) j.join(o, k);
        });
    for (size_t t = 0; t + 2 < p.tri.size(); t += 3) {
        const uint32_t a = p.tri[t], b = p.tri[t + 1], c = p.tri[t + 2];
        if (open[a] && open[b]) j.join(a, b);
        if (open[b] && open[c]) j.join(b, c);
        if (open[a] && open[c]) j.join(a, c);
    }
    std::unordered_map<uint32_t, std::pair<uint32_t, Level>> at;
    for (uint32_t k = 0; k < K; ++k) {
        if (p.of[k] < 0 || !open[k]) continue;
        KeptLeft& l = L[size_t(p.of[k])];
        auto [it, fresh] = at.try_emplace(j.root(k));
        if (fresh) { it->second.first = uint32_t(l.ends.size()); l.ends.emplace_back(); }
        KeptEnd& e = l.ends[it->second.first];
        endOf[k] = int32_t(it->second.first);
        e.area += p.area[k];
        e.lo = std::min(e.lo, head[k].z);
        e.hi = std::max(e.hi, head[k].z);
        it->second.second.add(head[k]);
        e.wide = it->second.second.widest();
    }
    return L;
}

struct KeptBody { float wide = 0, deep = 0; };
inline KeptBody keptBody(const KeptPieces& p, size_t i, const std::vector<V3>& head, const std::vector<int32_t>& endOf, size_t e,
                         const KeptEnd& q, const V3& O) {
    using namespace kept_detail;
    constexpr float kOver = 1.5f, kLink = 0.6f;
    constexpr int kSteps = 36;
    const uint32_t K = uint32_t(p.of.size());
    std::vector<uint8_t> in(K, 0), with(K, 0);
    Cells g(kLink);
    for (uint32_t k = 0; k < K; ++k)
        if (p.of[k] == int32_t(i) && head[k].z >= q.lo - 0.01f && head[k].z <= q.hi + kOver) { in[k] = 1; g.add(head[k], k); }
    g.done();
    Joined j(K);
    for (size_t t = 0; t + 2 < p.tri.size(); t += 3) {
        const uint32_t a = p.tri[t], b = p.tri[t + 1], c = p.tri[t + 2];
        if (in[a] && in[b]) j.join(a, b);
        if (in[b] && in[c]) j.join(b, c);
        if (in[a] && in[c]) j.join(a, c);
    }
    const V3 r{kLink, kLink, kLink};
    for (uint32_t k = 0; k < K; ++k)
        if (in[k]) g.within(head[k] - r, head[k] + r, [&](uint32_t o) {
            if (o >= k || j.root(o) == j.root(k)) return;
            const V3 d = head[o] - head[k];
            if (dot(d, d) < kLink * kLink) j.join(o, k);
        });
    for (uint32_t k = 0; k < K; ++k) if (in[k] && endOf[k] == int32_t(e)) with[j.root(k)] = 1;
    Level x;
    std::array<float, kSteps> a, b;
    a.fill(1e9f);
    b.fill(-1e9f);
    for (uint32_t k = 0; k < K; ++k) {
        if (!in[k] || !with[j.root(k)]) continue;
        x.add(head[k]);
        const float u = head[k].x - O.x, v = head[k].y - O.y, l = std::hypot(u, v);
        const size_t s = size_t(std::clamp(int((std::atan2(v, u) + 3.14159265f) / 6.2831853f * float(kSteps)), 0, kSteps - 1));
        a[s] = std::min(a[s], l);
        b[s] = std::max(b[s], l);
    }
    KeptBody o;
    o.wide = x.widest();
    for (size_t s = 0; s < size_t(kSteps); ++s) o.deep = std::max(o.deep, b[s] - a[s]);
    return o;
}

inline uint32_t keptTail(const KeptPieces& p, size_t i, const std::vector<V3>& head, const std::vector<V3>& strands, uint32_t S, uint32_t P) {
    using namespace kept_detail;
    constexpr float kNear = 0.7f, kPast = 2.5f;
    if (P < 2 || strands.size() != size_t(S) * P || head.size() != p.of.size()) return 0;
    Cells g(kNear), tips(kPast);
    Box box;
    for (uint32_t k = 0; k < head.size(); ++k) if (p.of[k] == int32_t(i)) {
        g.add(head[k], k);
        tips.add(head[k], k);
        box.add(head[k]);
    }
    if (g.in.empty()) return 0;
    g.done();
    tips.done();
    uint32_t n = 0;
    for (uint32_t s = 0; s < S; ++s) {
        const V3* q = &strands[size_t(s) * P];
        if (!(q[P - 1].z < box.lo.z)) continue;
        bool at = false, past = true;
        for (uint32_t j = 0; j < P && !at; ++j) {
            Box v;
            v.add(q[j]);
            if (!box.meets(v, kNear)) continue;
            const V3 r{kNear, kNear, kNear};
            at = g.any(q[j] - r, q[j] + r, [&](uint32_t k) { const V3 d = head[k] - q[j]; return dot(d, d) < kNear * kNear; });
        }
        if (!at) continue;
        Box v;
        v.add(q[P - 1]);
        const V3 r{kPast, kPast, kPast};
        if (box.meets(v, kPast))
            past = !tips.any(q[P - 1] - r, q[P - 1] + r, [&](uint32_t k) {
                const V3 d = head[k] - q[P - 1];
                return dot(d, d) < kPast * kPast;
            });
        n += past ? 1 : 0;
    }
    return n;
}

struct KeptRule {
    float share = 0.15f;
    float high = 3.0f;
    float part = 0.25f;
    float wide = 4.2f;
    float deep = 2.5f;
    float off = 2.0f;
    float offMax = 9.0f;
    float tail = 0.03f;
};
template <class Off>
inline bool keptSlab(const KeptPieces& p, size_t i, const KeptLeft& l, const std::vector<V3>& head, const std::vector<int32_t>& endOf,
                     const V3& O, const std::vector<V3>& strands, uint32_t S, uint32_t P, bool before, Off&& off, const KeptRule& r = {}) {
    if (l.ends.empty() || !(l.area > 0.0f)) return false;
    const float m = before ? 1.25f : 1.0f;
    if (l.open > r.share * m * l.area) return false;
    size_t e = 0;
    for (size_t j = 0; j < l.ends.size(); ++j) {
        const float high = l.ends[j].hi - l.ends[j].lo;
        if (high > r.high * m || high > r.part * m * (l.hi - l.lo)) return false;
        if (l.ends[j].area > l.ends[e].area) e = j;
    }
    const KeptBody b = keptBody(p, i, head, endOf, e, l.ends[e], O);
    if (b.wide < r.wide / m || b.deep < r.deep / m) return false;
    float away = 0.0f, n = 0.0f;
    for (size_t k = 0; k < head.size(); ++k)
        if (p.of[k] == int32_t(i) && endOf[k] == int32_t(e)) { away += off(head[k]); n += 1.0f; }
    if (away < r.off / m * n || away > r.offMax * m * n) return false;
    return float(keptTail(p, i, head, strands, S, P)) <= r.tail * float(S);
}

template <class Open, class Off>
inline uint32_t hideWithKept(const KeptPieces& p, const std::vector<uint8_t>& gone, const std::vector<V3>& kept,
                             const std::vector<V3>& strands, uint32_t S, uint32_t P, Open&& open, Off&& off, std::vector<uint8_t>& hide) {
    using namespace kept_detail;
    if (P < 2 || strands.size() != size_t(S) * P || hide.size() != strands.size() || kept.size() != p.of.size() || gone.size() != p.count) return 0;
    constexpr float kNear = 0.7f, kOff = 1.0f, kPast = 2.5f;
    Cells g(kNear), tips(kPast);
    Box box;
    for (uint32_t k = 0; k < kept.size(); ++k)
        if (p.of[k] >= 0 && gone[size_t(p.of[k])]) {
            g.add(kept[k], k);
            tips.add(kept[k], k);
            box.add(kept[k]);
        }
    if (g.in.empty()) return 0;
    g.done();
    tips.done();
    auto dist = [&](const V3& v, float r) {
        float best = r * r;
        const Cells& grid = r > kNear ? tips : g;
        grid.within(v - V3{r, r, r}, v + V3{r, r, r}, [&](uint32_t k) { const V3 d = kept[k] - v; best = std::min(best, dot(d, d)); });
        return std::sqrt(best);
    };
    auto in = [&](const V3& v, float r) {
        return v.x > box.lo.x - r && v.x < box.hi.x + r && v.y > box.lo.y - r && v.y < box.hi.y + r && v.z > box.lo.z - r && v.z < box.hi.z + r;
    };
    uint32_t n = 0;
    for (uint32_t s = 0; s < S; ++s) {
        const V3* q = &strands[size_t(s) * P];
        bool any = false;
        for (uint32_t j = 0; j < P && !any; ++j) any = in(q[j], kNear);
        if (!any) continue;
        if (in(q[0], kNear) && dist(q[0], kNear) < kNear && off(q[0]) > kOff) {
            const bool past = !in(q[P - 1], kPast) || dist(q[P - 1], kPast) >= kPast;
            if (past && !open(q[0])) continue;
            hide[size_t(s) * P] = 1;
            ++n;
            continue;
        }
        uint32_t first = P;
        bool with = true;
        for (uint32_t j = 1; j < P && with; ++j) {
            if (!open(q[j])) continue;
            first = std::min(first, j);
            with = in(q[j], kNear) && dist(q[j], kNear) < kNear && off(q[j]) > kOff;
        }
        if (!with || first == P) continue;
        for (uint32_t j = first; j < P; ++j) hide[size_t(s) * P + j] = 1;
        ++n;
    }
    return n;
}

template <class Skin>
inline uint32_t leadKeptEnds(const KeptPieces& p, const std::vector<V3>& head, const std::vector<int32_t>& endOf,
                             const std::vector<KeptLeft>& left, const std::vector<uint8_t>& gone, const V3& O, Skin&& skin,
                             std::vector<V3>& pos, std::vector<float>& push) {
    const size_t K = p.of.size();
    if (head.size() != K || endOf.size() != K || pos.size() != K || push.size() != K || left.size() != p.count || gone.size() != p.count) return 0;
    constexpr float kAbove = 3.0f, kSide = 2.5f, kStep = 0.5f;
    uint32_t n = 0;
    std::vector<uint32_t> in;
    std::vector<float> dist, room;
    for (size_t i = 0; i < left.size(); ++i) {
        if (gone[i]) continue;
        for (size_t e = 0; e < left[i].ends.size(); ++e) {
            const KeptEnd& q = left[i].ends[e];
            const float high = q.hi - q.lo;

            const float hangs = std::min({high - 3.0f, 2.0f * (5.0f - q.wide), 3.0f * (high / std::max(q.wide, 0.1f) - 1.2f), 1.0f});
            if (!(hangs > 0.0f)) continue;
            V3 top{};
            float w = 0.0f;
            for (size_t k = 0; k < K; ++k)
                if (p.of[k] == int32_t(i) && endOf[k] == int32_t(e) && head[k].z > q.hi - 1.0f) { top += head[k]; w += 1.0f; }
            if (!(w > 0.0f)) continue;
            top *= 1.0f / w;
            in.clear();
            float lost = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                if (p.of[k] != int32_t(i)) continue;
                if (endOf[k] == int32_t(e)) { in.push_back(uint32_t(k)); continue; }
                if (endOf[k] >= 0 || head[k].z < q.hi - 1.0f || head[k].z > q.hi + kAbove || std::hypot(head[k].x - top.x, head[k].y - top.y) > kSide) continue;
                in.push_back(uint32_t(k));
                if (head[k].z < q.hi + 2.0f) lost = std::max(lost, push[k]);
            }
            lost *= hangs * std::clamp((lost - 0.5f) / 1.5f, 0.0f, 1.0f);
            if (lost < 0.05f) continue;
            const float way = std::clamp(3.0f * lost, 3.0f, std::max(3.0f, high));
            dist.assign(in.size(), 0.0f);
            room.assign(size_t((high + kAbove) / kStep) + 4, 1e9f);
            const auto step = [&](float z) { return std::clamp((q.hi + kAbove - z) / kStep, 0.0f, float(room.size() - 2)); };
            for (size_t a = 0; a < in.size(); ++a) {
                const V3& v = head[in[a]];
                const V3 ro{O.x, O.y, std::min(O.z, v.z)};
                const float l = len(v - ro);
                float t = 0.0f;
                dist[a] = l;
                if (l < 1e-3f || !skin(ro, (v - ro) * (1.0f / l), l + 4.0f, t)) continue;
                const float s = step(v.z), free = std::max(0.0f, l - t - 0.24f);
                for (int b = int(s) - 1; b <= int(s) + 2; ++b) if (b >= 0 && b < int(room.size())) room[size_t(b)] = std::min(room[size_t(b)], free);
            }
            for (size_t a = 0; a < in.size(); ++a) {
                const uint32_t k = in[a];
                const V3& v = head[k];
                const float down = q.hi - v.z, u = std::clamp(down > 0.0f ? down / way : -down / kAbove, 0.0f, 1.0f);
                const float s = step(v.z), f = s - std::floor(s);
                const float most = room[size_t(s)] * (1.0f - f) + room[size_t(s) + 1] * f;

                const float by = std::min(lost * (down > 0.0f ? (1.0f - u) * (1.0f - u) : 1.0f - u * u * (3.0f - 2.0f * u)), most);
                const float l = dist[a];
                if (by <= push[k] || by < 1e-3f || l < 2.0f + by) continue;
                const V3 ro{O.x, O.y, std::min(O.z, v.z)};
                pos[k] = ro + (v - ro) * ((l - by) / l);
                push[k] = by;
            }
            ++n;
        }
    }
    return n;
}

template <class Skin, class Set>
inline uint32_t rideKept(const std::vector<V3>& kept, const std::vector<V3>& pos, const std::vector<uint8_t>& led,
                         const std::vector<V3>& strands, uint32_t S, uint32_t P, const V3& O, Skin&& skin, Set&& set) {
    using namespace kept_detail;
    if (P < 2 || strands.size() != size_t(S) * P || pos.size() != kept.size() || led.size() != kept.size()) return 0;
    constexpr float kNear = 0.7f, kOff = 1.0f;
    Cells g(kNear);
    Box box;
    for (uint32_t k = 0; k < kept.size(); ++k) if (led[k]) { g.add(kept[k], k); box.add(kept[k]); }
    if (g.in.empty()) return 0;
    g.done();
    const V3 r{kNear, kNear, kNear};
    auto next = [&](const V3& v) {
        int32_t best = -1;
        Box at;
        at.add(v);
        if (!box.meets(at, kNear)) return best;
        float d2 = kNear * kNear;
        g.within(v - r, v + r, [&](uint32_t k) { const V3 d = kept[k] - v; if (const float q = dot(d, d); q < d2) { d2 = q; best = int32_t(k); } });
        return best;
    };
    uint32_t n = 0;
    for (uint32_t s = 0; s < S; ++s) {
        const V3* q = &strands[size_t(s) * P];
        int32_t k = next(q[0]);
        if (k < 0) continue;
        const V3 ro{O.x, O.y, std::min(O.z, q[0].z)};
        const float l = len(q[0] - ro);
        float t = 0.0f;
        if (l < 1e-3f || (skin(ro, (q[0] - ro) * (1.0f / l), l + 4.0f, t) && l - t < kOff)) continue;
        V3 by = pos[size_t(k)] - kept[size_t(k)];
        for (uint32_t j = 0; j < P; ++j) {
            if (k = next(q[j]); k >= 0) by = pos[size_t(k)] - kept[size_t(k)];
            set(size_t(s) * P + j, q[j] + by);
        }
        ++n;
    }
    return n;
}

}
