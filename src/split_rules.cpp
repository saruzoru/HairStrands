// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "split_rules.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>

namespace hs::split {
namespace {
constexpr float kStubLength = 3.0f;
constexpr float kWaveRate[4] = {1.0f, 1.9f, 1.3f, 0.9f};
constexpr float kRankBand = 0.02f;
constexpr float kPlay = 1.12f;
constexpr float kJump = 0.30f;

enum What : uint32_t {
    kFork = 0, kRank = 1, kLongest = 2, kLoss = 3, kSideWave = 4, kDepthWave = 6, kLean = 8, kStiffness = 9, kInertia = 10,
    kWaveFreq = 11, kWavePhase = 15, kCurlPhase = 19, kCurlRadius = 20, kStrength = 21, kFan = 24
};

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
float unit01(uint64_t h) { return float(h >> 40) / float(1ull << 24); }

float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
float eased(float x) { return x * x * (3.0f - 2.0f * x); }
float shareOf(float seconds, float whole) { return whole > 0.0f ? (seconds > 0.0f ? std::min(seconds / whole, 1.0f) : 0.0f) : 1.0f; }
V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

float sinTurns(float x) {
    x -= float(int(x + 0.5f));
    const float q = x * x;
    return x * (0.25f - q) * (25.132732f + q * (-64.834831f + q * (67.046494f + q * (-38.139862f + q * 12.268764f))));
}

uint32_t nextNumber() {
    static std::atomic<uint32_t> n{0};
    return ++n;
}

class Near {
public:
    Near(const std::vector<V3>& points, float reach) : r_(reach) {
        for (const V3& p : points) if (finite(p)) p_.push_back(p);
        std::sort(p_.begin(), p_.end(), [](const V3& a, const V3& b) { return a.x < b.x; });
    }
    bool operator()(const V3& q) const {
        auto it = std::lower_bound(p_.begin(), p_.end(), q.x - r_, [](const V3& a, float x) { return a.x < x; });
        for (; it != p_.end() && it->x <= q.x + r_; ++it) {
            const V3 d = *it - q;
            if (dot(d, d) <= r_ * r_) return true;
        }
        return false;
    }

private:
    std::vector<V3> p_;
    float r_;
};

int forkOf(int a, int e, int x, float n0, bool tied) {
    const int top = std::max(a, x);
    int f;
    if (tied) {
        f = top + 1 + int(n0 * float(std::max(e - 3 - top, 0)));
    } else {
        const int h = int(3.0f * n0);
        f = (a + e + 1) / 2 - 1 + h;
        if (f <= top) f = std::max((top + e + 1) / 2 - 1 + h, top + 1);
    }
    f = std::min(f, e - 3);
    if (f <= top) f = e - 2 >= std::max(x, a + 1) ? e - 2 : -1;
    return f;
}

void clear(Carriers& o, PartNumbers& u, uint32_t n, uint32_t rows, int parts) {
    const uint32_t N = uint32_t(std::clamp(parts, 1, int(kMaxParts)));
    const size_t cells = size_t(n) * rows, own = size_t(n) * N;
    o.n = n; o.rows = rows; o.parts = N;
    o.strand.assign(n, 0);
    o.nth.assign(n, 0);
    o.fork.assign(n, kWhole);
    o.end.assign(n, 0);
    o.held.assign(n, 0);
    o.why.assign(n, Why::notDrawn);
    o.rank.assign(n, 0.0f);
    o.longest.assign(n, 0);
    o.below.assign(n, 0.0f);
    o.t.assign(cells, 0.0f);
    o.rise.assign(cells, 0.0f);
    o.along.assign(cells, 0.0f);
    o.left.clear();
    o.of.assign(cells, 1.0f);
    o.share.assign(cells * N, 0.0f);
    o.side.assign(cells * N, 0.0f);
    o.depth.assign(cells * N, 0.0f);
    o.spread.clear();
    o.ownEnd.assign(own, 0.0f);
    o.lastTouch.assign(own, 0);
    o.width = 0.0f;
    u.kScale.assign(own, 0.0f);
    u.iScale.assign(own, 0.0f);
    u.freq.assign(own * 4, 0);
    u.phase.assign(own * 4, 0.0f);
    u.curlPhase.assign(own, 0.0f);
    u.curlRadius.assign(own, 0.0f);
}

void name(Carriers& o, uint32_t c, uint32_t strand, uint32_t nth) {
    o.strand[c] = strand;
    o.nth[c] = uint8_t(nth);
    o.rank[c] = unit(strand, nth, 0, kRank);
    const int half = int(2.0f * unit(strand, nth, 0, kLongest));
    o.longest[c] = uint8_t(o.parts > 2 ? 2 * half : o.parts == 2 ? half : 0);
}

void lay(Carriers& o, PartNumbers& u, uint32_t c, const float* arc, const Look& look) {
    const uint32_t N = o.parts, rows = o.rows, f = o.fork[c], e = o.end[c];
    float *t = &o.t[size_t(c) * rows], *rise = &o.rise[size_t(c) * rows];
    const float way = arc[e] - arc[f];
    for (uint32_t j = f + 1; j < rows; ++j) {
        t[j] = j >= e ? 1.0f : (way > 1e-4f ? clamp01((arc[j] - arc[f]) / way) : float(j - f) / float(e - f));
        rise[j] = std::pow(t[j], look.wavePow);
    }
    for (uint32_t k = 0; k < N; ++k) {
        const size_t p = size_t(c) * N + k;
        const auto own = [&](uint32_t what) { return unit(o.strand[c], o.nth[c], k, what); };
        u.kScale[p] = own(kStiffness);
        u.iScale[p] = own(kInertia);
        for (uint32_t w = 0; w < 4; ++w) {
            u.freq[p * 4 + w] = uint32_t((0.6f + 0.9f * own(kWaveFreq + w)) * kWaveRate[w] * 65536.0f);
            u.phase[p * 4 + w] = own(kWavePhase + w);
        }
        u.curlPhase[p] = 2.0f * own(kCurlPhase) - 1.0f;
        u.curlRadius[p] = own(kCurlRadius);
    }
}

void spreadOut(Carriers& o, uint32_t c, const Look& look) {
    const uint32_t N = o.parts, rows = o.rows, f = o.fork[c], e = o.end[c], s = o.strand[c], r = o.nth[c];
    const float *t = &o.t[size_t(c) * rows], *rise = &o.rise[size_t(c) * rows];
    const float size = o.below[c] / look.lengthOne, n = unit(s, r, 0, kStrength);
    const float strength = look.strengthMin + look.strengthSpan * n * n * n;
    const float g = std::clamp(size, look.spreadLeast, look.spreadMost) * strength, fan = look.fan * std::min(o.below[c], look.fanLong) * strength;
    const float more = std::clamp(size, 1.0f, look.turnsMost);
    float away[256];
    for (uint32_t j = f + 1; j <= e; ++j) away[j] = std::pow(t[j], look.fanPow);
    for (uint32_t k = 0; k < N; ++k) {
        const auto own = [&](uint32_t what) { return unit(s, r, k, what); };
        const float p = own(kSideWave), v = (look.turnsMin + look.turnsSpan * own(kSideWave + 1)) * more;
        const float pd = own(kDepthWave), vd = (look.turnsMin + look.turnsSpan * own(kDepthWave + 1)) * more;
        const float zero = sinTurns(p), zeroD = sinTurns(pd), lean = g * look.leanDepth * (2.0f * own(kLean) - 1.0f);
        const float a = g * look.waveSide, b = g * look.waveDepth;
        const float place = float(2 * int(k) + 1 - int(N)) / float(N - 1);
        float out = fan * (look.fanSide * place + look.fanStray * (2.0f * own(kFan) - 1.0f));
        float deep = fan * look.fanDepth * (2.0f * own(kFan + 1) - 1.0f);
        const float far = std::sqrt(out * out + deep * deep), near = far > look.fanMost ? look.fanMost / far : 1.0f;
        out *= near;
        deep *= near;
        float *side = &o.side[(size_t(c) * N + k) * rows], *depth = &o.depth[(size_t(c) * N + k) * rows];
        for (uint32_t j = f + 1; j <= e; ++j) {
            side[j] = a * (sinTurns(p + v * t[j]) - zero) * rise[j] + out * away[j];
            depth[j] = b * (sinTurns(pd + vd * t[j]) - zeroD) * rise[j] + lean * t[j] + deep * away[j];
        }
    }
}

template <class F>
void widths(Carriers& o, uint32_t c, const Sliders& sliders, const Look& look, F thin) {
    const uint32_t N = o.parts, rows = o.rows, f = o.fork[c], e = o.end[c];
    const float *t = &o.t[size_t(c) * rows], loss = look.lossBase + look.lossVar * clamp01(sliders.uneven);
    const float least = std::max(t[f + 2], o.below[c] > look.shortest ? look.shortest / o.below[c] : 1.0f);
    const float length = clamp01(o.below[c] / look.fanLong);
    float *of = &o.of[size_t(c) * rows], *share = &o.share[size_t(c) * N * rows], *end = &o.ownEnd[size_t(c) * N];
    for (uint32_t k = 0; k < N; ++k) {
        const float q = unit(o.strand[c], o.nth[c], k, kLoss);
        end[k] = k == o.longest[c] ? 1.0f : std::max(1.0f - loss * (look.lossLeast + (1.0f - look.lossLeast) * q * q), least);
        uint32_t last = f + 1;
        while (last < e && t[last] < end[k]) ++last;
        o.lastTouch[size_t(c) * N + k] = uint8_t(last);
    }
    for (uint32_t j = 0; j < f; ++j) of[j] = thin(j);
    for (uint32_t j = f; j <= e; ++j) {
        const float one = 1.0f / float(N) * (1.0f + look.wider * clamp01(t[j] / look.ramp));
        float rel[kMaxParts], sum = 0.0f;
        for (uint32_t k = 0; k < N; ++k) {
            const float left = (end[k] - t[j]) / look.endLong;
            rel[k] = end[k] >= 1.0f || left >= 1.0f ? one : left > 0.0f ? one * std::pow(left, look.endPow) : 0.0f;
            sum += rel[k];
        }
        for (uint32_t k = 0; k < N; ++k) share[size_t(k) * rows + j] = rel[k] / sum;
        const float down = clamp01((t[j] - look.fillFrom) / (1.0f - look.fillFrom));
        of[j] = thin(j) * std::max(sum, look.fill + (look.fillEnd - look.fill) * length * length * down);
    }
}

template <class F>
void finish(Carriers& o, const Look& look, F half) {
    const float at = look.widthAt;
    std::vector<float> w;
    w.reserve(o.n);
    for (uint32_t c = 0; c < o.n; ++c) {
        if (o.fork[c] == kWhole) continue;
        const float *t = &o.t[size_t(c) * o.rows], *of = &o.of[size_t(c) * o.rows];
        uint32_t j = o.fork[c];
        while (t[j + 1] < at) ++j;
        const float a = half(c, j) * of[j], b = half(c, j + 1) * of[j + 1];
        w.push_back(2.0f * (a + (b - a) * ((at - t[j]) / (t[j + 1] - t[j]))));
    }
    o.width = 0.0f;
    if (!w.empty()) {
        std::nth_element(w.begin(), w.begin() + std::ptrdiff_t(w.size() / 2), w.end());
        o.width = w[w.size() / 2];
    }
    o.revision = nextNumber();
}

template <class T>
int at(const std::vector<T>& v, uint32_t s, int without) { return s < v.size() ? int(v[s]) : without; }

}

Look Look::quiet() {
    Look l;
    l.waveSide = 0.035f;
    l.waveDepth = 0.035f;
    l.fan = 0.03f;
    l.leanDepth = 0.05f;
    l.strengthMin = 1.0f;
    l.strengthSpan = 0.0f;
    return l;
}

const char* text(Why why) {
    static constexpr const char* kText[] = {"split", "off", "not drawn", "upside down", "no freedom", "braid", "scalp shell",
                                            "too short", "end not free", "no room for a fork"};
    static_assert(std::size(kText) == size_t(Why::count));
    return why < Why::count ? kText[size_t(why)] : "?";
}

float hash01(uint64_t x) { return unit01(splitmix(x)); }

float unit(uint32_t strand, uint32_t nth, uint32_t part, uint32_t what) {
    return hash01(((uint64_t(strand) * 4 + nth) * 4 + part) * 32 + what + 0x5311);
}

void planMain(const StrandSim& sim, const HangEval& evaluated, const std::vector<V3>& keptCards, int parts, const Look& look,
              Carriers& out, PartNumbers& numbers) {
    const Layout& L = sim.layout();
    const uint32_t S = L.strands, P = L.points;
    const std::vector<V3>&rest = sim.restVerts(), &centre = sim.restCenters();
    clear(out, numbers, S, P, parts);
    out.spread.assign(size_t(S) * out.parts * P, V3{});
    out.left.assign(size_t(S) * P, 0.0f);
    const bool tie = L.tie != 0 || evaluated.tailBundle;
    const Near kept(keptCards, look.cardNear);
    std::vector<float> arc(P);
    for (uint32_t s = 0; s < S; ++s) {
        name(out, s, s, 0);
        const V3* C = &centre[size_t(s) * P];

        int e = int(P) - 1;
        while (e >= 0 && !sim.pointDrawn(s, uint32_t(e), true, false)) --e;
        int a = std::max(e, 0);
        while (a > 0 && sim.pointDrawn(s, uint32_t(a - 1), true, false)) --a;
        out.end[s] = uint8_t(std::max(e, 0));
        for (uint32_t j = 1; j < P; ++j) arc[j] = arc[j - 1] + len(C[j] - C[j - 1]);

        Why& why = out.why[s];
        if (parts < 2) { why = Why::off; continue; }
        if (e < 0) { why = Why::notDrawn; continue; }
        if (sim.strandReversed(s)) { why = Why::reversed; continue; }
        if (!(sim.strandMobility(s) > 0.0f)) { why = Why::noFreedom; continue; }
        if (sim.braidMember(s)) { why = Why::braid; continue; }
        if (L.headMob >= 0) { why = Why::shell; continue; }
        if (at(evaluated.growState, s, 0) == Hang::kGrowStub || !(arc[e] - arc[a] >= kStubLength)) { why = Why::tooShort; continue; }
        const bool hangs = at(evaluated.hangs, s, 0) != 0;
        if (!hangs && (tie || kept(C[e]))) { why = Why::endNotFree; continue; }
        int x = at(evaluated.exitAt, s, -1);
        if (x < 0) x = a;
        const bool tied = hangs && (tie || evaluated.tied);
        if (tied) {
            const int join = at(evaluated.joinAt, s, -1);
            if (join + 1 <= e - 3) x = std::max(x, join);
        }
        const int f = forkOf(a, e, x, unit(s, 0, 0, kFork), tied);
        if (f < 0 || (e - f < 3 && !(arc[e] - arc[f] >= look.forkShort))) { why = Why::noFork; continue; }
        why = Why::splits;
        out.fork[s] = uint8_t(f);
        out.held[s] = uint8_t(x);
        out.below[s] = arc[e] - arc[f];
        lay(out, numbers, s, arc.data(), look);
        spreadOut(out, s, look);
        const float way = std::max(arc[e] - arc[x], 1e-4f);
        for (int j = 0; j < int(P); ++j) {
            out.along[size_t(s) * P + j] = float(j) / float(P - 1);
            out.left[size_t(s) * P + j] = j >= e ? 0.0f : clamp01((arc[e] - arc[j]) / way);
        }

        V3 A{}, B{};
        for (int j = a; j <= e; ++j) {
            const size_t i = size_t(s) * P + j;
            const V3 h = rest[2 * i + 1] - centre[i];
            const float hl = len(h);
            if (hl >= 1e-4f) A = h * (1.0f / hl);
            const V3 b = cross(C[std::min(j + 1, e)] - C[std::max(j - 1, a)], A);
            const float bl = len(b);
            if (bl > 1e-6f) B = b * (1.0f / bl);
            if (j <= f) continue;
            for (uint32_t k = 0; k < out.parts; ++k) {
                const size_t q = (size_t(s) * out.parts + k) * P + j;
                out.spread[q] = A * out.side[q] + B * out.depth[q];
            }
        }
    }
    out.planned = out.revision = nextNumber();
}

void planRibbons(const StrandSim& sim, const Hang& hang, uint32_t, int parts, const Look& look, Carriers& out, PartNumbers& numbers) {
    const uint32_t K = hang.strands(), Q = hang.points(), S = sim.layout().strands;
    clear(out, numbers, K, Q, parts);
    std::vector<uint8_t> count(S, 0);
    for (uint32_t k = 0; k < K; ++k) {
        const int32_t parent = hang.parentOf(k);
        Hang::RibbonRest rest;
        if (parent < 0 || uint32_t(parent) >= S || !hang.ribbonRest(k, rest)) continue;
        const uint32_t s = uint32_t(parent), nth = std::min<uint32_t>(count[s]++, 3);
        name(out, k, s, nth);
        const int first = int(rest.own), e = int(Q) - 1;
        out.end[k] = uint8_t(e);
        out.held[k] = uint8_t(std::max(first - 1, 0));
        if (parts < 2) { out.why[k] = Why::off; continue; }
        const int f = std::min(first + look.forkRibbon + int(3.0f * unit(s, 0, 0, kFork)), e - 3);
        if (f - first < 3) { out.why[k] = Why::noFork; continue; }
        out.why[k] = Why::splits;
        out.fork[k] = uint8_t(f);
        lay(out, numbers, k, rest.arc, look);
        for (int j = 0; j <= e; ++j) {
            const float down = rest.free > 1e-4f ? (rest.arc[j] - rest.joinArc) / rest.free : float(j - first + 1) / float(e - first + 1);
            out.along[size_t(k) * Q + j] = j == e ? 1.0f : rest.joinU + (1.0f - rest.joinU) * clamp01(down);
        }
    }
    out.planned = out.revision = nextNumber();
}

void tablesMain(const StrandSim& sim, const Sliders& sliders, const Look& look, Carriers& io) {
    const std::vector<V3>&rest = sim.restVerts(), &centre = sim.restCenters();

    for (uint32_t s = 0; s < io.n; ++s) {
        if (io.fork[s] == kWhole) continue;
        widths(io, s, sliders, look, [&](uint32_t j) { return j == io.end[s] ? look.tip : 1.0f; });
    }
    finish(io, look, [&](uint32_t s, uint32_t j) { const size_t i = size_t(s) * io.rows + j; return len(rest[2 * i + 1] - centre[i]); });
}

void tablesRibbons(const Hang& hang, uint32_t, const Sliders& sliders, const Look& look, Carriers& io) {
    for (uint32_t k = 0; k < io.n; ++k) {
        Hang::RibbonRest rest;
        if (io.fork[k] == kWhole || !hang.ribbonRest(k, rest)) continue;
        const float below = rest.arc[io.end[k]] - rest.arc[io.fork[k]];
        if (io.below[k] != below || below == 0.0f) {
            io.below[k] = below;
            spreadOut(io, k, look);
        }
        widths(io, k, sliders, look, [](uint32_t) { return 1.0f; });
    }
    finish(io, look, [&](uint32_t k, uint32_t j) { Hang::RibbonRest rest; return hang.ribbonRest(k, rest) ? rest.half[j] : 0.0f; });
}

void Opening::reset(size_t strands) {
    clockF.assign(strands, 0.0f);
    clockM.assign(strands, 0.0f);
    f.assign(strands, 0.0f);
    m.assign(strands, 0.0f);
    state_.assign(strands, uint8_t(0));
    open = 0;
    used = seen_ = 0.0f;
}

void Opening::step(float realSeconds, const std::vector<float>& rank, int parts, const Sight& sight, const Look& look,
                   const uint8_t* may, const uint8_t* seen) {
    enum : uint8_t { kUpF = 1, kUpM = 2, kHurry = 4, kRunsF = 8, kRunsM = 16 };
    const float slow = shareOf(realSeconds, look.openSeconds), quick = shareOf(realSeconds, look.quickSeconds);

    const float d = std::max(1.0f, sight.distance);
    const bool jump = !(seen_ > 0.0f) || std::fabs(d - seen_) > kJump * seen_;
    if (jump) used = d;
    else if (d > kPlay * used) used = d / kPlay;
    else if (d < used / kPlay) used = d * kPlay;
    seen_ = d;

    const auto share = [&](int n) {
        float a = 1.0f;
        if (!sight.raceMenu) {
            const float px = sight.width / float(n) * sight.focal / used, away = used / std::max(sight.zoom, 1e-3f);
            a = clamp01((px - look.pxNone) / (look.pxAll - look.pxNone)) * clamp01((sight.limit - away) / (0.25f * sight.limit));
        }
        return std::min(a, clamp01(sight.time));
    };

    const auto runsUp = [](bool up, float place, float part) {
        if (!(part > 0.0f)) return false;
        if (part >= 1.0f) return true;
        const float a = 1.04f * part - 0.02f;
        return place < a - kRankBand || (up && place <= a + kRankBand);
    };

    const bool groups = parts > 2;
    const float openF = parts < 2 ? 0.0f : share(2), openM = groups ? share(parts) : 0.0f;
    open = 0;
    for (size_t s = 0, n = std::min(state_.size(), rank.size()); s < n; ++s) {
        const uint8_t was = state_[s];
        const bool allowed = parts >= 2 && (!may || may[s]);
        const bool wantF = runsUp((was & kUpF) != 0, rank[s], openF), wantM = runsUp((was & kUpM) != 0, rank[s], openM);
        const bool upF = allowed && wantF;
        const float endF = upF ? 1.0f : 0.0f, endM = upF && wantM ? 1.0f : 0.0f;
        bool hurry = !allowed || (was & kHurry) != 0;
        float &cf = clockF[s], &cm = clockM[s];
        if (jump || (seen && !seen[s])) {
            cf = endF;
            cm = endM;
        } else {
            const float move = hurry ? quick : slow;
            if (groups && !upF && cf > 0.0f && cm > 0.0f) {
                cm = std::max(cm - move, 0.0f);
            } else {
                if (groups) cm = upF && cf >= 1.0f ? (wantM ? std::min(cm + move, 1.0f) : std::max(cm - move, 0.0f)) : 0.0f;
                cf = upF ? std::min(cf + move, 1.0f) : std::max(cf - move, 0.0f);
            }
        }
        if (allowed && cf == endF && (!groups || cm == endM)) hurry = false;
        const bool runsM = groups && endM > 0.0f && cf >= 1.0f;
        state_[s] = uint8_t((wantF ? kUpF : 0) | (wantM ? kUpM : 0) | (hurry ? kHurry : 0) | (upF ? kRunsF : 0) | (runsM ? kRunsM : 0));
        f[s] = eased(cf);
        m[s] = groups ? eased(cm) : 1.0f;
        open += f[s] > 0.0f;
    }
}

void drawsNow(const StrandSim& sim, const std::vector<uint8_t>* cuts, std::vector<uint8_t>& out) {
    const uint32_t S = sim.layout().strands, P = sim.layout().points;
    out.resize(S);
    for (uint32_t s = 0; s < S; ++s) out[s] = sim.strandRevealed(s) && !(cuts && s < cuts->size() && (*cuts)[s] < P);
}

void drawsNow(const Hang& hang, std::vector<uint8_t>& out) {
    out.resize(hang.strands());
    for (uint32_t k = 0; k < out.size(); ++k) out[k] = hang.ribbonShare(k) > 0.5f;
}

void OpenParts::fill(const Carriers& c, const Opening& opening, const uint8_t* draws) {
    list.clear();
    for (uint32_t i = 0; i < c.n; ++i) {
        if (c.fork[i] == kWhole || (draws && !draws[i]) || !opening.runs(c.strand[i])) continue;
        const bool all = opening.runsSecond(c.strand[i]);
        for (uint32_t k = 0; k < c.parts; ++k)
            if (all || !second(c.parts, k)) list.push_back(i * kMaxParts + k);
    }
}

uint32_t moveOver(Carriers& now, PartNumbers& nowNumbers, const Carriers& next, const PartNumbers& nextNumbers,
                  const Opening& opening, const uint8_t* draws, const uint8_t* seen, uint8_t* may) {
    if (now.planned == next.planned) return 0;
    const auto isOpen = [&](uint32_t s) { return opening.runs(s) && (!seen || seen[s]); };
    uint32_t waiting = 0;
    bool moved = false;
    if (!now.n || !next.n) {
    } else if (now.n != next.n || now.rows != next.rows || now.parts != next.parts) {
        for (uint32_t s = 0; s < opening.f.size(); ++s)
            if (isOpen(s)) { may[s] = 0; ++waiting; }
    } else {
        for (uint32_t c = 0; c < now.n; ++c) {
            const uint32_t a = now.strand[c], b = next.strand[c];
            const bool same = now.fork[c] == next.fork[c] && now.end[c] == next.end[c] && a == b && now.nth[c] == next.nth[c];
            if (same && now.held[c] == next.held[c] && now.why[c] == next.why[c]) continue;
            const bool shows = !same && (!draws || draws[c]);
            const bool waitA = shows && now.fork[c] != kWhole && isOpen(a), waitB = shows && next.fork[c] != kWhole && isOpen(b);
            if (waitA) may[a] = 0;
            if (waitB) may[b] = 0;
            if (waitA || waitB) { ++waiting; continue; }
            moved = true;
            const auto take = [&](auto& to, const auto& from) {
                const size_t each = from.size() / now.n;
                std::copy_n(from.begin() + std::ptrdiff_t(c * each), each, to.begin() + std::ptrdiff_t(c * each));
            };
            take(now.strand, next.strand); take(now.nth, next.nth); take(now.fork, next.fork); take(now.end, next.end);
            take(now.held, next.held); take(now.why, next.why); take(now.rank, next.rank); take(now.longest, next.longest);
            take(now.below, next.below); take(now.t, next.t); take(now.rise, next.rise); take(now.along, next.along);
            take(now.left, next.left); take(now.of, next.of); take(now.share, next.share); take(now.side, next.side);
            take(now.depth, next.depth); take(now.spread, next.spread); take(now.ownEnd, next.ownEnd);
            take(now.lastTouch, next.lastTouch);
            PartNumbers& u = nowNumbers;
            const PartNumbers& v = nextNumbers;
            take(u.kScale, v.kScale); take(u.iScale, v.iScale); take(u.freq, v.freq); take(u.phase, v.phase);
            take(u.curlPhase, v.curlPhase); take(u.curlRadius, v.curlRadius);
        }
    }
    if (!waiting) {
        now = next;
        nowNumbers = nextNumbers;
    } else if (moved) {
        now.planned = now.revision = nextNumber();
    }
    return waiting;
}

void WidthsInUse::step(float realSeconds, const Carriers& now, const Look& look, const uint8_t* draws, const uint8_t* seen) {
    const size_t rows = now.rows, cells = size_t(now.n) * rows;
    const bool all = of.size() != cells || has_.size() != now.n;
    if (all) {
        of.assign(cells, 1.0f);
        from_.assign(cells, 1.0f);
        clock_.assign(now.n, 1.0f);
        has_.assign(now.n, 0);
    }
    const float move = shareOf(realSeconds, look.quickSeconds);
    bool changed = all;
    for (uint32_t c = 0; c < now.n; ++c) {
        const bool splits = now.fork[c] != kWhole && (!draws || draws[c]);
        const uint32_t has = splits ? now.fork[c] | uint32_t(now.end[c]) << 8 | now.parts << 16 | uint32_t(now.held[c]) << 24 : 0;
        float *a = &of[c * rows], *from = &from_[c * rows], &clock = clock_[c];
        if (has != has_[c]) {
            has_[c] = has;
            std::copy_n(a, rows, from);
            clock = 0.0f;
        } else if (clock >= 1.0f && (now.revision == tables_ || !splits) && !all) {
            continue;
        }
        clock = all || (seen && !seen[now.strand[c]]) ? 1.0f : std::min(clock + move, 1.0f);
        const float k = eased(clock);
        for (size_t j = 0; j < rows; ++j) {
            const float to = splits ? now.of[c * rows + j] : 1.0f;
            a[j] = clock >= 1.0f ? to : from[j] + (to - from[j]) * k;
        }
        changed = true;
    }
    tables_ = now.revision;
    if (changed) revision = nextNumber();
}

}
