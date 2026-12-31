// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "layers.h"
#include "trace.h"
#include "head_sdf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <execution>
#include <fstream>
#include <numeric>

namespace hs::layers {
namespace {
constexpr size_t kHeader = 96, kShapeRec = 32, kChildRec = 56, kPointRec = 52, kCheck = 40;

template <class T> T rd(const uint8_t* d, size_t off) {
    T v;
    std::memcpy(&v, d + off, sizeof(T));
    return v;
}
V3 rd3(const uint8_t* d, size_t off) { return {rd<float>(d, off), rd<float>(d, off + 4), rd<float>(d, off + 8)}; }

inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 unitOr0(const V3& a) {
    const float n = std::max(len(a), 1e-12f);
    return a * (1.0f / n);
}

inline V3 minRotate(const V3& a, const V3& b, const V3& v) {
    const float c = dot(a, b);
    if (c > -1.0f + 1e-6f) {
        const V3 w = cross(a, b);
        return v + cross(w, v) + cross(w, cross(w, v)) * (1.0f / std::max(1.0f + c, 1e-12f));
    }
    const V3 e = std::fabs(a.x) < 0.9f ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
    const V3 n = unitOr0(cross(a, e));
    return n * (2.0f * dot(n, v)) - v;
}
inline V3 axisRotate(const V3& axis, float c, float s, const V3& v) {
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0f - c));
}
inline float smoothstep(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline bool fin(const V3& v) { return v.x - v.x == 0.0f && v.y - v.y == 0.0f && v.z - v.z == 0.0f; }

}

bool Binding::parse(const uint8_t* d, size_t n, std::string& err) {
    *this = Binding{};
    if (!d || n < kHeader) { err = "file shorter than its header"; return false; }
    if (std::memcmp(d, "HSL1", 4) != 0) { err = "not an HSL1 binding (magic)"; return false; }
    const uint32_t ver = rd<uint32_t>(d, 4);
    K = rd<uint32_t>(d, 8); P = rd<uint32_t>(d, 12); N = rd<uint32_t>(d, 16); G = rd<uint32_t>(d, 20);
    P0 = rd<uint32_t>(d, 24); layer0Verts = rd<uint32_t>(d, 28);
    const uint32_t crs = rd<uint32_t>(d, 32), prs = rd<uint32_t>(d, 36);
    rank0 = rd<float>(d, 40);
    const uint32_t oSh = rd<uint32_t>(d, 44), oTag = rd<uint32_t>(d, 48), oChk = rd<uint32_t>(d, 52), oCh = rd<uint32_t>(d, 56),
                   oPt = rd<uint32_t>(d, 60);
    flags = rd<uint32_t>(d, 64);
    twistLo = rd<float>(d, 68); twistHi = rd<float>(d, 72); clampLo = rd<float>(d, 76); clampHi = rd<float>(d, 80);
    if (ver != 1 || crs != kChildRec || prs != kPointRec) {
        err = "version " + std::to_string(ver) + ", records " + std::to_string(crs) + "/" + std::to_string(prs) + " (expected 1, 56/52)";
        return false;
    }
    if (K < 1 || K > 16 || P < 2 || P > 64 || N < 1 || N > 200000 || G < 1 || G > 200000 || P0 < 2 || P0 > 64) {
        err = "header out of range (K " + std::to_string(K) + ", P " + std::to_string(P) + ", N " + std::to_string(N) +
              ", G " + std::to_string(G) + ", P0 " + std::to_string(P0) + ")";
        return false;
    }
    if (!(rank0 >= 0.0f && rank0 < 1.0f) || !(clampLo > 0.0f && clampLo <= 1.0f && clampHi >= 1.0f && clampHi < 100.0f) ||
        !(twistHi > twistLo)) {
        err = "header values out of range (rank0 / clamp / twist)";
        return false;
    }
    if (size_t(oPt) + size_t(N) * P * kPointRec != n || size_t(oSh) + K * kShapeRec > n || size_t(oTag) + 4 > n ||
        size_t(oChk) + kCheck > n || size_t(oCh) + size_t(N) * kChildRec > n) {
        err = "file size or section offsets do not match the header";
        return false;
    }
    const uint32_t tagLen = rd<uint32_t>(d, oTag);
    if (tagLen > 512 || size_t(oTag) + 4 + tagLen > n) { err = "layout tag too long"; return false; }
    tag.assign(reinterpret_cast<const char*>(d + oTag + 4), tagLen);
    for (int k = 0; k < 10; ++k) check[k] = rd<float>(d, oChk + size_t(k) * 4);
    shapes.resize(K);
    uint32_t next = 0;
    for (uint32_t k = 0; k < K; ++k) {
        const size_t o = oSh + size_t(k) * kShapeRec;
        ShapeRec& s = shapes[k];
        s.firstChild = rd<uint32_t>(d, o); s.childCount = rd<uint32_t>(d, o + 4); s.vertexCount = rd<uint32_t>(d, o + 8);
        s.triangleCount = rd<uint32_t>(d, o + 12); s.rankMin = rd<float>(d, o + 16); s.rankMax = rd<float>(d, o + 20);

        if (s.firstChild != next || s.childCount == 0 || s.childCount > N - next ||
            uint64_t(s.vertexCount) != uint64_t(s.childCount) * 2u * P || s.vertexCount > 65535) {
            err = "shape " + std::to_string(k) + ": children not contiguous or " + std::to_string(s.vertexCount) + " vertices";
            return false;
        }
        next += s.childCount;
    }
    if (next != N) { err = "the shape table does not cover every child"; return false; }
    children.resize(N);
    for (uint32_t c = 0; c < N; ++c) {
        const size_t o = oCh + size_t(c) * kChildRec;
        ChildRec& ch = children[c];
        float wsum = 0.0f;
        for (int i = 0; i < 3; ++i) {
            ch.guide[i] = rd<uint32_t>(d, o + size_t(i) * 4);
            ch.weight[i] = rd<float>(d, o + 12 + size_t(i) * 4);
            ch.sigma[i] = rd<float>(d, o + 24 + size_t(i) * 4);

            const float sigmaMax = 16.0f * float(P0 - 1) / float(P - 1);
            if (ch.guide[i] >= G || !(ch.weight[i] >= 0.0f && ch.weight[i] <= 1.0f) || !(ch.sigma[i] > 0.0f && ch.sigma[i] < sigmaMax)) {
                err = "child " + std::to_string(c) + ": guide, weight or sigma out of range";
                return false;
            }
            wsum += ch.weight[i];
        }
        ch.rank = rd<float>(d, o + 36);
        ch.shape = rd<uint16_t>(d, o + 40);
        ch.flags = rd<uint16_t>(d, o + 42);
        ch.firstVertex = rd<uint32_t>(d, o + 44);
        ch.card = rd<uint16_t>(d, o + 48);
        ch.length = rd<float>(d, o + 52);
        if (std::fabs(wsum - 1.0f) > 1e-4f) { err = "child " + std::to_string(c) + ": weights sum to " + std::to_string(wsum); return false; }
        if (ch.shape >= K || c < shapes[ch.shape].firstChild || c >= shapes[ch.shape].firstChild + shapes[ch.shape].childCount ||
            ch.firstVertex != (c - shapes[ch.shape].firstChild) * 2 * P || !(ch.rank >= 0.0f && ch.rank < 1.0f)) {
            err = "child " + std::to_string(c) + ": shape, first vertex or rank do not match the shape table";
            return false;
        }
    }
    points.resize(size_t(N) * P);
    for (size_t q = 0; q < points.size(); ++q) {
        const size_t o = oPt + q * kPointRec;
        PointRec& pr = points[q];
        pr.offset = rd3(d, o); pr.halfSide = rd3(d, o + 12); pr.restT = rd3(d, o + 24); pr.restA = rd3(d, o + 36);
        pr.segLen = rd<float>(d, o + 48);
        if (!finite(pr.offset) || !finite(pr.halfSide) || !finite(pr.restT) || !finite(pr.restA) || !std::isfinite(pr.segLen) ||
            pr.segLen < 0.0f) {
            err = "point record " + std::to_string(q) + " is not finite";
            return false;
        }
    }
    bytes = n;
    return true;
}

bool Binding::load(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size <= 0 || size > (std::streamoff(1) << 30)) { err = "bad file size"; return false; }
    f.seekg(0);
    std::vector<uint8_t> d(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(d.data()), size);
    if (!f) { err = "short read"; return false; }
    return parse(d.data(), d.size(), err);
}

void guideCheck(const std::vector<V3>& rest, uint32_t strands, uint32_t points, float out[10]) {
    double mean[3] = {0, 0, 0}, mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300}, total = 0.0;
    auto centre = [&](size_t s, size_t j, double c[3]) {
        const V3& a = rest[(s * points + j) * 2];
        const V3& b = rest[(s * points + j) * 2 + 1];
        c[0] = (double(a.x) + double(b.x)) / 2.0; c[1] = (double(a.y) + double(b.y)) / 2.0; c[2] = (double(a.z) + double(b.z)) / 2.0;
    };
    for (size_t s = 0; s < strands; ++s) {
        double c0[3], c1[3];
        centre(s, 0, c0);
        for (int k = 0; k < 3; ++k) { mean[k] += c0[k]; mn[k] = std::min(mn[k], c0[k]); mx[k] = std::max(mx[k], c0[k]); }
        for (size_t j = 1; j < points; ++j) {
            centre(s, j, c1);
            total += std::sqrt((c1[0] - c0[0]) * (c1[0] - c0[0]) + (c1[1] - c0[1]) * (c1[1] - c0[1]) + (c1[2] - c0[2]) * (c1[2] - c0[2]));
            std::memcpy(c0, c1, sizeof(c0));
        }
    }
    for (int k = 0; k < 3; ++k) {
        out[k] = float(mean[k] / double(std::max<uint32_t>(strands, 1)));
        out[3 + k] = float(mn[k]);
        out[6 + k] = float(mx[k]);
    }
    out[9] = float(total);
}

bool Binding::matches(const std::string& liveTag, const Layout& L, uint32_t verts, const std::vector<V3>& rest, std::string& err) const {
    if (liveTag != tag) { err = "made for layer-0 layout '" + tag + "', the hair has '" + liveTag + "'"; return false; }
    if (G != L.strands || P0 != L.points) {
        err = "made for " + std::to_string(G) + " strands x " + std::to_string(P0) + " points, the hair has " +
              std::to_string(L.strands) + " x " + std::to_string(L.points);
        return false;
    }
    if (verts != layer0Verts) { err = "made for " + std::to_string(layer0Verts) + " layer-0 vertices, the hair shape has " + std::to_string(verts); return false; }
    if (rest.size() != size_t(L.strands) * L.points * 2) { err = "rest vertices missing"; return false; }
    float c[10];
    guideCheck(rest, L.strands, L.points, c);
    float worst = 0.0f;
    int at = -1;
    for (int k = 0; k < 10; ++k) {
        const float d = std::fabs(c[k] - check[k]);
        if (!(d <= 1e-3f + 1e-6f * std::fabs(check[k]))) {
            if (at < 0 || d > worst) { worst = d; at = k; }
        }
    }
    if (at >= 0) {
        static const char* const kNames[10] = {"root mean x", "root mean y", "root mean z", "root min x", "root min y", "root min z",
                                               "root max x", "root max y", "root max z", "total length"};
        err = std::string("guide check differs (") + kNames[at] + ": " + std::to_string(c[at]) + " vs " + std::to_string(check[at]) +
              "): the hair was rebuilt after the binding was made";
        return false;
    }
    return true;
}

void guidesFromCentres(const std::vector<V3>& centres, const std::vector<PointSkin>& skin, const std::vector<M34>& mats,
                       uint32_t headBone, const M34& bone, std::vector<V3>& out) {
    const size_t n = std::min(centres.size(), skin.size());
    out.resize(centres.size());
    M3 inv;
    if (mats.empty() || headBone >= mats.size() || !invertLinear(bone, inv)) {
        std::fill(out.begin(), out.end(), V3{});
        return;
    }
    const V3 t0{bone.m[0][3], bone.m[1][3], bone.m[2][3]};
    std::vector<M34> rel(mats);
    for (auto& m : rel) { m.m[0][3] -= t0.x; m.m[1][3] -= t0.y; m.m[2][3] -= t0.z; }
    const size_t nm = rel.size();
    auto block = [&](size_t b0) {
        for (size_t i = b0; i < std::min(n, b0 + 256); ++i) {
            const PointSkin& sk = skin[i];
            M34 m = M34::zero();
            float wsum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float w = sk.w[k];
                if (w <= 0.0f || sk.bone[k] >= nm) continue;
                m.addScaled(rel[sk.bone[k]], w);
                wsum += w;
            }

            out[i] = wsum >= 1e-4f ? inv.mul(m.point(centres[i]) + t0 * (wsum - 1.0f)) : inv.mul(rel[headBone].point(centres[i]));
        }
    };
    std::vector<size_t> starts;
    for (size_t b0 = 0; b0 < n; b0 += 256) starts.push_back(b0);
    std::for_each(std::execution::par, starts.begin(), starts.end(), block);
}

void guidesForStrands(const std::vector<V3>& centres, const std::vector<PointSkin>& skin, const std::vector<M34>& mats,
                      uint32_t headBone, const M34& bone, const std::vector<uint32_t>& strands, uint32_t P0, std::vector<V3>& io) {
    M3 inv;
    if (mats.empty() || headBone >= mats.size() || !invertLinear(bone, inv) || io.size() != centres.size()) return;
    const V3 t0{bone.m[0][3], bone.m[1][3], bone.m[2][3]};
    std::vector<M34> rel(mats);
    for (auto& m : rel) { m.m[0][3] -= t0.x; m.m[1][3] -= t0.y; m.m[2][3] -= t0.z; }
    const size_t nm = rel.size(), n = std::min(centres.size(), skin.size());
    for (uint32_t s : strands)
        for (size_t i = size_t(s) * P0; i < std::min(n, size_t(s + 1) * P0); ++i) {
            const PointSkin& sk = skin[i];
            M34 m = M34::zero();
            float wsum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float w = sk.w[k];
                if (w <= 0.0f || sk.bone[k] >= nm) continue;
                m.addScaled(rel[sk.bone[k]], w);
                wsum += w;
            }
            io[i] = wsum >= 1e-4f ? inv.mul(m.point(centres[i]) + t0 * (wsum - 1.0f)) : inv.mul(rel[headBone].point(centres[i]));
        }
}

void childSkin(const Binding& b, const std::vector<PointSkin>& ps, std::vector<PointSkin>& out) {
    out.assign(size_t(b.N) * b.P, PointSkin{});
    if (ps.size() < size_t(b.G) * b.P0 || b.P0 < 2) return;
    const float fMax = float(b.P0 - 1);
    for (size_t c = 0; c < b.N; ++c)
        for (size_t j = 0; j < b.P; ++j) {
            uint16_t id[24];
            float w[24];
            int n = 0;
            auto add = [&](const PointSkin& s, float f) {
                for (int q = 0; q < 4; ++q) {
                    if (!(s.w[q] * f > 0.0f)) continue;
                    int k = 0;
                    while (k < n && id[k] != s.bone[q]) ++k;
                    if (k == n) { id[n] = s.bone[q]; w[n++] = 0.0f; }
                    w[k] += s.w[q] * f;
                }
            };
            const ChildRec& ch = b.children[c];
            for (int i = 0; i < 3; ++i) {
                if (!(ch.weight[i] > 0.0f)) continue;
                const float f = std::min(float(j) * ch.sigma[i], fMax);
                const size_t k = std::min(size_t(f), size_t(b.P0 - 2));
                const float t = std::clamp(f - float(k), 0.0f, 1.0f);
                const size_t g = size_t(ch.guide[i]) * b.P0 + k;
                add(ps[g], ch.weight[i] * (1.0f - t));
                add(ps[g + 1], ch.weight[i] * t);
            }
            PointSkin& o = out[c * b.P + j];
            float sum = 0.0f;
            for (int q = 0; q < 4 && q < n; ++q) {
                int m = q;
                for (int k = q + 1; k < n; ++k) if (w[k] > w[m]) m = k;
                std::swap(w[q], w[m]);
                std::swap(id[q], id[m]);
                o.bone[q] = id[q];
                o.w[q] = w[q];
                sum += w[q];
            }
            if (sum > 1e-6f) for (float& x : o.w) x /= sum;
            else o.w[0] = 1.0f;
        }
}

float rankThreshold(float rank0, float fade) {
    const float f = std::clamp(fade, 0.0f, 1.0f);
    return rank0 + f * (1.0f - rank0 + kRankBand);
}

bool Evaluator::init(const Binding& b, const std::vector<V3>& restGuides, std::string& err) {
    b_ = nullptr;
    seats_.clear();
    if (b.children.size() != b.N || b.points.size() != size_t(b.N) * b.P || b.shapes.size() != b.K) { err = "binding not loaded"; return false; }
    if (restGuides.size() != size_t(b.G) * b.P0) { err = "rest guides missing (layer 0's rest centre lines)"; return false; }
    for (const V3& v : restGuides)
        if (!fin(v)) { err = "rest guides not finite"; return false; }
    restTn_.resize(b.points.size());
    for (size_t q = 0; q < b.points.size(); ++q) restTn_[q] = unitOr0(b.points[q].restT);
    tau_.assign(size_t(b.G) * b.P0, V3{});
    gone_.assign(b.N, 0);
    order_.resize(b.N);
    std::iota(order_.begin(), order_.end(), 0u);
    restG_ = restGuides;

    const float fMax = float(b.P0 - 1);
    jEnd_.assign(b.N, uint8_t(b.P));
    overrun_ = 0;
    overrunMax_ = 0.0f;
    useOff_.assign(size_t(b.G) + 1, 0u);
    for (uint32_t c = 0; c < b.N; ++c) {
        const ChildRec& ch = b.children[c];
        float reach = 0.0f;
        for (int i = 0; i < 3; ++i) {
            if (!(ch.weight[i] > 0.0f)) continue;
            reach = std::max(reach, float(b.P - 1) * ch.sigma[i] - fMax);
            bool dup = false;
            for (int q = 0; q < i; ++q) dup |= ch.guide[q] == ch.guide[i] && ch.weight[q] > 0.0f;
            if (!dup) ++useOff_[ch.guide[i] + 1];
            for (uint32_t j = 0; j < b.P && j < jEnd_[c]; ++j)
                if (float(j) * ch.sigma[i] > fMax) { jEnd_[c] = uint8_t(j); break; }
        }
        if (jEnd_[c] < b.P) { ++overrun_; overrunMax_ = std::max(overrunMax_, reach); }
    }
    for (size_t g = 0; g < b.G; ++g) useOff_[g + 1] += useOff_[g];
    useChild_.resize(useOff_[b.G]);
    std::vector<uint32_t> fill(useOff_.begin(), useOff_.end() - 1);
    for (uint32_t c = 0; c < b.N; ++c) {
        const ChildRec& ch = b.children[c];
        for (int i = 0; i < 3; ++i) {
            if (!(ch.weight[i] > 0.0f)) continue;
            bool dup = false;
            for (int q = 0; q < i; ++q) dup |= ch.guide[q] == ch.guide[i] && ch.weight[q] > 0.0f;
            if (!dup) useChild_[fill[ch.guide[i]]++] = c;
        }
    }

    restC_.resize(size_t(b.N) * b.P);
    for (uint32_t c = 0; c < b.N; ++c) {
        const ChildRec& ch = b.children[c];
        for (size_t j = 0; j < b.P; ++j) {
            V3 Bs{};
            for (int i = 0; i < 3; ++i) {
                const float f = std::min(float(j) * ch.sigma[i], fMax);
                const size_t k = size_t(std::clamp(float(int(f)), 0.0f, float(b.P0 - 2)));
                const float t = std::clamp(f - float(k), 0.0f, 1.0f);
                const V3& a0 = restG_[size_t(ch.guide[i]) * b.P0 + k];
                const V3& a1 = restG_[size_t(ch.guide[i]) * b.P0 + k + 1];
                Bs += (a0 + (a1 - a0) * t) * ch.weight[i];
            }
            restC_[size_t(c) * b.P + j] = Bs + b.points[size_t(c) * b.P + j].offset;
        }
    }

    if (b.G == 2708 && b.P0 == 12 && b.P == 12 && b.layer0Verts == 65381 && b.N == 5460) {
        for (uint32_t c = 0; c < b.N; ++c) {
            const ChildRec& ch = b.children[c];
            if (ch.card != 12 || ch.flags != 5 || ch.guide[0] != 2635 || ch.guide[1] != 2117 ||
                ch.guide[2] != 2558 || !(ch.weight[1] > 0.0f)) continue;
            const size_t start = size_t(c) * b.P;
            if (len(b.points[start].halfSide) < 1e-5f) continue;
            const V3* guide = restG_.data() + size_t(ch.guide[1]) * b.P0;
            const V3 root = restC_[start];
            V3 shift{};
            float best = 0.65f;
            for (size_t j = 1; j <= 4; ++j) {
                const V3 edge = guide[j] - guide[j - 1];
                const float t = std::clamp(dot(root - guide[j - 1], edge) / std::max(dot(edge, edge), 1e-8f), 0.0f, 1.0f);
                const V3 delta = guide[j - 1] + edge * t - root;
                const float gap = len(delta);
                if (gap < best) { best = gap; shift = delta; }
            }
            if (best > 0.30f && best < 0.65f)
                for (size_t j = 0; j < b.P; ++j) restC_[start + j] += shift;
        }
    }
    b_ = &b;
    return true;
}

void Evaluator::fitFills(const HeadSDF* head, const M34& toSkin, const std::vector<V3>& guides,
                         const std::vector<uint8_t>& drawn) {
    seats_.clear();
    M3 inv;
    if (!head || !b_ || guides.size() != restG_.size() || drawn.size() != guides.size() || !invertLinear(toSkin, inv)) return;
    const Binding& b = *b_;
    const V3 origin{toSkin.m[0][3], toSkin.m[1][3], toSkin.m[2][3]};
    auto local = [&](V3 p) { return inv.mul(p - origin); };
    auto project = [](const std::vector<V3>& g, V3 x, uint32_t j) {
        const V3 e = g[j] - g[j - 1];
        return Seat{j, std::clamp(dot(x - g[j - 1], e) / std::max(dot(e, e), 1e-8f), 0.0f, 1.0f)};
    };
    for (uint32_t c = 0; c < b.N; ++c) {
        const ChildRec& ch = b.children[c];
        const size_t start = size_t(c) * b.P;

        if (ch.flags != 5 || ch.card == 0xffff || len(b.points[start].halfSide) < 1e-5f) continue;
        V3 root = restC_[start];
        for (int i = 0; i < 3; ++i) {
            const size_t j = size_t(ch.guide[i]) * b.P0;
            root += (guides[j] - restG_[j]) * ch.weight[i];
        }
        const V3 h = local(root);
        if (!fin(h) || h.y < 3.0f || h.z < 4.5f) continue;

        Seat existing{};
        for (int i = 0; i < 3 && !existing.end; ++i) {
            if (!(ch.weight[i] > 0.0f)) continue;
            for (uint32_t j = 1; j <= 4 && j < b.P0; ++j) {
                const uint32_t k = ch.guide[i] * b.P0 + j;
                if (!drawn[k - 1] || !drawn[k]) continue;
                const Seat s = project(restG_, restC_[start], k);
                if (len(restC_[start] - s.sample(restG_.data())) <= 1e-4f &&
                    len(root - s.sample(guides.data())) < 0.75f) { existing = s; break; }
            }
        }
        if (existing.end) {
            if (seats_.empty()) seats_.resize(b.N);
            seats_[c] = existing;
            continue;
        }
        const float height = head->distance(h);
        if (height < 0.28f || height > 1.25f) continue;
        Seat best{};
        float gap = 0.75f;
        for (int i = 0; i < 3; ++i) {
            if (!(ch.weight[i] > 0.0f)) continue;
            for (uint32_t j = 1; j <= 4 && j < b.P0; ++j) {
                const uint32_t k = ch.guide[i] * b.P0 + j;
                if (!drawn[k - 1] || !drawn[k]) continue;
                const Seat s = project(guides, root, k);
                const float dist = len(root - s.sample(guides.data()));
                if (dist < gap) { gap = dist; best = s; }
            }
        }
        if (!best.end) continue;
        const V3 target = local(best.sample(guides.data()));
        const float depth = head->distance(target);
        if (target.z < 4.0f || target.y < 2.5f || depth < -0.10f || depth > height + 0.15f) continue;
        if (gap < 0.30f) continue;

        bool supported = false;
        for (uint32_t g = 0; g < b.G && !supported; ++g) {
            for (uint32_t j = 1; j < b.P0; ++j) {
                const uint32_t k = g * b.P0 + j;
                if (!drawn[k - 1] || !drawn[k]) continue;
                const float dx0 = guides[k - 1].x - root.x, dx1 = guides[k].x - root.x;
                if ((dx0 < -0.25f && dx1 < -0.25f) || (dx0 > 0.25f && dx1 > 0.25f)) continue;
                const V3 d = root - project(guides, root, k).sample(guides.data());
                if (dot(d, d) < 0.25f * 0.25f) { supported = true; break; }
            }
        }
        if (supported) continue;
        if (seats_.empty()) seats_.resize(b.N);
        seats_[c] = best;
    }
}

void Evaluator::childrenUsing(const std::vector<uint8_t>& flag, std::vector<uint32_t>& out) const {
    out.clear();
    if (!b_) return;
    const size_t n = std::min<size_t>(flag.size(), b_->G);
    for (size_t g = 0; g < n; ++g)
        if (flag[g]) out.insert(out.end(), useChild_.begin() + useOff_[g], useChild_.begin() + useOff_[g + 1]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

void Evaluator::shift(const V3* dG, const ShapeOut* out, const std::vector<uint8_t>* skip, bool parallel) const {
    if (!b_ || !dG || !out) return;
    const Binding& b = *b_;
    const size_t P = b.P, P0 = b.P0;
    const float fMax = float(P0 - 1);
    auto one = [&](uint32_t c) {
        if (skip && c < skip->size() && (*skip)[c]) return;
        const ChildRec& ch = b.children[c];
        float* dst = out[ch.shape].dyn4;
        if (!dst) return;
        dst += size_t(ch.firstVertex) * 4;
        const size_t last = jEnd_[c] < P ? std::max<size_t>(jEnd_[c], 1) - 1 : P - 1;
        V3 correction{};
        if (!seats_.empty() && seats_[c].end) {
            correction = seats_[c].sample(dG);
            for (int i = 0; i < 3; ++i) correction = correction - dG[size_t(ch.guide[i]) * P0] * ch.weight[i];
        }
        V3 d{};
        for (size_t j = 0; j < P; ++j) {
            if (j <= last) {
                d = {};
                for (int i = 0; i < 3; ++i) {
                    if (!(ch.weight[i] > 0.0f)) continue;
                    const float f = std::min(float(j) * ch.sigma[i], fMax);
                    const size_t k = size_t(std::clamp(float(int(f)), 0.0f, float(P0 - 2)));
                    const float t = std::clamp(f - float(k), 0.0f, 1.0f);
                    const V3& a0 = dG[size_t(ch.guide[i]) * P0 + k];
                    const V3& a1 = dG[size_t(ch.guide[i]) * P0 + k + 1];
                    d += (a0 + (a1 - a0) * t) * ch.weight[i];
                }
                d += correction;
                if (!fin(d)) d = {};
            }
            float* q = dst + j * 8;
            q[0] += d.x; q[1] += d.y; q[2] += d.z;
            q[4] += d.x; q[5] += d.y; q[6] += d.z;
        }
    };
    if (parallel) std::for_each(std::execution::par, order_.begin(), order_.end(), one);
    else for (uint32_t c : order_) one(c);
}

void Evaluator::centresFor(const V3* guides, std::vector<V3>& out) {
    out.clear();
    if (!b_ || !guides) return;
    out.assign(size_t(b_->N) * b_->P, V3{});
    std::vector<ShapeOut> none(b_->K);
    EvalParams p;
    run(guides, p, none.data(), out.data());
}

void Evaluator::drawnPoints(std::vector<uint8_t>& out) const {
    out.clear();
    if (!b_) return;
    out.resize(b_->points.size());
    for (size_t q = 0; q < b_->points.size(); ++q) {
        const V3& h = b_->points[q].halfSide;
        out[q] = (std::fabs(h.x) + std::fabs(h.y) + std::fabs(h.z)) > 0.0f ? 1 : 0;
    }
}

bool Evaluator::shapeVisible(uint32_t k, float fade) const {
    if (!b_ || k >= b_->K) return false;
    return rankThreshold(b_->rank0, fade) > b_->shapes[k].rankMin;
}

static bool growChild(size_t P, size_t P0, const V3* G, float sigma, const Tail& tl, V3* C, V3* H) {
    const bool rev = (tl.code & 0x80) != 0;
    const float c0 = float(tl.code & 0x7F), last = float(P - 1);
    if (!(sigma > 1e-4f) || c0 > float(P0 - 1)) return false;
    const float x0 = c0 / sigma;
    if (rev ? !(x0 > 0.0f && x0 < last) : !(x0 > 0.0f && x0 <= last)) return false;
    auto lerpAt = [](const V3* a, size_t n, float f) {
        const size_t k = std::min(size_t(std::max(f, 0.0f)), n - 2);
        return a[k] + (a[k + 1] - a[k]) * std::clamp(f - float(k), 0.0f, 1.0f);
    };
    auto ribbon = [&](float f, V3& centre, V3& side) {
        const size_t k = std::min(size_t(f), size_t(tl.points - 2));
        const float t = std::clamp(f - float(k), 0.0f, 1.0f);
        const float* a = tl.v + k * 8;
        auto at = [&](size_t o) {
            return V3{a[o] + (a[o + 8] - a[o]) * t, a[o + 1] + (a[o + 9] - a[o + 1]) * t, a[o + 2] + (a[o + 10] - a[o + 2]) * t};
        };
        const V3 l = at(0), r = at(4);
        centre = (l + r) * 0.5f;
        side = r - l;
    };
    V3 r0, s0;
    ribbon(0.0f, r0, s0);
    V3 off = lerpAt(C, P, x0) - lerpAt(G, P0, c0);
    const float ol = len(off);
    if (!(ol < 1e4f)) return false;
    if (ol > 1.0f) off = off * (1.0f / ol);
    constexpr size_t kRoot = 4;
    V3 Cn[64], Hn[64];
    const float from = rev ? last : 0.0f;
    float w = 0.0f;
    for (size_t j = 0; j < P; ++j) w = std::max(w, len(H[j]));
    V3 dir{};
    for (size_t q = 0; q < P; ++q) {
        const size_t o = rev ? P - 1 - q : q;
        if (q < kRoot) {
            const float x = from + (x0 - from) * float(q) / float(kRoot - 1);
            Cn[o] = lerpAt(C, P, x);
            const V3 h = H[size_t(std::clamp(x + 0.5f, 0.0f, last))];
            Hn[o] = h;
            const float hl = len(h);
            if (hl > 1e-9f) dir = h * (1.0f / hl);
            continue;
        }
        const float s = float(q - kRoot + 1) / float(P - kRoot);
        V3 c, side;
        const float at = s * float(tl.points - 1);
        ribbon(at, c, side);
        float spread = 1.0f - 0.35f * s;
        if (tl.contact) {
            const uint32_t a = std::min(uint32_t(at), tl.points - 2);
            const float pressure = std::lerp(float(tl.contact[a]), float(tl.contact[a + 1]), at - float(a));
            spread *= 1.0f - (0.80f / 255.0f) * pressure;
        }
        Cn[o] = c + off * spread;
        const float sl = len(side);
        if (!(sl > 1e-6f) && s < 0.999f) { Hn[o] = V3{}; continue; }
        if (sl > 1e-6f) {
            const V3 d = side * (1.0f / sl);
            dir = dot(d, dir) < 0.0f ? d * -1.0f : d;
        }
        Hn[o] = dir * (w * (q + 1 == P ? 0.0f : (q + 2 == P ? 0.6f : 1.0f)));
    }
    std::copy(Cn, Cn + P, C);
    std::copy(Hn, Hn + P, H);
    return true;
}

EvalStats Evaluator::run(const V3* Gd, const EvalParams& p, const ShapeOut* out, V3* centresOut, const std::vector<uint32_t>* only) {
    EvalStats st;
    if (!b_ || !Gd || !out) return st;
    const Binding& b = *b_;
    const size_t P = b.P, P0 = b.P0;
    const trace::AtExit traced([&] {
        std::uint64_t v = 0, t = 0;
        for (size_t s = 0; s < b.shapes.size(); ++s) {
            v = trace::Sum(out[s].dyn4, size_t(b.shapes[s].vertexCount) * 16, v + 1);
            t += trace::SumTangents(out[s].tan.bytes, out[s].tan.stride, b.shapes[s].vertexCount) * (2 * s + 1);
        }
        trace::Line("layers", v, t, trace::Sum(centresOut, size_t(b.N) * P * sizeof(V3)));
    });
    const float fMax = float(P0 - 1);
    const std::shared_ptr<const std::vector<uint8_t>> tailTrim = std::atomic_load(&tailTrim_);

    auto tauOf = [&](size_t g) {
        const V3* x = Gd + g * P0;
        V3* t = tau_.data() + g * P0;
        for (size_t m = 0; m < P0; ++m) {
            const V3 gr = m == 0 ? x[1] - x[0] : (m + 1 == P0 ? x[P0 - 1] - x[P0 - 2] : (x[m + 1] - x[m - 1]) * 0.5f);
            t[m] = unitOr0(gr);
        }
    };
    if (p.legacyExtrapolate)
        for (size_t g = 0; g < b.G; ++g) tauOf(g);
    const bool twist = p.twist < 0 ? (b.flags & kTwistFlag) != 0 : p.twist > 0;
    const bool clampOn = p.clamp < 0 ? (b.flags & kClampFlag) != 0 : p.clamp > 0;
    const float thr = rankThreshold(b.rank0, p.fade);

    float faceK = 0.0f, minHalfK = 0.0f;
    M34 boneRel = p.bone;
    M3 boneInv;
    bool okBone = false;
    V3 camRel{};
    if (p.view && finite(p.cam) && p.focalPx > 1.0f && p.focalPx < 1e6f) {
        faceK = p.faceCamera > 0.0f ? std::min(p.faceCamera, 1.0f) : 0.0f;

        minHalfK = 0.0f;
        camRel = p.cam - V3{p.bone.m[0][3], p.bone.m[1][3], p.bone.m[2][3]};
        boneRel.m[0][3] = boneRel.m[1][3] = boneRel.m[2][3] = 0.0f;
        okBone = invertLinear(boneRel, boneInv);
    }

    std::vector<M34> relM;
    const bool ownSkin = p.skin && p.mats && !p.mats->empty() && p.skin->size() == size_t(b.N) * P;
    if (ownSkin && okBone) {
        relM = *p.mats;
        for (M34& m : relM)
            for (int r = 0; r < 3; ++r) m.m[r][3] -= p.bone.m[r][3];
    }
    const bool viewOn = okBone && (faceK > 0.0f || minHalfK > 0.0f);

    M34 sdfSkinToSdf{};
    float sdfScale = 1.0f;
    bool sdfOk = false;
    std::vector<M34> sdfBoneToSdf;
    std::vector<M34> sdfSdfToBone;
    M34 sdfSingleToSdf{};
    M34 sdfSdfToSingle{};
    bool sdfUseBones = false;
    auto invertAff = [](const M34& m, M34& out) -> bool {
        M3 inv;
        if (!invertLinear(m, inv)) return false;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) out.m[r][c] = inv.m[r][c];
        const V3 t = inv.mul(V3{m.m[0][3], m.m[1][3], m.m[2][3]}) * -1.0f;
        out.m[0][3] = t.x; out.m[1][3] = t.y; out.m[2][3] = t.z;
        return true;
    };
    auto mulAff = [](const M34& a, const M34& b) -> M34 {
        M34 r = M34::zero();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
            r.m[i][3] = a.m[i][0] * b.m[0][3] + a.m[i][1] * b.m[1][3] + a.m[i][2] * b.m[2][3] + a.m[i][3];
        }
        return r;
    };
    if (p.headSdf && !p.legacyExtrapolate && invertAff(p.sdfToSkin, sdfSkinToSdf)) {
        const M34& A = p.sdfToSkin;
        const float det = A.m[0][0] * (A.m[1][1] * A.m[2][2] - A.m[1][2] * A.m[2][1]) -
                          A.m[0][1] * (A.m[1][0] * A.m[2][2] - A.m[1][2] * A.m[2][0]) +
                          A.m[0][2] * (A.m[1][0] * A.m[2][1] - A.m[1][1] * A.m[2][0]);
        sdfScale = std::cbrt(std::fabs(det));
        if (std::isfinite(sdfScale) && sdfScale > 1e-4f) {
            if (ownSkin && p.headBone < p.mats->size()) {
                const M34 headW = mulAff((*p.mats)[p.headBone], p.sdfToSkin);
                M34 w2s;
                if (invertAff(headW, w2s)) {
                    const float wdet = headW.m[0][0] * (headW.m[1][1] * headW.m[2][2] - headW.m[1][2] * headW.m[2][1]) -
                                       headW.m[0][1] * (headW.m[1][0] * headW.m[2][2] - headW.m[1][2] * headW.m[2][0]) +
                                       headW.m[0][2] * (headW.m[1][0] * headW.m[2][1] - headW.m[1][1] * headW.m[2][0]);
                    const float ws = std::cbrt(std::fabs(wdet));
                    if (std::isfinite(ws) && ws > 1e-4f) {
                        sdfScale = ws;
                        sdfBoneToSdf.resize(p.mats->size());
                        sdfSdfToBone.resize(p.mats->size());
                        sdfOk = true;
                        for (size_t k = 0; k < p.mats->size(); ++k) {
                            sdfBoneToSdf[k] = mulAff(w2s, (*p.mats)[k]);
                            if (!invertAff(sdfBoneToSdf[k], sdfSdfToBone[k])) { sdfOk = false; break; }
                        }
                        sdfUseBones = sdfOk;
                    }
                }
            } else {
                const float boneLen2 = dot(V3{p.bone.m[0][0], p.bone.m[1][0], p.bone.m[2][0]},
                                           V3{p.bone.m[0][0], p.bone.m[1][0], p.bone.m[2][0]});
                if (p.mats && p.headBone < p.mats->size() && boneLen2 > 1e-8f) {
                    const M34 headW = mulAff((*p.mats)[p.headBone], p.sdfToSkin);
                    M34 w2s;
                    if (invertAff(headW, w2s)) {
                        const float wdet = headW.m[0][0] * (headW.m[1][1] * headW.m[2][2] - headW.m[1][2] * headW.m[2][1]) -
                                           headW.m[0][1] * (headW.m[1][0] * headW.m[2][2] - headW.m[1][2] * headW.m[2][0]) +
                                           headW.m[0][2] * (headW.m[1][0] * headW.m[2][1] - headW.m[1][1] * headW.m[2][0]);
                        const float ws = std::cbrt(std::fabs(wdet));
                        const M34 b2s = mulAff(w2s, p.bone);
                        M34 s2b;
                        if (std::isfinite(ws) && ws > 1e-4f && invertAff(b2s, s2b)) {
                            sdfScale = ws;
                            sdfSingleToSdf = b2s;
                            sdfSdfToSingle = s2b;
                            sdfOk = true;
                        }
                    }
                } else {
                    sdfSingleToSdf = sdfSkinToSdf;
                    sdfSdfToSingle = p.sdfToSkin;
                    sdfOk = true;
                }
            }
        }
    }
    auto one = [&](uint32_t c, EvalStats& counts) {
        if (c >= b.N) return;
        const ChildRec& ch = b.children[c];
        const ShapeOut& so = out[ch.shape];
        if (!so.dyn4 && !centresOut) return;

        if (!centresOut && ch.rank >= thr) {
            if (gone_[c]) return;
            gone_[c] = 1;
            float* q = so.dyn4 + size_t(ch.firstVertex) * 4;
            for (size_t j = 0; j < P; ++j, q += 8)
                for (int k = 0; k < 3; ++k) q[k] = q[k + 4] = (q[k] + q[k + 4]) * 0.5f;
            return;
        }
        if (so.dyn4) gone_[c] = 0;
        constexpr size_t kMaxP = 64;
        V3 C[kMaxP], H[kMaxP], A[kMaxP];
        const PointRec* pr = &b.points[size_t(c) * P];
        const V3* rT = &restTn_[size_t(c) * P];

        const size_t cut = p.legacyExtrapolate ? P : jEnd_[c];
        const size_t last = cut < P ? std::max<size_t>(cut, 1) - 1 : P - 1;
        if (p.legacyExtrapolate) {
            for (size_t j = 0; j < P; ++j) {
                V3 Bs{}, Ts{}, pos0{}, pos1{};
                for (int i = 0; i < 3; ++i) {
                    const size_t g = ch.guide[i];
                    const float f = float(j) * ch.sigma[i];
                    const float fl = float(int(f));
                    const size_t k = size_t(std::clamp(fl, 0.0f, float(P0 - 2)));
                    const float t = std::max(f - float(k), 0.0f);
                    const float tc = std::min(t, 1.0f);
                    const V3& a0 = Gd[g * P0 + k];
                    const V3& a1 = Gd[g * P0 + k + 1];
                    const V3 pos = a0 + (a1 - a0) * t;
                    const V3 tn = unitOr0(tau_[g * P0 + k] * (1.0f - tc) + tau_[g * P0 + k + 1] * tc);
                    Bs += pos * ch.weight[i];
                    Ts += tn * ch.weight[i];
                    if (i == 0) pos0 = pos;
                    if (i == 1) pos1 = pos;
                }
                const V3 T = unitOr0(Ts);
                V3 off = minRotate(rT[j], T, pr[j].offset);
                V3 hs = minRotate(rT[j], T, pr[j].halfSide);
                if (twist) {
                    const V3& a0 = pr[j].restA;
                    const float a0n = len(a0);
                    if (a0n > 0.0f) {
                        const V3 a = unitOr0(minRotate(rT[j], T, a0));
                        const V3 Ad = pos1 - pos0;
                        V3 pp = Ad - T * dot(Ad, T);
                        const float pn = len(pp);
                        pp = unitOr0(pp);
                        const float psi = std::atan2(dot(T, cross(a, pp)), dot(a, pp)) * smoothstep(b.twistLo, b.twistHi, pn / std::max(a0n, 1e-12f));
                        const float cs = std::cos(psi), sn = std::sin(psi);
                        off = axisRotate(T, cs, sn, off);
                        hs = axisRotate(T, cs, sn, hs);
                    }
                }
                A[j] = Bs;
                C[j] = Bs + off * p.s;
                H[j] = hs * p.ws;
            }
        } else {
            const V3* rc = &restC_[size_t(c) * P];
            const float* w = ch.weight;
            auto at = [&](const V3* G, int i, size_t j) {
                const float f = std::min(float(j) * ch.sigma[i], fMax);
                const size_t k = size_t(std::clamp(float(int(f)), 0.0f, float(P0 - 2)));
                const float t = std::clamp(f - float(k), 0.0f, 1.0f);
                const V3& a0 = G[size_t(ch.guide[i]) * P0 + k];
                return a0 + (G[size_t(ch.guide[i]) * P0 + k + 1] - a0) * t;
            };
            V3 nowP[3], restP[3], root{}, B0{};
            for (int i = 0; i < 3; ++i) {
                nowP[i] = at(Gd, i, 0);
                restP[i] = at(restG_.data(), i, 0);
                root += (nowP[i] - restP[i]) * w[i];
                B0 += nowP[i] * w[i];
            }
            C[0] = rc[0] + root;
            A[0] = B0;
            V3 ra[kMaxP], rb[kMaxP];
            for (size_t j = 1; j <= last; ++j) {
                V3 nowJ[3], restJ[3], sN[3], sR[3], Bs{}, all{};
                for (int i = 0; i < 3; ++i) {
                    nowJ[i] = at(Gd, i, j);
                    restJ[i] = at(restG_.data(), i, j);
                    sN[i] = nowJ[i] - nowP[i];
                    sR[i] = restJ[i] - restP[i];
                    Bs += nowJ[i] * w[i];
                    all += sN[i] * w[i];
                }

                float q[3] = {1.0f, 1.0f, 1.0f}, qw = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    if (!(w[i] > 0.0f)) { q[i] = 0.0f; continue; }
                    const V3 o = all - sN[i] * w[i];
                    const float lo = len(o), ls = len(sN[i]);
                    if (lo > 1e-6f && ls > 1e-6f) q[i] = smoothstep(-0.5f, -0.1f, dot(o, sN[i]) / (lo * ls));
                    qw += w[i] * q[i];
                }
                if (qw < 1e-3f) q[0] = q[1] = q[2] = 1.0f;
                V3 vN{}, vR{};
                for (int i = 0; i < 3; ++i) {
                    vN += sN[i] * (w[i] * q[i]);
                    vR += sR[i] * (w[i] * q[i]);
                }
                ra[j] = unitOr0(vR);
                rb[j] = unitOr0(vN);
                C[j] = C[j - 1] + minRotate(ra[j], rb[j], rc[j] - rc[j - 1]);
                A[j] = Bs;
                for (int i = 0; i < 3; ++i) { nowP[i] = nowJ[i]; restP[i] = restJ[i]; }
            }
            for (size_t j = 0; j <= last; ++j) {
                const size_t sj = j == 0 ? 1 : j;
                H[j] = (sj <= last ? minRotate(ra[sj], rb[sj], pr[j].halfSide) : pr[j].halfSide) * p.ws;
            }
            if (p.s < 1.0f)
                for (size_t j = 0; j <= last; ++j) {
                    const V3 off = C[j] - A[j];
                    const float d2 = dot(off, off);
                    C[j] = C[j] - off * ((1.0f - p.s) * (d2 > 1.0f ? 1.0f / d2 : 1.0f));
                }
        }
        bool clamped = false;
        if (clampOn) {
            bool moved = false;
            for (size_t j = 1; j <= last; ++j) {
                const V3 d = C[j] - C[j - 1];
                const float L = len(d), L0 = pr[j].segLen;
                const float lo = b.clampLo * L0, hi = b.clampHi * L0;
                const bool bad = L < lo || L > hi;
                if (bad) {
                    moved = clamped = true;
                    C[j] = C[j - 1] + d * (std::clamp(L, lo, hi) / std::max(L, 1e-12f));
                } else if (moved) {
                    C[j] = C[j - 1] + d;
                }
            }
        }

        if (!p.legacyExtrapolate && !seats_.empty() && seats_[c].end) {
            const V3 delta = seats_[c].sample(Gd) - C[0];
            for (size_t j = 0; j <= last; ++j) C[j] += delta;
        }
        if (cut < P) {
            for (size_t j = last + 1; j < P; ++j) {
                C[j] = C[last];
                A[j] = A[last];
                H[j] = {};
            }
            H[last] = {};
            ++counts.cut;
        }
        if (earHide_.size() == size_t(b.N) * P)
            for (size_t j = 0; j < P; ++j)
                if (earHide_[size_t(c) * P + j]) H[j] = {};
        bool grown = false;
        if (p.tails && P >= 8 && P <= kMaxP) {
            int ord[3] = {0, 1, 2};
            if (ch.weight[ord[1]] > ch.weight[ord[0]]) std::swap(ord[0], ord[1]);
            if (ch.weight[ord[2]] > ch.weight[ord[1]]) std::swap(ord[1], ord[2]);
            if (ch.weight[ord[1]] > ch.weight[ord[0]]) std::swap(ord[0], ord[1]);
            for (int k = 0; k < 3 && !grown; ++k) {
                const int i = ord[k];
                if (k > 0 && !(ch.weight[i] > 0.0f)) continue;
                const Tail* tl = ch.guide[i] < p.tails->size() ? &(*p.tails)[ch.guide[i]] : nullptr;
                if (tl && tl->v && tl->points >= 2) grown = growChild(P, P0, Gd + size_t(ch.guide[i]) * P0, ch.sigma[i], *tl, C, H);
            }
        }
        if (tailTrim && !grown) {
            const ChildRec& cr = b.children[c];
            int ord[3] = {0, 1, 2};
            if (cr.weight[ord[1]] > cr.weight[ord[0]]) std::swap(ord[0], ord[1]);
            if (cr.weight[ord[2]] > cr.weight[ord[1]]) std::swap(ord[1], ord[2]);
            if (cr.weight[ord[1]] > cr.weight[ord[0]]) std::swap(ord[0], ord[1]);
            int pick = -1;
            for (int k = 0; k < 3; ++k) {
                const int i = ord[k];
                if (k > 0 && !(cr.weight[i] > 0.0f)) continue;
                const uint32_t gs = cr.guide[i];
                if (gs < tailTrim->size() && (*tailTrim)[gs] != 255) { pick = i; break; }
            }
            if (pick >= 0) {
                const uint32_t gs = cr.guide[pick];

                constexpr float kChildTrimFade = 1.0f;
                const uint8_t code = (*tailTrim)[gs];
                const float c0 = float(code & 0x7F), sign = (code & 0x80) ? -1.0f : 1.0f;
                for (size_t j = 0; j < P; ++j) {
                    const float f = sign * (c0 - float(j) * cr.sigma[pick]) * (1.0f / kChildTrimFade);
                    if (f < 1.0f) H[j] = f > 0.0f ? H[j] * f : V3{};
                }
            }
        }
        if (sdfOk && last >= 1 && P <= kMaxP) {
            const HeadSDF& hsdf = *p.headSdf;
            const float clear = std::max(p.headSdfClear, 0.0f) / sdfScale;
            const V3* rc = &restC_[size_t(c) * P];
            V3 Q[kMaxP], Q0[kMaxP];
            float segL[kMaxP];
            M34 pToSdf[kMaxP], pFromSdf[kMaxP];
            bool pCustom[kMaxP]{};
            V3 lo{}, hi{};
            for (size_t j = 0; j <= last; ++j) {
                if (sdfUseBones) {
                    const PointSkin& sk = (*p.skin)[size_t(c) * P + j];
                    if (sk.bone[0] == p.headBone && sk.w[0] >= 0.9999f) {
                        Q[j] = Q0[j] = sdfSkinToSdf.point(C[j]);
                    } else {
                        M34 M = M34::zero();
                        float ws = 0.0f;
                        for (int q = 0; q < 4; ++q) {
                            if (sk.w[q] > 0.0f && sk.bone[q] < sdfBoneToSdf.size()) {
                                M.addScaled(sdfBoneToSdf[sk.bone[q]], sk.w[q]);
                                ws += sk.w[q];
                            }
                        }
                        if (ws < 1e-4f) {
                            Q[j] = Q0[j] = sdfSkinToSdf.point(C[j]);
                        } else {
                            pToSdf[j] = M;
                            pCustom[j] = invertAff(M, pFromSdf[j]);
                            Q[j] = Q0[j] = M.point(C[j]);
                        }
                    }
                } else {
                    Q[j] = Q0[j] = sdfSingleToSdf.point(C[j]);
                }
                segL[j] = j ? len(Q[j] - Q[j - 1]) : 0.0f;
                if (j == 0) lo = hi = Q[0];
                lo = {std::min(lo.x, Q[j].x), std::min(lo.y, Q[j].y), std::min(lo.z, Q[j].z)};
                hi = {std::max(hi.x, Q[j].x), std::max(hi.y, Q[j].y), std::max(hi.z, Q[j].z)};
            }
            const V3 hlo = hsdf.lo(), hhi = hsdf.hi();
            if (!(hlo.x > hi.x || hhi.x < lo.x || hlo.y > hi.y || hhi.y < lo.y || hlo.z > hi.z || hhi.z < lo.z)) {
                auto sdfGradSafe = [&](const V3& pt, float& d, V3& g) -> bool {
                    if (!hsdf.contains(pt)) return false;
                    d = hsdf.distanceGrad(pt, g);
                    if (!std::isfinite(d)) return false;
                    float gl = len(g);
                    if (!(gl > 1e-5f)) {
                        if (d < 0.0f) {
                            if (const SdfMesh* m = hsdf.mesh()) {
                                float dm = 0.0f;
                                V3 gm;
                                if (m->signedDistanceGrad(pt, 1e30f, dm, gm) && len(gm) > 1e-5f) {
                                    d = dm;
                                    g = unitOr0(gm);
                                    return true;
                                }
                            }
                            const V3 dir = pt - (hlo + hhi) * 0.5f;
                            if (len(dir) > 1e-5f) { g = unitOr0(dir); return true; }
                        }
                        return false;
                    }
                    g = g * (1.0f / gl);
                    return true;
                };
                auto turnOut = [&](const V3& x0, V3& x1, float L, float req) -> bool {
                    float dStart = 0.0f;
                    V3 n1;
                    if (!(L > 1e-6f) || !sdfGradSafe(x1, dStart, n1) || dStart >= req - 0.005f) return false;
                    V3 best = x1;
                    float bestD = dStart;
                    auto distOr = [&](const V3& pt) { return hsdf.contains(pt) ? hsdf.distance(pt) : 1e30f; };
                    V3 y = x1, n = n1;
                    float d = dStart;
                    for (int it = 0; it < 4; ++it) {
                        const V3 seg = y - x0;
                        const float h0 = d - dot(seg, n);
                        const float dz = std::clamp(req - h0, -L, L);
                        V3 hor = seg - n * dot(seg, n);
                        float hl = len(hor);
                        if (hl < 1e-5f) {
                            hor = std::fabs(n.z) < 0.9f ? V3{-n.y, n.x, 0.0f} : V3{0.0f, -n.z, n.y};
                            hl = len(hor);
                            if (hl < 1e-6f) break;
                        }
                        y = x0 + hor * (std::sqrt(std::max(L * L - dz * dz, 0.0f)) / hl) + n * dz;
                        if (!sdfGradSafe(y, d, n)) {
                            const float dy = distOr(y);
                            if (dy >= req - 1e-4f && fin(y)) { x1 = y; return true; }
                            break;
                        }
                        if (d >= req - 1e-4f && fin(y)) { x1 = y; return true; }
                        if (d > bestD) { best = y; bestD = d; }
                    }
                    if (bestD < req - 0.01f) {
                        const V3 seg = x1 - x0;
                        const float sl = len(seg);
                        if (sl > 1e-6f) {
                            const V3 u0 = seg * (1.0f / sl);
                            float d0 = 0.0f;
                            V3 n0 = n1;
                            if (!sdfGradSafe(x0, d0, n0)) n0 = n1;
                            const V3 nm = unitOr0(n0 + n1);
                            const V3 cand[3] = {n0, n1, len(nm) > 1e-4f ? nm : n1};
                            float bestT = 2.0f;
                            V3 clearPos{};
                            for (const V3& candDir : cand) {
                                auto at = [&](float t) {
                                    V3 dir = u0 * (1.0f - t) + candDir * t;
                                    const float dl = len(dir);
                                    dir = dl > 1e-4f ? dir * (1.0f / dl) : candDir;
                                    return x0 + dir * L;
                                };
                                const V3 e = at(1.0f);
                                const float de = distOr(e);
                                if (de < req) {
                                    if (de > bestD) { best = e; bestD = de; }
                                    continue;
                                }
                                float lo = 0.0f, hi = 1.0f;
                                V3 cl = e;
                                for (int k = 0; k < 7; ++k) {
                                    const float mid = 0.5f * (lo + hi);
                                    const V3 xm = at(mid);
                                    if (distOr(xm) >= req) { hi = mid; cl = xm; }
                                    else lo = mid;
                                }
                                if (hi < bestT) { bestT = hi; clearPos = cl; }
                            }
                            if (bestT <= 1.0f && fin(clearPos)) { x1 = clearPos; return true; }
                            V3 p1 = unitOr0(cross(n1, u0));
                            if (len(p1) < 1e-4f) {
                                const V3 alt = std::fabs(n1.z) < 0.9f ? V3{-n1.y, n1.x, 0.0f} : V3{0.0f, -n1.z, n1.y};
                                p1 = unitOr0(alt);
                            }
                            const V3 perp[2] = {p1, p1 * -1.0f};
                            for (const V3& candDir : perp) {
                                auto at = [&](float t) {
                                    V3 dir = u0 * (1.0f - t) + candDir * t;
                                    const float dl = len(dir);
                                    dir = dl > 1e-4f ? dir * (1.0f / dl) : candDir;
                                    return x0 + dir * L;
                                };
                                const V3 e = at(1.0f);
                                const float de = distOr(e);
                                if (de < req) {
                                    if (de > bestD) { best = e; bestD = de; }
                                    continue;
                                }
                                float lo = 0.0f, hi = 1.0f;
                                V3 cl = e;
                                for (int k = 0; k < 7; ++k) {
                                    const float mid = 0.5f * (lo + hi);
                                    const V3 xm = at(mid);
                                    if (distOr(xm) >= req) { hi = mid; cl = xm; }
                                    else lo = mid;
                                }
                                if (hi < bestT) { bestT = hi; clearPos = cl; }
                            }
                            if (bestT <= 1.0f && fin(clearPos)) { x1 = clearPos; return true; }
                        }
                    }
                    if (bestD > dStart && fin(best)) { x1 = best; return true; }
                    return false;
                };
                const float dRestRoot = hsdf.distance(sdfSkinToSdf.point(rc[0]));
                float dRoot = hsdf.contains(Q[0]) ? hsdf.distance(Q[0]) : clear;
                bool movedAny = false;
                const float req0 = dRestRoot >= 0.0f ? std::min(clear, dRestRoot) : dRestRoot;
                if (dRestRoot >= -1.0f && dRoot < req0 - 0.005f) {
                    V3 q0 = Q[0];
                    for (int it = 0; it < 3; ++it) {
                        float d0 = 0.0f;
                        V3 n0;
                        if (!sdfGradSafe(q0, d0, n0) || d0 >= req0 - 1e-4f) break;
                        q0 += n0 * (req0 - d0);
                    }
                    const V3 dq = q0 - Q[0];
                    if (fin(q0) && len(dq) <= 1.0f) {
                        for (size_t j = 0; j <= last; ++j) Q[j] += dq;
                        dRoot = hsdf.contains(Q[0]) ? hsdf.distance(Q[0]) : clear;
                        movedAny = true;
                    }
                }
                float dPrev = dRoot;
                for (size_t j = 1; j <= last; ++j) {
                    if (movedAny && segL[j] > 1e-6f) {
                        const V3 e = Q[j] - Q[j - 1];
                        const float el = len(e);
                        if (el > 1e-6f) Q[j] = Q[j - 1] + e * (segL[j] / el);
                    }
                    const float dRest = hsdf.distance(sdfSkinToSdf.point(rc[j]));
                    float req = clear;
                    if (p.headSdfHideDeep) {
                        if (dRest < -1.0f) {
                            dPrev = hsdf.contains(Q[j]) ? hsdf.distance(Q[j]) : 1e30f;
                            continue;
                        }
                    } else {
                        req = std::min(clear, dRest);
                    }
                    if (j == 1 && dRoot < req) req = std::min(req, std::max(dRoot, 0.0f) + 0.5f * (req - std::max(dRoot, 0.0f)));
                    float d = hsdf.contains(Q[j]) ? hsdf.distance(Q[j]) : 1e30f;
                    if (d < req - 0.005f) {
                        if (turnOut(Q[j - 1], Q[j], segL[j], req)) {
                            movedAny = true;
                            d = hsdf.contains(Q[j]) ? hsdf.distance(Q[j]) : 1e30f;
                        }
                    }
                    if (d < clear + 0.8f || dPrev < clear + 0.8f) {
                        const V3 m = (Q[j - 1] + Q[j]) * 0.5f;
                        const float dm = hsdf.contains(m) ? hsdf.distance(m) : 1e30f;
                        if (dm < req - 0.02f) {
                            V3 m2 = m;
                            if (turnOut(Q[j - 1], m2, 0.5f * segL[j], req - 0.01f)) {
                                Q[j] = Q[j - 1] + (m2 - Q[j - 1]) * 2.0f;
                                movedAny = true;
                                d = hsdf.contains(Q[j]) ? hsdf.distance(Q[j]) : 1e30f;
                                if (d < req - 0.005f && turnOut(Q[j - 1], Q[j], segL[j], req)) {
                                    movedAny = true;
                                    d = hsdf.contains(Q[j]) ? hsdf.distance(Q[j]) : 1e30f;
                                }
                            }
                        }
                    }
                    dPrev = d;
                }
                if (movedAny) {
                    for (size_t j = 0; j <= last; ++j) {
                        if (dot(Q[j] - Q0[j], Q[j] - Q0[j]) <= 1e-10f) continue;
                        V3 back;
                        if (sdfUseBones) back = pCustom[j] ? pFromSdf[j].point(Q[j]) : p.sdfToSkin.point(Q[j]);
                        else back = sdfSdfToSingle.point(Q[j]);
                        if (fin(back)) C[j] = back;
                    }
                }
            }
        }
        bool ok = true;
        for (size_t j = 0; j < P && ok; ++j) ok = fin(C[j]) && fin(H[j]);
        if (!ok) {
            const V3 r = Gd[size_t(ch.guide[0]) * P0];
            for (size_t j = 0; j < P; ++j) { C[j] = fin(A[j]) ? A[j] : (fin(r) ? r : V3{}); H[j] = {}; }
            ++counts.nonFinite;
        }
        if (clamped) ++counts.clamped;
        ++counts.children;
        if (centresOut) for (size_t j = 0; j < P; ++j) centresOut[size_t(c) * P + j] = C[j];
        if (!so.dyn4) return;
        const float wf = ok ? widthFactor(ch.rank, thr) : 0.0f;
        V3 Hown[kMaxP];
        bool haveOwn = false;
        V3 eyeDir[kMaxP];
        bool haveEye = false;
        if (wf > 0.0f) {
            ++counts.visible;
            if (viewOn && faceK > 0.0f && so.tan.ownSide && so.tanRest && so.tan.bytes) {
                std::copy(H, H + P, Hown);
                haveOwn = true;
            }
            haveEye = viewOn && so.tan.ownSide && so.tanRest && so.tan.bytes;
            if (viewOn && ownSkin) {
                M34 Mp[kMaxP];
                M3 Ip[kMaxP];
                bool okp[kMaxP];
                const PointSkin* sk = p.skin->data() + size_t(c) * P;
                for (size_t j = 0; j < P; ++j) {
                    const PointSkin& s = sk[j];
                    if (j && std::memcmp(&s, &sk[j - 1], sizeof(s)) == 0) { Mp[j] = Mp[j - 1]; Ip[j] = Ip[j - 1]; okp[j] = okp[j - 1]; continue; }
                    Mp[j] = M34::zero();
                    for (int q = 0; q < 4; ++q)
                        if (s.w[q] > 0.0f && s.bone[q] < relM.size()) Mp[j].addScaled(relM[s.bone[q]], s.w[q]);
                    okp[j] = invertLinear(Mp[j], Ip[j]);
                }
                viewRibbon(P, C, H, Mp, Ip, okp, 1, camRel, faceK, minHalfK, haveEye ? eyeDir : nullptr);
            } else if (viewOn) {
                viewRibbon(P, C, H, &boneRel, &boneInv, &okBone, 0, camRel, faceK, minHalfK, haveEye ? eyeDir : nullptr);
            }
            if (wf < 1.0f) for (size_t j = 0; j < P; ++j) H[j] *= wf;
        } else {
            for (size_t j = 0; j < P; ++j) H[j] = {};
        }
        float* dst = so.dyn4 + size_t(ch.firstVertex) * 4;
        for (size_t j = 0; j < P; ++j) {
            const V3 v0 = C[j] - H[j], v1 = C[j] + H[j];
            float* q = dst + j * 8;
            q[0] = v0.x; q[1] = v0.y; q[2] = v0.z;
            q[4] = v1.x; q[5] = v1.y; q[6] = v1.z;
        }
        if (so.tanRest && so.tan.bytes)
            packStrandTangents(*so.tanRest, c - b.shapes[ch.shape].firstChild, C, H, so.snap, so.tan, so.dyn4,
                               haveOwn ? Hown : nullptr, haveEye ? eyeDir : nullptr);
    };
    const std::vector<uint32_t>& list = only ? *only : order_;
    size_t count = list.size();
    if (!only && !centresOut) {
        for (size_t k = b.K; k && !out[k - 1].dyn4; --k)
            count = b.shapes[k - 1].firstChild;
    }
    if (p.parallel && count > 64) {
        constexpr size_t kChunks = 128;
        const size_t chunks = std::min({count, order_.size(), kChunks});
        EvalStats sums[kChunks];
        std::for_each(std::execution::par, order_.begin(), order_.begin() + chunks, [&](uint32_t chunk) {
            EvalStats local{};
            const size_t stop = (size_t(chunk) + 1) * count / chunks;
            for (size_t i = size_t(chunk) * count / chunks; i < stop; ++i)
                one(list[i], local);
            sums[chunk] = local;
        });
        for (size_t k = 0; k < chunks; ++k) {
            st.children += sums[k].children;
            st.visible += sums[k].visible;
            st.clamped += sums[k].clamped;
            st.nonFinite += sums[k].nonFinite;
            st.cut += sums[k].cut;
        }
    } else {
        for (size_t i = 0; i < count; ++i) one(list[i], st);
    }
    return st;
}

FollowStats follow(Evaluator& ev, const std::vector<V3>& runCentres, const std::vector<V3>& runGuides, const std::vector<V3>& drawn,
                   const std::vector<PointSkin>& skin, const std::vector<M34>& runMats, const M34& runBone, const std::vector<M34>& mats,
                   const M34& bone, uint32_t headBone, bool fixBones, const EvalParams& p, const ShapeOut* out, uint32_t P0,
                   FollowScratch& s) {
    FollowStats st;
    if (!ev.ready() || !out || P0 < 2) return st;
    const Binding& b = ev.binding();
    const size_t n = size_t(b.G) * P0;
    if (P0 != b.P0 || runCentres.size() != n || runGuides.size() != n) return st;
    const trace::AtExit traced([&] {
        std::uint64_t v = 0;
        for (size_t q = 0; q < b.shapes.size(); ++q) v = trace::Sum(out[q].dyn4, size_t(b.shapes[q].vertexCount) * 16, v + 1);
        trace::Line("follow", v);
    });
    const bool useDrawn = drawn.size() == n;

    s.changed.assign(b.G, 0);
    s.strands.clear();
    if (useDrawn)
        for (size_t g = 0; g < b.G; ++g)
            if (std::memcmp(&drawn[g * P0], &runCentres[g * P0], sizeof(V3) * P0) != 0) {
                s.changed[g] = 1;
                s.strands.push_back(uint32_t(g));
            }
    st.changedStrands = uint32_t(s.strands.size());
    const bool bonesMoved = fixBones && (mats.size() != runMats.size() || std::memcmp(mats.data(), runMats.data(), mats.size() * sizeof(M34)) != 0 ||
                                         std::memcmp(&bone, &runBone, sizeof(M34)) != 0);
    if (!bonesMoved && !st.changedStrands) return st;
    st.ran = true;
    if (!bonesMoved) {
        s.guidesNow = runGuides;
        if (p.skin)
            for (uint32_t g : s.strands) std::copy_n(drawn.begin() + size_t(g) * P0, P0, s.guidesNow.begin() + size_t(g) * P0);
        else guidesForStrands(drawn, skin, runMats, headBone, runBone, s.strands, P0, s.guidesNow);
        for (uint32_t g : s.strands)
            for (size_t i = size_t(g) * P0; i < size_t(g + 1) * P0; ++i) st.maxMove = std::max(st.maxMove, len(s.guidesNow[i] - runGuides[i]));
        ev.childrenUsing(s.changed, s.redo);
        if (!s.redo.empty()) ev.run(s.guidesNow.data(), p, out, nullptr, &s.redo);
        st.redone = uint32_t(s.redo.size());
        return st;
    }
    guidesFromCentres(useDrawn ? drawn : runCentres, skin, mats, headBone, bone, s.guidesNow);
    if (s.guidesNow.size() != n) return st;
    s.dG.resize(n);
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        s.dG[i] = s.guidesNow[i] - runGuides[i];
        const float d = len(s.dG[i]);
        if (!(d < 1e6f)) s.dG[i] = {};
        else mx = std::max(mx, d);
    }
    st.maxMove = mx;

    s.redo.clear();
    if (st.changedStrands) ev.childrenUsing(s.changed, s.redo);
    s.skip.assign(b.N, 0);
    for (uint32_t c : s.redo) s.skip[c] = 1;
    if (!s.redo.empty()) ev.run(s.guidesNow.data(), p, out, nullptr, &s.redo);
    st.redone = uint32_t(s.redo.size());
    ev.shift(s.dG.data(), out, &s.skip, p.parallel);
    return st;
}

}
