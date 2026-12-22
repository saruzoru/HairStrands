// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "helmet_shell.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>

namespace hs {
namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kPi = 3.14159265358979f;
inline V3 crossV(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 minV(const V3& a, const V3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 maxV(const V3& a, const V3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

inline bool rayTri(const V3& o, const V3& d, const ShellTri& tr, float& t) {
    const V3 e1 = tr.b - tr.a, e2 = tr.c - tr.a;
    const V3 pv = crossV(d, e2);
    const float det = dot(e1, pv);
    if (std::fabs(det) < 1e-9f) return false;
    const float inv = 1.0f / det;
    const V3 tv = o - tr.a;
    const float u = dot(tv, pv) * inv;
    if (u < -1e-5f || u > 1.0f + 1e-5f) return false;
    const V3 qv = crossV(tv, e1);
    const float v = dot(d, qv) * inv;
    if (v < -1e-5f || u + v > 1.0f + 1e-5f) return false;
    t = dot(e2, qv) * inv;
    return std::isfinite(t);
}

inline bool rayBox(const V3& o, const V3& inv, const V3& lo, const V3& hi, float tMin, float tMax) {
    const float* op = &o.x;
    const float* ip = &inv.x;
    const float* lp = &lo.x;
    const float* hp = &hi.x;
    for (int a = 0; a < 3; ++a) {
        const float t1 = (lp[a] - op[a]) * ip[a], t2 = (hp[a] - op[a]) * ip[a];
        tMin = std::max(tMin, std::min(t1, t2));
        tMax = std::min(tMax, std::max(t1, t2));
        if (tMax < tMin) return false;
    }
    return true;
}

inline V3 safeInv(const V3& d) {
    auto f = [](float v) { return std::fabs(v) > 1e-12f ? 1.0f / v : (v >= 0.0f ? 1e12f : -1e12f); };
    return {f(d.x), f(d.y), f(d.z)};
}
}

void HelmetShell::Bvh::build() {
    nodes.clear();
    if (tris.empty()) return;
    std::vector<V3> cent(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) cent[i] = (tris[i].a + tris[i].b + tris[i].c) * (1.0f / 3.0f);
    nodes.reserve(tris.size() * 2);
    buildNode(cent, 0, uint32_t(tris.size()), 0);
}

uint32_t HelmetShell::Bvh::buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth) {
    const uint32_t idx = uint32_t(nodes.size());
    nodes.push_back({});
    V3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf}, clo = lo, chi = hi;
    for (uint32_t i = first; i < first + count; ++i) {
        const ShellTri& t = tris[i];
        lo = minV(lo, minV(t.a, minV(t.b, t.c)));
        hi = maxV(hi, maxV(t.a, maxV(t.b, t.c)));
        clo = minV(clo, cent[i]);
        chi = maxV(chi, cent[i]);
    }
    nodes[idx].lo = lo - V3{1e-4f, 1e-4f, 1e-4f};
    nodes[idx].hi = hi + V3{1e-4f, 1e-4f, 1e-4f};
    const V3 ext = chi - clo;
    const int axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2);
    const float extA = axis == 0 ? ext.x : (axis == 1 ? ext.y : ext.z);
    if (count <= 4 || depth >= 24 || extA < 1e-5f) {
        nodes[idx].first = first;
        nodes[idx].count = count;
        return idx;
    }
    const uint32_t mid = first + count / 2;

    std::vector<uint32_t> ord(count);
    for (uint32_t k = 0; k < count; ++k) ord[k] = first + k;
    std::nth_element(ord.begin(), ord.begin() + (mid - first), ord.end(), [&](uint32_t p, uint32_t q) {
        const float a = axis == 0 ? cent[p].x : (axis == 1 ? cent[p].y : cent[p].z);
        const float b = axis == 0 ? cent[q].x : (axis == 1 ? cent[q].y : cent[q].z);
        return a < b;
    });
    std::vector<ShellTri> tt(count);
    std::vector<V3> cc(count);
    for (uint32_t k = 0; k < count; ++k) { tt[k] = tris[ord[k]]; cc[k] = cent[ord[k]]; }
    for (uint32_t k = 0; k < count; ++k) { tris[first + k] = tt[k]; cent[first + k] = cc[k]; }
    const uint32_t l = buildNode(cent, first, mid - first, depth + 1);
    const uint32_t r = buildNode(cent, mid, first + count - mid, depth + 1);
    nodes[idx].left = l;
    nodes[idx].right = r;
    return idx;
}

int HelmetShell::Bvh::hits(const V3& o, const V3& d, float tMin, float tMax, float* out, int cap) const {
    if (nodes.empty()) return 0;
    const V3 inv = safeInv(d);
    uint32_t stack[64];
    int sp = 0, n = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node& nd = nodes[stack[--sp]];
        if (!rayBox(o, inv, nd.lo, nd.hi, tMin, tMax)) continue;
        if (nd.count) {
            for (uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                float t = 0.0f;
                if (rayTri(o, d, tris[i], t) && t > tMin && t <= tMax && n < cap) out[n++] = t;
            }
        } else if (sp + 2 <= 64) {
            stack[sp++] = nd.left;
            stack[sp++] = nd.right;
        }
    }
    return n;
}

bool HelmetShell::Bvh::farthest(const V3& o, const V3& d, float tMax, float& t) const {
    float buf[128];
    const int n = hits(o, d, 1e-4f, tMax, buf, 128);
    if (n == 0) return false;
    t = *std::max_element(buf, buf + n);
    return true;
}

void HelmetShell::cellValue(const V3& ro, const V3& dir, float& lim, float& out, float& flr, int& kind) const {
    lim = out = kInf;
    flr = 0.0f;
    kind = 0;
    float ts[96];
    int n = helmet_.hits(ro, dir, opt_.minHit, 80.0f, ts, 96);
    if (n == 0) return;
    std::sort(ts, ts + n);
    int m = 1;
    for (int k = 1; k < n; ++k)
        if (ts[k] - ts[m - 1] > 1e-3f) ts[m++] = ts[k];
    n = m;
    float tH = 0.0f;
    const bool haveHead = head_.farthest(ro, dir, 80.0f, tH);
    if (!haveHead) tH = 0.0f;
    int k = 0;
    while (k < n && ts[k] <= tH + 0.02f) ++k;
    if (k >= n) { kind = 2; return; }
    const float v0 = ts[k];
    const float v1 = (k + 1 < n && ts[k + 1] - v0 < opt_.layerGap) ? ts[k + 1] : v0;
    float l = std::max(v0 - opt_.clearance, haveHead ? tH + opt_.headGap : 0.0f);
    l = std::min(l, v1 > v0 ? v1 - 0.1f : v0 - 0.05f);
    lim = std::max(l, 0.0f);
    out = v1 + opt_.outClear;
    flr = haveHead ? tH + opt_.headGap : 0.0f;
    kind = 1;
}

void HelmetShell::closeSideOpenings(std::vector<uint8_t>& kinds) {
    if (!(opt_.sideGapMax > 0.0f) || nAz_ < 8) return;
    const int rows = nEl_ + nZ_;
    const float cellDeg = 360.0f / float(nAz_);
    const int maxRun = int(opt_.sideGapMax / cellDeg);

    std::vector<uint8_t> face(size_t(nAz_), 0);
    for (int a = 0; a < nAz_; ++a) {
        const float az = -180.0f + float(a) * cellDeg;
        face[size_t(a)] = (std::fabs(az - 90.0f) <= opt_.faceHalf || std::fabs(az + 90.0f) <= opt_.backHalf) ? 1 : 0;
    }
    std::vector<int> run;
    for (int rw = 0; rw < rows; ++rw) {
        const size_t base = size_t(rw) * nAz_;
        auto covered = [&](int a) { return kinds[base + size_t(a)] == 1; };
        int start = -1;
        for (int a = 0; a < nAz_ && start < 0; ++a) if (covered(a)) start = a;
        if (start < 0) continue;
        for (int k = 1; k <= nAz_; ++k) {
            const int a = (start + k) % nAz_;
            if (!covered(a)) { run.push_back(a); continue; }

            if (!run.empty() && int(run.size()) <= maxRun) {
                bool inFace = false;
                for (int b : run) inFace |= face[size_t(b)] != 0;
                if (!inFace) {
                    const Cell L = cell_[base + size_t((run.front() + nAz_ - 1) % nAz_)];
                    const Cell R = cell_[base + size_t(a)];
                    const float n = float(run.size() + 1);
                    for (size_t m = 0; m < run.size(); ++m) {
                        const int b = run[m];
                        const float u = float(m + 1) / n;
                        V3 ro = O_, dir;
                        const float az = -kPi + float(b) * (2.0f * kPi / float(nAz_));
                        if (rw < nEl_) {
                            const float el = float(rw) * (0.5f * kPi / float(nEl_ - 1));
                            dir = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
                        } else {
                            ro.z = zLo_ + float(rw - nEl_) * opt_.zStep;
                            dir = {std::cos(az), std::sin(az), 0.0f};
                        }
                        float tH = 0.0f;
                        const float flr = head_.farthest(ro, dir, 80.0f, tH) ? tH + opt_.headGap : 0.0f;
                        Cell& c = cell_[base + size_t(b)];
                        c.lim = std::max(L.lim + (R.lim - L.lim) * u, flr);
                        c.out = std::max(L.out + (R.out - L.out) * u, c.lim + opt_.outClear + 0.1f);
                        c.flr = flr;
                        c.dip = 0.0f;
                        c.open = 1;
                        kinds[base + size_t(b)] = 3;
                    }
                }
            }
            run.clear();
        }
        run.clear();
    }
}

void HelmetShell::neighbourValues() {
    const int R = nZ_ + nEl_ - 1;
    auto at = [&](int row, int a) -> size_t {
        a %= nAz_;
        if (a < 0) a += nAz_;
        const size_t r = row < nZ_ ? size_t(nEl_) + size_t(row) : size_t(row - nZ_ + 1);
        return r * nAz_ + size_t(a);
    };
    std::vector<float> l(size_t(R) * nAz_), o(size_t(R) * nAz_), f(size_t(R) * nAz_);
    for (int row = 0; row < R; ++row)
        for (int a = 0; a < nAz_; ++a) {
            float lm = 1e30f, om = -1.0f, fm = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
                const int rr = row + dr;
                if (rr < 0 || rr >= R) continue;
                for (int da = -1; da <= 1; ++da) {
                    const Cell& c = cell_[at(rr, a + da)];
                    if (!(c.lim < 1e29f)) continue;
                    lm = std::min(lm, c.lim);
                    om = std::max(om, c.out);
                    fm = std::max(fm, c.flr);
                }
            }
            const size_t k = size_t(row) * nAz_ + size_t(a);
            l[k] = lm; o[k] = om; f[k] = fm;
        }

    for (int row = 0; row < R; ++row)
        for (int a = 0; a < nAz_; ++a) {
            const size_t k = size_t(row) * nAz_ + size_t(a);
            Cell& c = cell_[at(row, a)];
            c.limN = l[k]; c.out = o[k]; c.flr = f[k];
            if (row == nZ_ - 1) {
                Cell& e = cell_[size_t(a)];
                e.limN = l[k]; e.out = o[k]; e.flr = f[k];
            }
        }
}

bool HelmetShell::rayExact(const V3& ro, const V3& dir, float& lim, float& out) const {
    int kind = 0;
    float flr = 0.0f;
    cellValue(ro, dir, lim, out, flr, kind);
    return kind == 1;
}

bool HelmetShell::build(const std::vector<ShellTri>& helmet, const std::vector<ShellTri>& head, const V3& O,
                        const ShellOptions& o, ShellInfo& info, int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    opt_ = o;
    O_ = O;
    {
        const float c = std::cos(std::clamp(o.faceHalf, 0.0f, 90.0f) * (kPi / 180.0f));
        faceCos2_ = c * c;
    }
    helmet_.tris.clear();
    head_.tris.clear();
    lo_ = {kInf, kInf, kInf};
    hi_ = {-kInf, -kInf, -kInf};
    auto ok = [](const ShellTri& t) {
        if (!finite(t.a) || !finite(t.b) || !finite(t.c)) return false;
        const V3 n = crossV(t.b - t.a, t.c - t.a);
        return dot(n, n) > 1e-12f;
    };
    for (const ShellTri& t : helmet)
        if (ok(t)) {
            helmet_.tris.push_back(t);
            lo_ = minV(lo_, minV(t.a, minV(t.b, t.c)));
            hi_ = maxV(hi_, maxV(t.a, maxV(t.b, t.c)));
        }
    for (const ShellTri& t : head)
        if (ok(t)) head_.tris.push_back(t);
    info.tris = uint32_t(helmet_.tris.size());
    info.headTris = uint32_t(head_.tris.size());
    info.lo = lo_;
    info.hi = hi_;
    if (helmet_.tris.empty() || !finite(O)) { info.err = "no helmet triangles"; return false; }
    helmet_.build();
    head_.build();
    nAz_ = std::clamp(o.azBins, 16, 2048);
    nEl_ = std::clamp(o.elBins, 4, 1024);
    const float zStep = std::max(o.zStep, 0.02f);
    opt_.zStep = zStep;
    const float zBottom = std::min(lo_.z, O.z) - 0.5f;
    nZ_ = std::clamp(int(std::ceil((O.z - zBottom) / zStep)) + 1, 2, 4096);
    zLo_ = O.z - float(nZ_ - 1) * zStep;
    const int rows = nEl_ + nZ_;
    cell_.assign(size_t(rows) * nAz_, Cell{1e30f, 1e30f, 0.0f, 0.0f});
    uScale_ = float(nAz_) / (2.0f * kPi);
    vScaleEl_ = float(nEl_ - 1) / (0.5f * kPi);
    vScaleZ_ = 1.0f / zStep;
    std::vector<uint8_t> kinds(size_t(rows) * nAz_, 0);
    auto row = [&](int rw) {
        for (int a = 0; a < nAz_; ++a) {
            const float az = -kPi + float(a) * (2.0f * kPi / float(nAz_));
            V3 ro = O, dir;
            if (rw < nEl_) {
                const float el = float(rw) * (0.5f * kPi / float(nEl_ - 1));
                dir = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
            } else {
                ro.z = zLo_ + float(rw - nEl_) * zStep;
                dir = {std::cos(az), std::sin(az), 0.0f};
            }
            int kind = 0;
            const size_t c = size_t(rw) * nAz_ + a;
            cellValue(ro, dir, cell_[c].lim, cell_[c].out, cell_[c].flr, kind);
            if (!(cell_[c].lim < 1e29f) || !(cell_[c].out < 1e29f)) cell_[c] = {1e30f, 1e30f, 0.0f, 0.0f};
            kinds[c] = uint8_t(kind);
        }
    };
    threads = std::clamp(threads, 1, 16);
    if (threads == 1) {
        for (int rw = 0; rw < rows; ++rw) row(rw);
    } else {
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int k = 0; k < threads; ++k)
            pool.emplace_back([&] { for (int rw = next++; rw < rows; rw = next++) row(rw); });
        for (auto& th : pool) th.join();
    }
    closeSideOpenings(kinds);
    if (opt_.smoothQuery) neighbourValues();

    {
        const int K = 12;
        const int R = nZ_ + nEl_ - 1;
        auto cellAt = [&](int row, int a) -> Cell& {
            a %= nAz_;
            if (a < 0) a += nAz_;
            const size_t r = row < nZ_ ? size_t(nEl_) + size_t(row) : size_t(row - nZ_ + 1);
            return cell_[r * nAz_ + size_t(a)];
        };
        std::vector<float> dip(size_t(R) * nAz_, 0.0f), tmp(size_t(R) * nAz_, 0.0f);
        for (int row = 0; row < R; ++row)
            for (int a = 0; a < nAz_; ++a) {
                const float l = cellAt(row, a).lim;
                if (!(l < 1e29f)) continue;
                float d = 0.0f;
                for (int k = 1; k <= K; ++k) {
                    const float la = cellAt(row, a - k).lim, lb = cellAt(row, a + k).lim;
                    if (la < 1e29f && lb < 1e29f) d = std::max(d, 0.5f * (la + lb) - l);
                    if (row - k >= 0 && row + k < R) {
                        const float lc = cellAt(row - k, a).lim, ld = cellAt(row + k, a).lim;
                        if (lc < 1e29f && ld < 1e29f) d = std::max(d, 0.5f * (lc + ld) - l);
                    }
                }
                dip[size_t(row) * nAz_ + a] = d;
            }
        for (int row = 0; row < R; ++row)
            for (int a = 0; a < nAz_; ++a) {
                float m = 0.0f;
                for (int k = -K; k <= K; ++k) m = std::max(m, dip[size_t(row) * nAz_ + size_t(((a + k) % nAz_ + nAz_) % nAz_)]);
                tmp[size_t(row) * nAz_ + a] = m;
            }
        for (int row = 0; row < R; ++row)
            for (int a = 0; a < nAz_; ++a) {
                float m = 0.0f;
                for (int k = std::max(0, row - K); k <= std::min(R - 1, row + K); ++k) m = std::max(m, tmp[size_t(k) * nAz_ + a]);
                cellAt(row, a).dip = m;
            }

        for (int a = 0; a < nAz_; ++a) cell_[size_t(a)].dip = cell_[size_t(nEl_ + nZ_ - 1) * nAz_ + a].dip;
    }
    info.rays = uint32_t(rows) * uint32_t(nAz_);
    info.rows = uint32_t(nZ_);
    info.covered = uint32_t(std::count(kinds.begin(), kinds.end(), uint8_t(1)));
    info.hiddenOnly = uint32_t(std::count(kinds.begin(), kinds.end(), uint8_t(2)));
    info.closed = uint32_t(std::count(kinds.begin(), kinds.end(), uint8_t(3)));
    info.threads = uint32_t(threads);
    info.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

std::shared_ptr<ShellJob> buildHelmetShellAsync(std::vector<ShellTri> helmet, std::vector<ShellTri> head, V3 O, ShellOptions o) {
    auto job = std::make_shared<ShellJob>();
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
    const int threads = int(std::clamp(hc / 4u, 1u, 4u));
    std::thread([job, helmet = std::move(helmet), head = std::move(head), O, o, threads]() {
        auto sh = std::make_shared<HelmetShell>();
        if (sh->build(helmet, head, O, o, job->info, threads)) job->shell = std::move(sh);
        job->done.store(true, std::memory_order_release);
    }).detach();
    return job;
}

}
