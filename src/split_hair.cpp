// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "split_hair.h"

#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <execution>
#include <format>
#include <numeric>
#include <optional>

namespace hs::split {
namespace {
constexpr uint32_t kTurns = 3;

inline __m128 all(float x) { return _mm_set1_ps(x); }
inline __m128 mad(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }

struct Rel { __m128 col[4]; };
inline __m128 point(const Rel& m, const float* p) {
    return mad(m.col[0], all(p[0]), mad(m.col[1], all(p[1]), mad(m.col[2], all(p[2]), m.col[3])));
}
inline V3 turn(const Rel& m, float x, float y, float z) {
    alignas(16) float v[4];
    _mm_store_ps(v, mad(m.col[0], all(x), mad(m.col[1], all(y), _mm_mul_ps(m.col[2], all(z)))));
    const float l = std::sqrt(std::max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], 1e-12f));
    return {v[0] / l, v[1] / l, v[2] / l};
}
Rel relOf(const M3& back, const V3& origin, const M34& m) {
    Rel r;
    for (int z = 0; z < 4; ++z) {
        const V3 a{m.m[0][z], m.m[1][z], m.m[2][z]}, x = back.mul(z == 3 ? a - origin : a);
        r.col[z] = _mm_setr_ps(x.x, x.y, x.z, 0.0f);
    }
    return r;
}
inline uint8_t byteOf(float x) { return uint8_t(std::clamp(int(std::lround((x + 1.0f) * 127.5f)), 0, 255)); }
inline float unitOf(uint8_t b) { return float(b) / 127.5f - 1.0f; }

void lightOf(const Rel& m, const uint8_t* from, float w, uint8_t* to, float& wTo) {
    const V3 n = turn(m, unitOf(from[0]), unitOf(from[1]), unitOf(from[2])), t = turn(m, unitOf(from[4]), unitOf(from[5]), unitOf(from[6])),
             b = turn(m, w, unitOf(from[3]), unitOf(from[7]));
    to[0] = byteOf(n.x); to[1] = byteOf(n.y); to[2] = byteOf(n.z); to[3] = byteOf(b.y);
    to[4] = byteOf(t.x); to[5] = byteOf(t.y); to[6] = byteOf(t.z); to[7] = byteOf(b.z);
    wTo = b.x;
}

template <class F>
void spread(bool parallel, const std::vector<uint32_t>& list, F f) {
    if (parallel) std::for_each(std::execution::par, list.begin(), list.end(), f);
    else std::for_each(list.begin(), list.end(), f);
}

struct Clock {
    double& to;
    bool on;
    std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now();
    explicit Clock(double& t, bool o = true) : to(t), on(o) {}
    ~Clock() { if (on) to += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at).count(); }
};

}

void Page::init(uint32_t ribbonsIn, uint32_t pointsIn) {
    ribbons = ribbonsIn;
    points = pointsIn;
    const size_t v = size_t(ribbons) * points * 2;
    verts.assign(v * 4, 0.0f);
    nbt.assign(v * 8, 128);
    uv.assign(v * 2, 0.0f);
    col.assign(v, 0xFFFFFFFFu);
    dirty.assign(ribbons, 2);
    strand.assign(ribbons, -1);
    drawn = 0;
    ++version;
}

void SplitHair::init(const StrandSim& sim, const M34& skinToHead, const HangMarks* marks, bool atOnce) {
    skinToHead_ = skinToHead;
    marks_ = marks;
    const Layout& l = sim.layout();
    const size_t own = size_t(l.strands) * l.points * 2, after = l.extra > l.cap ? l.extra - l.cap : 0;
    kept_.clear();
    if (after) {
        std::vector<float> rest((own + l.extra) * 4, 0.0f);
        sim.writeRest(rest.data(), true);
        for (size_t v = own; v < own + after; ++v) kept_.push_back({rest[v * 4], rest[v * 4 + 1], rest[v * 4 + 2]});
    }
    opening_.reset(l.strands);
    none_.assign(l.strands, 0);
    split_.assign(l.strands, 0);
    unseen_ = atOnce;
}

void SplitHair::setPages(std::vector<std::shared_ptr<Page>> pages) {
    const bool more = pages.size() > pages_.size() && std::equal(pages_.begin(), pages_.end(), pages.begin());
    if (!more) {
        if (pages == pages_) return;
        used_.clear();
        for (Kind* k : {&main_}) std::fill(k->holds.begin(), k->holds.end(), Holds{});
        for (auto& k : added_) std::fill(k->holds.begin(), k->holds.end(), Holds{});
        unseen_ = true;
    }
    pages_ = std::move(pages);
    used_.resize(pages_.size());
    for (size_t p = 0; p < pages_.size(); ++p) used_[p].resize(pages_[p]->ribbons, 0);
    full_.assign(64, 0);
    hint_.assign(64, 0);
}

void SplitHair::free(Kind& k, uint32_t c) {
    Holds& h = k.holds[c];
    if (h.fork == kWhole) return;
    for (uint32_t i = 0; i < k.cellParts; ++i) {
        const Cell& at = k.cells[size_t(c) * kMaxParts + i];
        Page& p = *pages_[at.page];
        used_[at.page][at.ribbon] &= ~(((1u << at.rows) - 1u) << at.row);
        if (!used_[at.page][at.ribbon]) p.strand[at.ribbon] = -1;
        float* v = &p.verts[(size_t(at.ribbon) * p.points + at.row) * 8];
        for (uint32_t r = 0; r < at.rows; ++r, v += 8) std::memcpy(v + 4, v, 12);
    }
    h = Holds{};
    std::fill(full_.begin(), full_.end(), uint8_t(0));
    std::fill(hint_.begin(), hint_.end(), size_t(0));
}

bool SplitHair::take(Kind& k, uint32_t c, uint32_t parts) {
    const uint32_t rows = uint32_t(k.now.end[c]) - k.now.fork[c] + 3;
    if (rows >= full_.size() || full_[rows]) return false;
    Cell got[kMaxParts];
    uint32_t n = 0;
    const uint32_t per = pages_.empty() ? 0 : pages_[0]->ribbons;
    if (per && rows <= pages_[0]->points && rows < 32) {
        const uint32_t mask = (1u << rows) - 1u;
        for (size_t at = hint_[rows], end = per * pages_.size(); at < end && n < parts; ++at) {
            uint32_t& used = used_[at / per][at % per];
            for (uint32_t row = 0; row + rows <= pages_[0]->points && n < parts;) {
                const uint32_t in = (used >> row) & mask;
                if (in) { row += uint32_t(std::bit_width(in)); continue; }
                used |= mask << row;
                got[n++] = {uint16_t(at / per), uint16_t(at % per), uint8_t(row), uint8_t(rows)};
                row += rows;
            }
            hint_[rows] = at;
        }
    }
    if (n < parts) {
        for (uint32_t i = 0; i < n; ++i) used_[got[i].page][got[i].ribbon] &= ~(((1u << rows) - 1u) << got[i].row);
        full_[rows] = 1;
        return false;
    }
    for (uint32_t i = 0; i < parts; ++i) {
        k.cells[size_t(c) * kMaxParts + i] = got[i];
        pages_[got[i].page]->strand[got[i].ribbon] = int32_t(k.now.strand[c]);
    }
    k.holds[c] = {k.now.fork[c], k.now.end[c], 0, false, false};
    return true;
}

void SplitHair::sizes(Kind& k) {
    if (k.holds.size() == k.now.n && k.cellParts == k.now.parts) return;
    for (uint32_t c = 0; c < k.holds.size(); ++c) free(k, c);
    k.holds.assign(k.now.n, Holds{});
    k.cells.assign(size_t(k.now.n) * kMaxParts, Cell{});
    k.cellParts = k.now.parts;
}

void SplitHair::seat(Kind& k, uint8_t* may, bool) {
    sizes(k);
    size_t rows = 0;
    const bool can = !pages_.empty() && k.now.parts > 1;
    for (uint32_t c = 0; c < k.now.n; ++c) {
        const bool want = k.now.fork[c] != kWhole && k.draws[c];
        Holds& h = k.holds[c];
        if (h.fork != kWhole && (!want || h.fork != k.now.fork[c] || h.end != k.now.end[c])) free(k, c);
        if (!want) continue;
        rows += size_t(k.now.end[c] - k.now.fork[c] + 3) * k.now.parts;
        if (h.fork == kWhole && !(can && take(k, c, k.now.parts))) ++without_;
        if (h.fork == kWhole || h.age < kWait) may[k.now.strand[c]] = 0;
    }
    wanted_ += uint32_t(rows);
}

void SplitHair::added(uint32_t serial, bool settled, const std::vector<Hang*>& hangs) {
    settled_ = settled;
    bool same = serial == serial_ && hangs.size() == added_.size();
    for (size_t p = 0; same && p < hangs.size(); ++p) same = added_[p]->hang == hangs[p];
    if (same) return;
    const bool grown = serial == serial_ && hangs.size() > added_.size();
    if (!grown) {
        for (auto& k : added_) for (uint32_t c = 0; c < k->holds.size(); ++c) free(*k, c);
        added_.clear();
        movingParts_ = 0;
    }
    while (added_.size() < hangs.size()) added_.push_back(std::make_unique<Kind>());
    for (size_t p = 0; p < hangs.size(); ++p) added_[p]->hang = hangs[p];
    serial_ = serial;
}

void SplitHair::frame(StrandSim& sim, const See& see, float seconds) {
    const uint32_t S = sim.layout().strands;
    real_ = std::clamp(seconds, 0.0f, 0.25f);
    sinceAsk_ += real_;
    parts_ = see.parts;
    if (planned_) {
        planned_ = false;
        sliders_.uneven = -1.0f;
    }

    const bool slid = std::fabs(see.sliders.uneven - sliders_.uneven) > 1e-4f || std::fabs(see.sliders.thin - sliders_.thin) > 1e-4f;
    if (slid) {
        sliders_ = see.sliders;
        for (Carriers* c : {&main_.now, &main_.next}) if (c->n) tablesMain(sim, sliders_, look, *c);
    }
    for (size_t p = 0; p < added_.size(); ++p) {
        Kind& k = *added_[p];
        const uint32_t v = k.hang->uvVersion();
        if (!slid && k.length == v) continue;
        k.length = v;
        for (Carriers* c : {&k.now, &k.next}) if (c->n) tablesRibbons(*k.hang, uint32_t(p), sliders_, look, *c);
    }
    const uint8_t* const seen = unseen_ || !see.shown || seconds > 0.5f ? none_.data() : nullptr;
    may_.assign(S, 1);
    uint32_t most = 0;
    Sight sight = see.sight;
    sight.width = main_.now.width;
    const auto move = [&](Kind& k) {
        if (k.next.n || k.now.n) moveOver(k.now, k.numbers, k.next, k.nextNumbers, opening_, k.draws.data(), seen, may_.data());
        const uint32_t n = uint32_t(std::count(k.draws.begin(), k.draws.end(), uint8_t(1)));
        if (k.now.width > 0.0f && n > most) { most = n; sight.width = k.now.width; }
    };
    drawsNow(sim, see.cuts, main_.draws);
    move(main_);
    for (auto& k : added_) {
        drawsNow(*k->hang, k->draws);
        move(*k);
    }
    if (see.whole && see.whole->size() == S)
        for (uint32_t s = 0; s < S; ++s) if ((*see.whole)[s] && main_.draws[s]) may_[s] = 0;
    {
        size_t mains = 0, ribbons = 0;
        const auto counts = [&](const Kind& k, uint32_t c) { return k.now.fork[c] != kWhole && k.draws[c] && may_[k.now.strand[c]]; };
        for (uint32_t c = 0; c < main_.now.n; ++c) mains += counts(main_, c);
        for (const auto& k : added_) for (uint32_t c = 0; c < k->now.n; ++c) ribbons += counts(*k, c);
        few_ = ribbons * 10 > S && mains * (few_ ? 16 : 20) < S;
        if (few_) for (uint32_t c = 0; c < main_.now.n; ++c) if (main_.draws[c]) may_[main_.now.strand[c]] = 0;
    }
    without_ = 0;
    wanted_ = 0;
    if (main_.now.n) seat(main_, may_.data(), true);
    for (auto& k : added_) if (k->now.n) seat(*k, may_.data(), false);
    {
        const size_t per = pages_.empty() ? 1365u * 22u : size_t(pages_[0]->ribbons) * (pages_[0]->points - 2);
        wanted_ = std::clamp(uint32_t((wanted_ + per - 1) / per), 1u, kMostPages);
        if (without_ && !pages_.empty()) wanted_ = std::clamp(uint32_t(pages_.size()) + 1, wanted_, kMostPages);
    }
    if (!see.shown) std::fill(may_.begin(), may_.end(), uint8_t(0));
    opening_.step(real_, main_.now.rank, see.parts < 2 ? 1 : int(main_.now.parts), sight, look, may_.data(), seen);
    if (main_.now.n) {
        main_.widths.step(real_, main_.now, look, main_.draws.data(), seen);
        main_.forks.step(main_.now, opening_, main_.draws.data(), main_.widths);
    }
    for (auto& k : added_)
        if (k->now.n) {
            k->widths.step(real_, k->now, look, nullptr, seen);
            k->forks.step(k->now, opening_, k->draws.data(), k->widths);
        }
    shown_ = see.shown;
    unseen_ = !see.shown;

    off_ = see.parts < 2 && main_.now.parts < 2 && opening_.open == 0 ? off_ + (seen ? 1.0f : real_) : 0.0f;
}

void SplitHair::write(StrandSim& sim, const std::vector<M34>& mats, float* dyn, const WriteGuard* guard, const TangentOut* tan,
                      const ViewInput* view, V3* layerCentres, float* copy) {
    Kind& k = main_;
    handed_ = false;
    if (!k.now.n) {
        sim.write(dyn, guard, tan, view, layerCentres, copy);
        return;
    }
    if (k.made != k.now.revision) {
        k.made = k.now.revision;
        k.drawing.tables(k.now, k.numbers, look, &sim);
    }
    sim.setFork(k.forks.table());
    if (!shown_ || !(opening_.open > 0 || k.drawing.entries() > 0)) {
        sim.write(dyn, guard, tan, view, layerCentres, copy);
        if (!shown_) std::fill(split_.begin(), split_.end(), uint8_t(0));
        return;
    }
    RibbonHand hand = k.drawing.handed.main();
    sim.write(dyn, guard, tan, view, k.drawing.handed.centre.data(), copy, &hand);
    if (layerCentres) std::copy(k.drawing.handed.centre.begin(), k.drawing.handed.centre.end(), layerCentres);
    mainWrite_.read(sim, mats, view, tan, k.now);
    Light light;
    if (tan) light = {&sim.tangentRest(), tan->bytes, tan->stride, dyn, sim.tangentSnap()};
    Ways ways = copies_ && movingParts_ == k.now.parts ? moving_.strands() : Ways{};
    {
        const Clock c(spent[kDrawMain]);
        k.drawing.draw(mainWrite_, opening_, real_, ways.now ? &ways : nullptr, tan ? &light : nullptr);
    }
    k.lit = tan != nullptr;
    handed_ = true;
    for (size_t s = 0; s < split_.size(); ++s) split_[s] = k.drawing.handed.turn[s].row != 255;
}

const V3* SplitHair::centreOf(size_t part) const {
    if (part >= added_.size()) return nullptr;
    const Kind& k = *added_[part];
    return k.fresh ? k.drawing.handed.centre.data() : nullptr;
}
V3* SplitHair::moveOf(size_t part) {
    if (part >= added_.size() || !added_[part]->fresh) return nullptr;
    return added_[part]->move.data();
}

void SplitHair::showAdded(size_t part, bool visible) {
    if (part >= added_.size()) return;
    Kind& k = *added_[part];
    k.visible = visible;
    if (!k.fresh) return;
    k.fresh = false;
    Ways ways = copies_ && movingParts_ == k.now.parts ? moving_.ribbons(part) : Ways{};
    const Clock c(spent[kDrawAdded]);
    k.drawing.draw(k.write, k.move.data(), opening_, real_, ways.now ? &ways : nullptr, k.light.bytes ? &k.light : nullptr);
    k.lit = k.light.bytes != nullptr;
    k.fed = true;
}

void SplitHair::fillKind(Kind& k, const StrandSim* sim, uint32_t P, const M34* bonesIn, size_t bones, const Look2& tex, bool parallel, bool centres) {
    const Rel* const rel = reinterpret_cast<const Rel*>(bonesIn);
    const uint32_t parts = k.cellParts, n = k.now.n;
    if (parts < 2 || !n || k.drawing.handed.turn.size() != n || k.drawing.handed.centre.size() != size_t(n) * P) return;
    static thread_local std::vector<uint32_t> list;
    list.clear();
    for (uint32_t c = 0; c < n; ++c) if (k.holds[c].fork != kWhole) list.push_back(c);
    const bool uvOk = tex.uv && tex.uv->size() >= size_t(n) * P * 4;
    std::atomic<uint32_t> drawn[kMostPages]{};
    std::atomic<bool> fresh[kMostPages]{};
    spread(parallel, list, [&](uint32_t c) {
        Holds& h = k.holds[c];
        const uint32_t f = h.fork, e = h.end;
        const RibbonTurn& t = k.drawing.handed.turn[c];
        const bool split = centres && t.row == f && k.drawing.firstRow(c) <= f;
        Rel at[64];
        for (uint32_t j = f; j <= e; ++j) {
            if (!sim) { at[j] = rel[0]; continue; }
            const PointSkin& sk = sim->pointSkin()[size_t(c) * P + j];
            if (sk.w[0] == 1.0f && sk.bone[0] < bones) { at[j] = rel[sk.bone[0]]; continue; }
            Rel m{};
            float sum = 0.0f;
            for (int q = 0; q < 4; ++q)
                if (sk.w[q] > 0.0f && sk.bone[q] < bones) {
                    for (int z = 0; z < 4; ++z) m.col[z] = mad(rel[sk.bone[q]].col[z], all(sk.w[q]), m.col[z]);
                    sum += sk.w[q];
                }
            at[j] = sum >= 1e-4f ? m : rel[std::min<size_t>(sim->headBone(), bones - 1)];
        }
        const bool newUv = !h.uv && uvOk;
        for (uint32_t i = 0; i < parts; ++i) {
            const Cell& to = k.cells[size_t(c) * kMaxParts + i];
            Page& p = *pages_[to.page];
            const size_t v0 = (size_t(to.ribbon) * p.points + to.row) * 2;
            float* o = &p.verts[v0 * 4];
            const bool light = k.lit && split && (newUv || !h.was || h.age < kWait || (to.ribbon / 16 + turn_) % kTurns == 0);
            uint8_t change = 0;
            if (split) {
                const uint8_t* bytes = &k.drawing.strip[i].bytes[(k.drawing.rowAt(c) + f - k.drawing.firstRow(c)) * 16];
                for (uint32_t j = f, r = 1; j <= e; ++j, ++r, bytes += 16) {
                    const float* x = k.drawing.corners(i, c, j);
                    float* v = o + r * 8;
                    for (uint32_t q = 0; q < 2; ++q) {
                        const float w = x[q * 4 + 3];
                        _mm_storeu_ps(v + q * 4, point(at[j], x + q * 4));
                        if (light) {
                            uint8_t now[8];
                            uint8_t* was = &p.nbt[(v0 + r * 2 + q) * 8];
                            lightOf(at[j], bytes + q * 8, w, now, v[q * 4 + 3]);
                            if (std::memcmp(now, was, 8) != 0) { std::memcpy(was, now, 8); change |= 1; }
                        } else {
                            v[q * 4 + 3] = turn(at[j], w, unitOf(bytes[q * 8 + 3]), unitOf(bytes[q * 8 + 7])).x;
                        }
                    }
                }
                drawn[to.page].fetch_add(1, std::memory_order_relaxed);
            } else if (centres) {
                for (uint32_t j = f, r = 1; j <= e; ++j, ++r) {
                    const V3& x = k.drawing.handed.centre[size_t(c) * P + j];
                    const float a[3] = {x.x, x.y, x.z};
                    alignas(16) float y[4];
                    _mm_store_ps(y, point(at[j], a));
                    std::memcpy(o + r * 8, y, 12);
                    std::memcpy(o + r * 8 + 4, y, 12);
                }
            } else {
                for (uint32_t r = 0; r < to.rows; ++r) std::memcpy(o + r * 8 + 4, o + r * 8, 12);
            }

            const auto end = [&](uint32_t row, uint32_t by) {
                float* a = o + row * 8;
                const float* b = o + by * 8;
                for (int z = 0; z < 3; ++z) a[z] = a[z + 4] = (b[z] + b[z + 4]) * 0.5f;
                a[3] = b[3];
                a[7] = b[7];
                if (change) std::memcpy(&p.nbt[(v0 + row * 2) * 8], &p.nbt[(v0 + by * 2) * 8], 16);
            };
            end(0, 1);
            end(to.rows - 1u, to.rows - 2u);
            if (newUv) {
                for (uint32_t r = 0; r < to.rows; ++r) {
                    const uint32_t j = std::clamp(f + r, f + 1, e + 1) - 1;
                    const size_t from = (size_t(c) * P + j) * 2;
                    const float* a = &(*tex.uv)[from * 2];
                    for (uint32_t q = 0; q < 2; ++q) {
                        const float s = float(i + q) / float(parts);
                        p.uv[(v0 + r * 2 + q) * 2] = a[0] + (a[2] - a[0]) * s;
                        p.uv[(v0 + r * 2 + q) * 2 + 1] = a[1] + (a[3] - a[1]) * s;
                        p.col[v0 + r * 2 + q] = tex.col && tex.col->size() > from + 1 ? (*tex.col)[from + (s > 0.5f ? 1 : 0)]
                                                : tex.colOne && tex.colOne->size() > c ? (*tex.colOne)[c] : 0xFFFFFFFFu;
                    }
                }
                change |= 2;
                fresh[to.page].store(true, std::memory_order_relaxed);
            }
            if (change) std::atomic_ref<uint8_t>(p.dirty[to.ribbon]).fetch_or(change, std::memory_order_relaxed);
        }
        if (uvOk) h.uv = true;
        h.was = split;
        if (h.uv && h.age < kWait) ++h.age;
    });
    for (size_t p = 0; p < pages_.size(); ++p) {
        pages_[p]->drawn += drawn[p].load();
        if (fresh[p].load()) ++pages_[p]->version;
    }
}

void SplitHair::fill(const StrandSim& sim, const std::vector<M34>& mats, const M34& bone, const std::vector<M34>& addedBone,
                     const Look2& tex, const std::vector<Look2>& addedLook, bool parallel) {
    ++turn_;
    strips_ = 0;
    for (auto& p : pages_) p->drawn = 0;
    M3 back;
    if (pages_.empty() || !invertLinear(bone, back)) return;
    const V3 origin{bone.m[0][3], bone.m[1][3], bone.m[2][3]};
    static_assert(sizeof(Rel) == 64);
    static std::vector<Rel> rel;
    rel.resize(std::max<size_t>(mats.size(), 1));
    for (size_t b = 0; b < mats.size(); ++b) rel[b] = relOf(back, origin, mats[b]);
    std::optional<Clock> clock(std::in_place, spent[kFillMain]);
    fillKind(main_, &sim, sim.layout().points, reinterpret_cast<const M34*>(rel.data()), mats.size(), tex, parallel, handed_);
    clock.emplace(spent[kFillAdded]);
    for (size_t a = 0; a < added_.size(); ++a) {
        Kind& k = *added_[a];
        if (a >= addedBone.size() || a >= addedLook.size() || !k.now.n) continue;
        if (k.uvSeen != k.hang->uvVersion()) {
            k.uvSeen = k.hang->uvVersion();
            for (Holds& h : k.holds) h.uv = false;
        }
        const Rel r = relOf(back, origin, addedBone[a]);
        fillKind(k, nullptr, k.now.rows, reinterpret_cast<const M34*>(&r), 1, addedLook[a], parallel, k.visible && k.fed);
    }
    for (auto& p : pages_) strips_ += p->drawn;
}

void SplitHair::queue(StrandSim& sim) {
    std::vector<SplitSim::Added> plans;
    std::vector<const uint8_t*> draws;
    std::vector<uint32_t> given{main_.now.revision, main_.now.parts};
    hangs_.clear();
    for (auto& p : added_) {
        Kind& k = *p;
        hangs_.push_back(k.hang);
        k.busy = false;
        k.written = false;
        if (k.now.n && k.now.n == k.hang->strands()) {
            if (k.made != k.now.revision) {
                k.made = k.now.revision;
                if (k.drawing.tables(k.now, k.numbers, look, nullptr)) k.fed = false;
            }
            k.move.resize(size_t(k.now.n) * k.now.rows);
            k.hand = k.drawing.handed.ribbons();
            k.hang->setFork(k.forks.table());
            k.busy = shown_ && (opening_.open > 0 || k.drawing.entries() > 0);
        } else {
            k.hang->setFork(nullptr);
        }
        if (!k.busy) k.fed = false;
        given.push_back(k.now.revision);
        plans.push_back({k.now.n ? &k.now : nullptr, k.now.n ? &k.numbers : nullptr});
        draws.push_back(k.draws.data());
    }
    if (main_.now.n && main_.now.parts > 1) {
        if (movingParts_ != main_.now.parts) {
            movingParts_ = main_.now.parts;
            moving_.attach(int(movingParts_));
            given_.clear();
        }
        if (given_ != given) {
            given_ = given;
            moving_.plan(main_.now, main_.numbers, plans, look);
        }
        moving_.open(opening_, main_.draws.data(), draws);
        copies_ = shown_ ? moving_.copies() : 0;
    } else {
        copies_ = 0;
    }
    const Wish wish{parts_ < 2 ? 1 : parts_, serial_, sim.headFixVersion(), added_.size(), sim.hasHelmetFit()};
    if (!asked_ && settled_ && !(wish == wish_) && (wish.parts != wish_.parts || sinceAsk_ > 0.5f)) {
        wish_ = wish;
        asked_ = true;
        sinceAsk_ = 0.0f;
    }
}

void SplitHair::stepMain(StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in) {
    if (!copies_) { sim.step(mats, dt, p, in); return; }
    { const Clock c(spent[kBegin]); moving_.begin(sim, hangs_); }
    uint32_t side[kMaxParts];
    std::iota(side, side + kMaxParts, 0u);
    const auto one = [&](uint32_t i) {
        const Clock c(spent[i ? kSideCopy : kSideMain], i < 2);
        if (i == 0) sim.step(mats, dt, p, in);
        else moving_.step(i - 1, mats, dt, p, in);
    };
    if (p.parallel) std::for_each(std::execution::par, side, side + copies_ + 1, one);
    else std::for_each(side, side + copies_ + 1, one);
}

void SplitHair::stepAdded(size_t part, Hang& hang, const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp,
                          const HangParams& p, const FrameInput& in, const HangPose& pose) {
    if (!copies_) { hang.step(sim, mats, dt, sp, p, in, pose); return; }
    uint32_t side[kMaxParts];
    std::iota(side, side + kMaxParts, 0u);
    const auto one = [&](uint32_t i) {
        if (i == 0) hang.step(sim, mats, dt, sp, p, in, pose);
        else moving_.stepHang(i - 1, part, sim, mats, dt, sp, p, in, pose);
    };
    if (sp.parallel) std::for_each(std::execution::par, side, side + copies_ + 1, one);
    else std::for_each(side, side + copies_ + 1, one);
}

const RibbonHand* SplitHair::hand(size_t part) {
    return part < added_.size() && added_[part]->busy ? &added_[part]->hand : nullptr;
}

void SplitHair::written(size_t part, const Hang& hang, const HangPose& pose, const layers::ShapeOut& out) {
    if (part >= added_.size()) return;
    Kind& k = *added_[part];
    k.write.read(hang, pose, out);
    std::fill(k.move.begin(), k.move.end(), V3{});
    k.light = {};
    if (out.tanRest) k.light = {out.tanRest, out.tan.bytes, out.tan.stride, out.dyn4, out.snap};
    k.written = k.fresh = true;
}

void SplitHair::finish(const StrandSim& sim, float seconds) {
    if (copies_) {
        std::vector<const Handed*> handed;
        for (auto& k : added_) handed.push_back(k->written ? &k->drawing.handed : nullptr);
        const Clock c(spent[kEnd]);
        moving_.end(sim, handed, seconds);
    }
    if (asked_) {
        asked_ = false;
        plan(sim);
        planned_ = true;
    }
}

void SplitHair::plan(const StrandSim& sim) {
    const auto t0 = std::chrono::steady_clock::now();
    HangInit init;
    init.sim = &sim;
    init.skinToHead = skinToHead_;
    init.marks = marks_;
    HangEval judged;
    const bool ok = Hang::evaluate(init, HangParams{}, judged);
    const int parts = ok ? wish_.parts : 1;
    planMain(sim, judged, kept_, parts, look, main_.next, main_.nextNumbers);
    tablesMain(sim, sliders_, look, main_.next);
    for (size_t p = 0; p < added_.size(); ++p) {
        Kind& k = *added_[p];
        planRibbons(sim, *k.hang, uint32_t(p), parts, look, k.next, k.nextNumbers);
        tablesRibbons(*k.hang, uint32_t(p), sliders_, look, k.next);
    }
    planMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void SplitHair::leave(StrandSim& sim) {
    sim.setFork(nullptr);
    for (auto& k : added_) k->hang->setFork(nullptr);
    pages_.clear();
}

bool SplitHair::placeOf(int part, uint32_t c, uint32_t i, uint32_t& page, uint32_t& firstVertex, uint32_t& rows, uint32_t& fork) const {
    const Kind& k = part < 0 ? main_ : *added_[size_t(part)];
    if (c >= k.holds.size() || i >= k.cellParts || k.holds[c].fork == kWhole) return false;
    const Cell& at = k.cells[size_t(c) * kMaxParts + i];
    page = at.page;
    firstVertex = (at.ribbon * pages_[at.page]->points + at.row) * 2;
    rows = at.rows;
    fork = k.holds[c].fork;
    return true;
}

std::string SplitHair::stats() const {
    const auto count = [](const Kind& k) { return std::count_if(k.now.fork.begin(), k.now.fork.end(), [](uint8_t f) { return f != kWhole; }); };
    size_t ribbons = 0;
    for (const auto& k : added_) ribbons += size_t(count(*k));
    return std::format("split ends: {} parts, {} strands and {} added strands may split, {} open now, {} strips drawn in {} shape(s), {} without a place, {} "
                       "copies solved, camera {:.0f} units, planned in {:.1f} ms",
                       main_.now.parts, count(main_), ribbons, opening_.open, strips_, pages_.size(), without_, copies_, opening_.used, planMs_);
}

}
