// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "tan_handoff.h"
#include "strand_sim.h"

#include <algorithm>

namespace hs::tanq {
namespace {
std::mutex& Mx() {
    static auto* m = new std::mutex();
    return *m;
}
std::vector<std::shared_ptr<Queue>>& Registry() {
    static auto* v = new std::vector<std::shared_ptr<Queue>>();
    return *v;
}
std::vector<std::shared_ptr<Readback>>& Requests() {
    static auto* v = new std::vector<std::shared_ptr<Readback>>();
    return *v;
}
std::mutex& ConsumerMx() {
    static auto* m = new std::mutex();
    return *m;
}

struct Totals {
    std::atomic<std::uint64_t> bytes{0}, packets{0}, ranges{0}, dropped{0}, readbacks{0}, flushes{0}, busyFlushes{0},
        published{0}, merged{0};
};
Totals& T() {
    static auto* t = new Totals();
    return *t;
}

}

struct Access {
    static Packet& Pending(Queue& q) { return q.pending_; }
    static Packet& Taken(Queue& q) { return q.taken_; }
    static bool& Closed(Queue& q) { return q.closed_; }

    static void Upload(Queue& q, const Packet& p, const UploadFn& upload, FlushStats& st) {
        if (p.empty()) return;
        std::size_t off = 0;
        bool ok = true;
        for (const auto& [v0, v1] : p.verts) {
            const std::size_t len = std::size_t(v1 - v0) * p.stride;
            if (len && !(upload && upload(q.target_, std::uint32_t(std::size_t(v0) * p.stride), p.bytes.data() + off, std::uint32_t(len), p.serial)))
                ok = false;
            else st.bytes += len;
            off += len;
            ++st.ranges;
        }
        ++st.packets;
        if (!ok) ++st.dropped;
    }
    static void Release(Queue& q) {
        if (q.released_) return;
        q.released_ = true;
        if (q.target_ && q.release_) q.release_(q.target_);
    }
};

Queue::~Queue() { Access::Release(*this); }

PublishStats Queue::publish(const std::uint8_t* data, std::uint32_t stride, std::uint32_t count, std::uint32_t per,
                            std::uint8_t* dirty, std::uint32_t units, std::uint32_t maxRuns) {
    PublishStats st;
    std::lock_guard pl(prodMx_);
    if (!dirty || !units) return st;
    bool closed = false;
    {
        std::lock_guard lk(Mx());
        closed = closed_;
        if (!closed && !pending_.empty()) {
            std::swap(pending_, stale_);
            st.merged = true;
        }
    }
    if (closed || !data || !stride || !per) {
        std::fill(dirty, dirty + units, std::uint8_t(0));
        return st;
    }
    if (st.merged) {
        for (const auto& [v0, v1] : stale_.verts) {
            const std::uint32_t u1 = std::min<std::uint32_t>(units, std::uint32_t((std::uint64_t(v1) + per - 1) / per));
            for (std::uint32_t u = v0 / per; u < u1; ++u) dirty[u] = 1;
        }
        stale_.clear();
    }
    hs::dirtyRuns(dirty, units, maxRuns, runs_);
    build_.clear();
    build_.stride = stride;
    for (const auto& [a, b] : runs_) {
        const std::uint32_t v0 = std::uint32_t(std::min<std::uint64_t>(std::uint64_t(a) * per, count));
        const std::uint32_t v1 = std::uint32_t(std::min<std::uint64_t>(std::uint64_t(b) * per, count));
        if (v1 <= v0) continue;
        build_.verts.emplace_back(v0, v1);
        const std::uint8_t* src = data + std::size_t(v0) * stride;
        build_.bytes.insert(build_.bytes.end(), src, src + std::size_t(v1 - v0) * stride);
    }
    std::fill(dirty, dirty + units, std::uint8_t(0));
    if (build_.empty()) return st;
    build_.serial = ++serial_;
    st.runs = std::uint32_t(build_.verts.size());
    st.bytes = build_.bytes.size();
    {
        std::lock_guard lk(Mx());
        std::swap(pending_, build_);
    }
    T().published.fetch_add(1, std::memory_order_relaxed);
    if (st.merged) T().merged.fetch_add(1, std::memory_order_relaxed);
    return st;
}

std::shared_ptr<Queue> Open(void* target, ReleaseFn release) {
    auto q = std::make_shared<Queue>(target, release);
    std::lock_guard lk(Mx());
    Registry().push_back(q);
    return q;
}

void Close(Queue& q) {
    std::lock_guard lk(Mx());
    Access::Closed(q) = true;
}

Readback::~Readback() {
    if (src && release) release(src);
}

std::shared_ptr<Readback> RequestReadback(void* src, ReleaseFn release) {
    auto r = std::make_shared<Readback>(src, release);
    std::lock_guard lk(Mx());
    Requests().push_back(r);
    return r;
}

FlushStats Flush(const UploadFn& upload, const ReadFn& read) {
    FlushStats st;
    std::lock_guard cl(ConsumerMx());
    static auto& work = *new std::vector<std::shared_ptr<Queue>>();
    std::vector<std::shared_ptr<Readback>> reads;
    {
        std::lock_guard lk(Mx());
        work = Registry();
        for (auto& q : work) std::swap(Access::Pending(*q), Access::Taken(*q));
        reads.swap(Requests());
    }
    for (auto& q : work) {
        Access::Upload(*q, Access::Taken(*q), upload, st);
        Access::Taken(*q).clear();
    }
    for (auto& r : reads) {
        std::vector<std::uint8_t> out;
        std::string why;
        const bool ok = r->src && read && read(r->src, out, why);
        if (ok) r->bytes = std::move(out);
        else r->why = why.empty() ? std::string("no readback") : why;
        r->state.store(ok ? 1 : 2, std::memory_order_release);
        ++st.readbacks;
    }
    std::vector<std::shared_ptr<Queue>> dead;
    {
        std::lock_guard lk(Mx());
        auto& reg = Registry();
        for (auto it = reg.begin(); it != reg.end();) {
            if (Access::Closed(**it) && Access::Pending(**it).empty()) {
                dead.push_back(std::move(*it));
                it = reg.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& q : dead) {
        Access::Release(*q);
        ++st.released;
    }
    work.clear();
    auto& t = T();
    t.flushes.fetch_add(1, std::memory_order_relaxed);
    if (st.packets) t.busyFlushes.fetch_add(1, std::memory_order_relaxed);
    t.bytes.fetch_add(st.bytes, std::memory_order_relaxed);
    t.packets.fetch_add(st.packets, std::memory_order_relaxed);
    t.ranges.fetch_add(st.ranges, std::memory_order_relaxed);
    t.dropped.fetch_add(st.dropped, std::memory_order_relaxed);
    t.readbacks.fetch_add(st.readbacks, std::memory_order_relaxed);
    return st;
}

FlushStats Drain(Queue& q, const UploadFn& upload) {
    FlushStats st;
    std::lock_guard cl(ConsumerMx());
    {
        std::lock_guard lk(Mx());
        std::swap(Access::Pending(q), Access::Taken(q));
    }
    Access::Upload(q, Access::Taken(q), upload, st);
    Access::Taken(q).clear();
    auto& t = T();
    t.bytes.fetch_add(st.bytes, std::memory_order_relaxed);
    t.packets.fetch_add(st.packets, std::memory_order_relaxed);
    t.ranges.fetch_add(st.ranges, std::memory_order_relaxed);
    t.dropped.fetch_add(st.dropped, std::memory_order_relaxed);
    return st;
}

Counters TakeCounters() {
    auto& t = T();
    Counters c;
    c.bytes = t.bytes.exchange(0);
    c.packets = t.packets.exchange(0);
    c.ranges = t.ranges.exchange(0);
    c.dropped = t.dropped.exchange(0);
    c.readbacks = t.readbacks.exchange(0);
    c.flushes = t.flushes.exchange(0);
    c.busyFlushes = t.busyFlushes.exchange(0);
    c.published = t.published.exchange(0);
    c.merged = t.merged.exchange(0);
    c.open = OpenQueues();
    return c;
}

std::size_t OpenQueues() {
    std::lock_guard lk(Mx());
    return Registry().size();
}

}
