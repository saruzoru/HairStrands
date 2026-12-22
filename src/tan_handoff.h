// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hs::tanq {
using ReleaseFn = void (*)(void*);

struct Packet {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> verts;
    std::vector<std::uint8_t> bytes;
    std::uint32_t stride = 0;
    std::uint64_t serial = 0;
    void clear() { verts.clear(); bytes.clear(); }
    bool empty() const { return verts.empty(); }
};

struct PublishStats {
    std::uint32_t runs = 0;
    std::size_t bytes = 0;
    bool merged = false;
};

class Queue {
public:
    Queue(void* target, ReleaseFn release) : target_(target), release_(release) {}
    ~Queue();
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    PublishStats publish(const std::uint8_t* data, std::uint32_t stride, std::uint32_t count, std::uint32_t per,
                         std::uint8_t* dirty, std::uint32_t units, std::uint32_t maxRuns);
    void* target() const { return target_; }

private:
    friend struct Access;
    std::mutex prodMx_;
    Packet build_, stale_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> runs_;
    std::uint64_t serial_ = 0;
    Packet pending_;
    bool closed_ = false;
    Packet taken_;
    void* const target_;
    const ReleaseFn release_;
    bool released_ = false;
};

std::shared_ptr<Queue> Open(void* target, ReleaseFn release);

void Close(Queue& q);

struct Readback {
    Readback(void* s, ReleaseFn r) : src(s), release(r) {}
    ~Readback();
    Readback(const Readback&) = delete;
    Readback& operator=(const Readback&) = delete;
    void* const src;
    const ReleaseFn release;
    std::vector<std::uint8_t> bytes;
    std::string why;
    std::atomic<int> state{0};
};
std::shared_ptr<Readback> RequestReadback(void* src, ReleaseFn release);

using UploadFn = std::function<bool(void*, std::uint32_t, const std::uint8_t*, std::uint32_t, std::uint64_t)>;

using ReadFn = std::function<bool(void*, std::vector<std::uint8_t>&, std::string&)>;

struct FlushStats {
    std::size_t bytes = 0;
    std::uint32_t packets = 0, ranges = 0, dropped = 0, readbacks = 0, released = 0;
};

FlushStats Flush(const UploadFn& upload, const ReadFn& read);

FlushStats Drain(Queue& q, const UploadFn& upload);

struct Counters {
    std::uint64_t bytes = 0, packets = 0, ranges = 0, dropped = 0, readbacks = 0;
    std::uint64_t flushes = 0, busyFlushes = 0;
    std::uint64_t published = 0, merged = 0;
    std::size_t open = 0;
};
Counters TakeCounters();
std::size_t OpenQueues();

}
