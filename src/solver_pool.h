// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace hs {
class SolverPool {
public:
    using Job = std::function<void(std::size_t)>;
    explicit SolverPool(unsigned threads) {
        threads = std::clamp(threads, 1u, 32u);
        th_.reserve(threads);
        for (unsigned k = 0; k < threads; ++k) th_.emplace_back([this] { loop(); });
    }
    ~SolverPool() {
        {
            std::lock_guard lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_)
            if (t.joinable()) t.join();
    }
    SolverPool(const SolverPool&) = delete;
    SolverPool& operator=(const SolverPool&) = delete;

    unsigned threads() const { return unsigned(th_.size()); }

    bool start(std::size_t n, Job job) {
        if (n == 0) return true;
        {
            std::lock_guard lk(m_);
            if (busy_.load(std::memory_order_acquire) || active_ != 0) return false;
            job_ = std::move(job);
            n_ = n;
            next_.store(0, std::memory_order_relaxed);
            left_.store(n, std::memory_order_relaxed);
            ++gen_;
            t0_ = std::chrono::steady_clock::now();
            busy_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        return true;
    }
    bool busy() const { return busy_.load(std::memory_order_acquire); }

    bool waitIdleFor(std::chrono::milliseconds limit) {
        std::unique_lock lk(m_);
        return idleCv_.wait_for(lk, limit, [this] { return !busy_.load(std::memory_order_acquire); });
    }

    double lastBatchMs() const { return lastMs_.load(std::memory_order_relaxed); }

private:
    void loop() {
        std::uint64_t seen = 0;
        for (;;) {
            std::size_t n = 0;
            {
                std::unique_lock lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;

                if (next_.load(std::memory_order_relaxed) >= n_) continue;
                ++active_;
                n = n_;
            }
            for (;;) {
                const std::size_t i = next_.fetch_add(1, std::memory_order_acq_rel);
                if (i >= n) break;
                job_(i);
                left_.fetch_sub(1, std::memory_order_acq_rel);
            }
            bool done = false;
            {
                std::lock_guard lk(m_);
                --active_;
                if (active_ == 0 && left_.load(std::memory_order_acquire) == 0 && busy_.load(std::memory_order_relaxed)) {
                    lastMs_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count(),
                                  std::memory_order_relaxed);
                    busy_.store(false, std::memory_order_release);
                    done = true;
                }
            }
            if (done) idleCv_.notify_all();
        }
    }

    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, idleCv_;
    Job job_;
    std::size_t n_ = 0;
    std::uint64_t gen_ = 0;
    unsigned active_ = 0;
    bool stop_ = false;
    std::chrono::steady_clock::time_point t0_{};
    std::atomic<std::size_t> next_{0}, left_{0};
    std::atomic<bool> busy_{false};
    std::atomic<double> lastMs_{0.0};
};

inline unsigned SolverPoolThreads(int setting) {
    if (setting > 0) return unsigned(std::min(setting, 16));
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 3 ? std::min(hw - 2u, 4u) : 1u;
}

}
