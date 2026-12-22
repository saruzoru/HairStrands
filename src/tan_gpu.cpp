// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "tan_gpu.h"

#include <atomic>

namespace hsp::tangpu {
namespace {
ID3D11DeviceContext* Ctx(ID3D11Device** dev = nullptr) {
    auto* r = RE::BSGraphics::Renderer::GetSingleton();
    if (!r) return nullptr;
    if (dev) *dev = reinterpret_cast<ID3D11Device*>(r->GetRuntimeData().forwarder);
    return reinterpret_cast<ID3D11DeviceContext*>(r->GetRuntimeData().context);
}

void ReleaseBuffer(void* p) {
    if (p) static_cast<ID3D11Buffer*>(p)->Release();
}

bool Upload(void* target, std::uint32_t off, const std::uint8_t* bytes, std::uint32_t size, std::uint64_t) {
    auto* ctx = Ctx();
    if (!ctx || !target || !bytes || !size) return false;
    const D3D11_BOX box{off, 0, 0, off + size, 1, 1};
    ctx->UpdateSubresource(static_cast<ID3D11Buffer*>(target), 0, &box, bytes, 0, 0);
    return true;
}

bool Read(void* src, std::vector<std::uint8_t>& out, std::string& why) {
    return ReadBack(static_cast<ID3D11Buffer*>(src), out, why);
}

std::atomic<bool> g_used{false};
std::atomic<unsigned long> g_hookTid{0};

}

void Flush() {
    g_hookTid.store(::GetCurrentThreadId(), std::memory_order_relaxed);
    if (g_used.load(std::memory_order_acquire)) hs::tanq::Flush(Upload, Read);
}

void Drain(hs::tanq::Queue& q) { hs::tanq::Drain(q, Upload); }

std::shared_ptr<hs::tanq::Queue> Open(ID3D11Buffer* target) {
    if (target) target->AddRef();
    auto q = hs::tanq::Open(target, ReleaseBuffer);
    g_used.store(true, std::memory_order_release);
    return q;
}

std::shared_ptr<hs::tanq::Readback> RequestReadback(ID3D11Buffer* vb) {
    if (vb) vb->AddRef();
    auto r = hs::tanq::RequestReadback(vb, ReleaseBuffer);
    g_used.store(true, std::memory_order_release);
    return r;
}

bool ReadBack(ID3D11Buffer* vb, std::vector<std::uint8_t>& out, std::string& why) {
    ID3D11Device* dev = nullptr;
    auto* ctx = Ctx(&dev);
    if (!vb) { why = "no vertex buffer"; return false; }
    if (!ctx || !dev) { why = "no D3D11 device"; return false; }
    D3D11_BUFFER_DESC bd{};
    vb->GetDesc(&bd);
    D3D11_BUFFER_DESC sd = bd;
    sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0;
    ID3D11Buffer* staging = nullptr;
    if (FAILED(dev->CreateBuffer(&sd, nullptr, &staging)) || !staging) { why = "could not create a staging buffer"; return false; }
    ctx->CopyResource(staging, vb);
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &ms))) { staging->Release(); why = "could not read the vertex buffer"; return false; }
    out.assign(static_cast<const std::uint8_t*>(ms.pData), static_cast<const std::uint8_t*>(ms.pData) + bd.ByteWidth);
    ctx->Unmap(staging, 0);
    staging->Release();
    return true;
}

void NotePath(bool queued, unsigned long updateTid, unsigned long renderTid) {
    static std::atomic<bool> now{false}, hook{false};
    if ((queued ? hook : now).exchange(true)) return;
    if (!renderTid) renderTid = g_hookTid.load(std::memory_order_relaxed);
    if (queued)
        spdlog::info("live tangents: uploads from the render hook (update thread {} differs from render thread {}): each frame's changed "
                     "strands are copied out after write() and uploaded at the next render hook call; the tangents trail the positions by "
                     "one frame at most", updateTid, renderTid);
    else
        spdlog::info("live tangents: uploads right after write() (the hair updates on the render thread {})", updateTid);
}

std::string StatsText() {
    const auto c = hs::tanq::TakeCounters();
    if (!c.published && !c.packets && !c.readbacks && !c.open) return {};
    return std::format("live tangents (render hook): {:.0f} KB uploaded per frame ({} of {} hook calls uploaded, {} packets, {} boxes); "
                       "{} frames queued, {} of them merged into the next one (the hook had not taken them), {} dropped (no D3D context); "
                       "{} readbacks, {} queues open",
                       c.busyFlushes ? double(c.bytes) / 1024.0 / double(c.busyFlushes) : 0.0, c.busyFlushes, c.flushes, c.packets, c.ranges,
                       c.published, c.merged, c.dropped, c.readbacks, c.open);
}

}
