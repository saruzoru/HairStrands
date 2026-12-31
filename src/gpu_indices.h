// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cstdint>
#include <span>
#include <string>

#if defined(_WIN32)
#include <d3d11.h>
#include <wrl/client.h>

#include <cstring>
#include <utility>
#include <vector>
#endif

namespace hsp::gpu {
inline bool FilterIndices(std::span<std::uint16_t> indices, std::uint32_t vertexCount, std::uint32_t ribbonVerts,
                          std::uint32_t& kept, std::uint32_t& removed, std::string& reason)
{
    kept = removed = 0;
    reason.clear();
    if (!vertexCount || vertexCount > 65536u || ribbonVerts > vertexCount) {
        reason = "Invalid ribbon or shape vertex count";
        return false;
    }
    if (indices.empty() || indices.size() % 3 || indices.size() / 3 > 65535u) {
        reason = "Invalid 16-bit partition triangle count";
        return false;
    }
    std::uint32_t retained = 0;
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
        if (a >= vertexCount || b >= vertexCount || c >= vertexCount) {
            reason = "Out-of-range vertex in triangle " + std::to_string(i / 3);
            return false;
        }
        const bool ribbon = a < ribbonVerts;
        if ((b < ribbonVerts) != ribbon || (c < ribbonVerts) != ribbon) {
            reason = "Mixed ribbon and retained vertices in triangle " + std::to_string(i / 3);
            return false;
        }
        if (!ribbon) ++retained;
    }
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        if (indices[i] < ribbonVerts) indices[i + 1] = indices[i + 2] = indices[i];
    }
    kept = retained;
    removed = static_cast<std::uint32_t>(indices.size() / 3) - retained;
    return true;
}

#if defined(_WIN32)
struct Filter {
    Microsoft::WRL::ComPtr<ID3D11Buffer> source, replacement;
    std::uint32_t kept = 0, removed = 0;
};

inline bool BuildFilter(ID3D11DeviceContext* ctx, ID3D11Buffer* original, std::uint32_t triangles,
                        std::uint32_t vertexCount, std::uint32_t ribbonVerts, Filter& out, std::string& reason)
{
    using Microsoft::WRL::ComPtr;
    reason.clear();
    if (!ctx || !original || ctx->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE) {
        reason = "Missing index buffer or immediate D3D11 context";
        return false;
    }
    if (!triangles || triangles > 65535u || !vertexCount || vertexCount > 65536u || ribbonVerts > vertexCount) {
        reason = "Invalid 16-bit skin partition dimensions";
        return false;
    }
    D3D11_BUFFER_DESC desc{};
    original->GetDesc(&desc);
    const UINT indexCount = triangles * 3u;
    const UINT bytes = indexCount * 2u;
    if (!(desc.BindFlags & D3D11_BIND_INDEX_BUFFER) || desc.ByteWidth != bytes) {
        reason = "Expected an exact " + std::to_string(bytes) + "-byte 16-bit index buffer, got " +
                 std::to_string(desc.ByteWidth) + " bytes with bind flags " + std::to_string(desc.BindFlags);
        return false;
    }
    ComPtr<ID3D11Device> device, owner;
    ctx->GetDevice(device.GetAddressOf());
    original->GetDevice(owner.GetAddressOf());
    if (!device || device.Get() != owner.Get()) {
        reason = "Index buffer and immediate context belong to different devices";
        return false;
    }
    Filter next;
    next.source = original;
    D3D11_BUFFER_DESC stageDesc{};
    stageDesc.ByteWidth = bytes;
    stageDesc.Usage = D3D11_USAGE_STAGING;
    stageDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> stage;
    if (FAILED(device->CreateBuffer(&stageDesc, nullptr, stage.GetAddressOf()))) {
        reason = "Could not allocate index staging buffer";
        return false;
    }
    std::vector<std::uint16_t> indices(indexCount);
    ctx->CopyResource(stage.Get(), original);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(ctx->Map(stage.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        reason = "Could not read index staging buffer";
        return false;
    }
    std::memcpy(indices.data(), mapped.pData, bytes);
    ctx->Unmap(stage.Get(), 0);
    if (!FilterIndices(indices, vertexCount, ribbonVerts, next.kept, next.removed, reason)) return false;
    D3D11_BUFFER_DESC dst{};
    dst.ByteWidth = bytes;
    dst.Usage = D3D11_USAGE_IMMUTABLE;
    dst.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem = indices.data();
    if (FAILED(device->CreateBuffer(&dst, &init, next.replacement.GetAddressOf()))) {
        reason = "Could not allocate filtered index buffer";
        return false;
    }
    out = std::move(next);
    return true;
}
#endif

}
