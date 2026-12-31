// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "gpu_fibers.h"
#include <array>
#include <cmath>

namespace hsp::gpu {
struct StrandMaterial {
    using View = ID3D11ShaderResourceView;
    ComPtr<View> color, normal, emptyFlow;
    bool triedFlow=false;
    View* noAtlasFlow(ID3D11DeviceContext* ctx) {
        if(triedFlow)return emptyFlow.Get();
        triedFlow=true;
        ComPtr<ID3D11Device> device;
        ctx->GetDevice(&device);
        if(!device)return nullptr;
        D3D11_TEXTURE2D_DESC d{};
        d.Width=d.Height=d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
        d.Usage=D3D11_USAGE_IMMUTABLE;
        d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        const unsigned zero=0;
        D3D11_SUBRESOURCE_DATA initial{&zero,4,0};
        ComPtr<ID3D11Texture2D> tex;
        if(FAILED(device->CreateTexture2D(&d,&initial,&tex)))return nullptr;
        if(FAILED(device->CreateShaderResourceView(tex.Get(),nullptr,emptyFlow.ReleaseAndGetAddressOf())))return nullptr;
        return emptyFlow.Get();
    }
    static constexpr unsigned W = 192, finishRows = 96, H = 2 * finishRows;
    static unsigned byte(float x) { return unsigned(std::clamp(x + .5f, 0.f, 255.f)); }
    static unsigned rgba(float r, float g, float b, float a) {
        return byte(r) | byte(g) << 8 | byte(b) << 16 | byte(a) << 24;
    }
    static bool make(ID3D11Device* device, bool bump, ComPtr<View>& out, const std::array<float,3>& pigment, bool cs=false) {
        const bool tint = !bump;
        const float peak = std::max(1.f, std::max(pigment[0], std::max(pigment[1], pigment[2])));
        const float knee = std::min(1.12f, 223.f / peak);
        const float headroom = std::min(1.62f, 255.f / peak) - knee;
        std::vector<unsigned> data(W * H);
        for (unsigned j = 0; j < H; ++j) {
            const float row = (float(j) + .5f) / finishRows;
            const float reflection = std::max(row - 1.f, 0.f);
            const float rough = row < 1.f ? row : 2.f-row;
            for (unsigned i = 0; i < W; ++i) {
                const float u = (float(i) + .5f) / W;

                const float light = .30f + 1.50f * u;
                if (tint) {
                    const float excess = std::max(0.f, light - knee);
                    const float gain = std::min(light, knee) + headroom * (1.f - std::exp(-excess / headroom));
                    const float shine = reflection * (.16f + .84f * std::min(1.42f, gain));
                    data[j * W + i] = rgba(pigment[0]*gain + (cs?105.f:65.f)*shine, pigment[1]*gain + (cs?105.f:80.f)*shine,
                                           pigment[2]*gain + (cs?105.f:106.f)*shine, 255.f);
                } else {
                    const float a = 11.f * rough + 3.4f * u;
                    const float ridge = (2.6f + 3.2f * rough) * std::sin(a) + 1.4f * std::sin(2.35f * a + u);
                    const float tilt = (1.6f + 2.7f * rough) * std::cos(9.5f * rough - 2.f * u);
                    const float s = std::clamp((u - .69f) * 3.23f, 0.f, 1.f);
                    const float polish = (.15f + .85f * (1.f - rough) * (1.f - .55f * rough)) *
                                         (1.6f + 1.95f * u + 3.45f * s * s);
                    const float direct = reflection * (8.f + 24.f * u);
                    data[j * W + i] = rgba(127.5f + ridge, 127.5f + tilt, 255.f, polish + direct);
                }
            }
        }
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = W; desc.Height = H; desc.MipLevels = 1; desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1; desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA initial{ data.data(), W * 4u, 0 };
        ComPtr<ID3D11Texture2D> tex;
        return SUCCEEDED(device->CreateTexture2D(&desc, &initial, &tex)) &&
               SUCCEEDED(device->CreateShaderResourceView(tex.Get(), nullptr, out.ReleaseAndGetAddressOf()));
    }
    bool init(ID3D11DeviceContext* ctx, std::array<float,3> pigment = {141.f,121.f,110.f}, bool cs=false) noexcept try {
        if (!ctx) return false;
        for (float& channel : pigment) {
            if (!std::isfinite(channel)) return false;
            channel = std::clamp(channel, 0.f, 255.f);
        }
        ComPtr<ID3D11Device> device;
        ctx->GetDevice(&device);
        ComPtr<View> diffuse, bump;
        if (!device || !make(device.Get(), false, diffuse, pigment, cs) || !make(device.Get(), true, bump, pigment)) return false;
        color.Swap(diffuse);
        normal.Swap(bump);
        return true;
    } catch (...) { return false; }
};
struct ScopedStrandMaterial {
    using View = ID3D11ShaderResourceView;
    ID3D11DeviceContext* ctx;
    View* old[2]{};
    ComPtr<View> savedFlow;
    bool applied = false, normalApplied = false;
    explicit ScopedStrandMaterial(ID3D11DeviceContext* c, bool inspect = true) : ctx(c) {
        if (c && inspect) c->PSGetShaderResources(0, 2, old);
    }
    bool matches(View* source, View* bump, bool lit) const {
        return source && old[0] == source && (!lit || !old[1] || old[1] == bump);
    }
    View* texture2D() const {
        if (!old[0]) return nullptr;
        D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
        old[0]->GetDesc(&desc);
        return desc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2D ? old[0] : nullptr;
    }
    bool apply(const StrandMaterial* mat, View* source, View* bump, bool lit) {
        if (applied || !mat || !mat->color || !mat->normal || !matches(source, bump, lit)) return false;
        normalApplied = lit && old[1] && old[1] == bump;
        View* srv[] = {mat->color.Get(), mat->normal.Get()};
        ctx->PSSetShaderResources(0, normalApplied ? 2u : 1u, srv);
        applied = true;
        return true;
    }
    ScopedStrandMaterial(ID3D11DeviceContext* c, const StrandMaterial* mat, View* source, View* bump, bool lit)
        : ScopedStrandMaterial(c, mat != nullptr) {
        apply(mat, source, bump, lit);
    }
    bool useFiberAxis(StrandMaterial& mat, View* expected) {
        if(!applied || !expected || savedFlow)return false;
        ComPtr<View> bound;
        ctx->PSGetShaderResources(9,1,bound.GetAddressOf());
        if(bound.Get()!=expected)return false;
        auto* replacement=mat.noAtlasFlow(ctx);
        if(!replacement)return false;

        savedFlow.Swap(bound);
        ctx->PSSetShaderResources(9,1,&replacement);
        return true;
    }
    void restore() {
        if(savedFlow){
            auto* prior=savedFlow.Get();
            ctx->PSSetShaderResources(9,1,&prior);
            savedFlow.Reset();
        }
        if (applied) ctx->PSSetShaderResources(0, normalApplied ? 2u : 1u, old);
        applied=false;
    }
    ~ScopedStrandMaterial() {
        restore();
        for (auto* view : old) if (view) view->Release();
    }
    ScopedStrandMaterial(const ScopedStrandMaterial&) = delete;
    ScopedStrandMaterial& operator=(const ScopedStrandMaterial&) = delete;
};
}
