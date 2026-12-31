// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "npc_portrait.h"
#include "npc_portrait_draw.h"

#include <d3d11.h>
#include <wrl/client.h>

namespace hsp::portrait {
namespace {
using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;

struct V2 { float x, y; };
struct V4 { float x, y, z, w; };
using ImageFn = void (*)(void*, V2, V2, V2, V4, V4);

ImageFn ImageApi() noexcept {
    const auto mod = GetModuleHandleW(L"SKSEMenuFramework.dll");
    if (!mod) return nullptr;
    const auto version = reinterpret_cast<const char* (*)()>(GetProcAddress(mod, "igGetVersion"));
    const char* id = version ? version() : nullptr;
    if (!id || std::strcmp(id, "1.90.8") != 0) return nullptr;
    return reinterpret_cast<ImageFn>(GetProcAddress(mod, "igImage"));
}

struct Texture {
    ComPtr<ID3D11Texture2D> pixels;
    ComPtr<ID3D11ShaderResourceView> srv;
    ID3D11Device* owner = nullptr;
    int width = 0, height = 0;

    bool Upload(ID3D11Device* dev, ID3D11DeviceContext* ctx, const draw::Bitmap& image) {
        if (owner != dev || width != image.width || height != image.height) {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = static_cast<UINT>(image.width);
            desc.Height = static_cast<UINT>(image.height);
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.Usage = D3D11_USAGE_DYNAMIC;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            ComPtr<ID3D11Texture2D> p;
            ComPtr<ID3D11ShaderResourceView> s;
            if (FAILED(dev->CreateTexture2D(&desc, nullptr, p.GetAddressOf())) ||
                FAILED(dev->CreateShaderResourceView(p.Get(), nullptr, s.GetAddressOf()))) return false;
            pixels = std::move(p);
            srv = std::move(s);
            owner = dev;
            width = image.width;
            height = image.height;
        }
        D3D11_MAPPED_SUBRESOURCE lock{};
        if (FAILED(ctx->Map(pixels.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &lock))) return false;
        auto* p = static_cast<std::uint8_t*>(lock.pData);
        for (int y = 0; y < height; ++y)
            std::memcpy(p + static_cast<std::size_t>(y) * lock.RowPitch,
                        image.rgba.data() + y * width, static_cast<std::size_t>(width) * 4);
        ctx->Unmap(pixels.Get(), 0);
        return true;
    }
};

struct Preview {
    Texture texture;
    draw::Bitmap bitmap;
    std::weak_ptr<const Mesh> source;
    std::uint64_t token{};
    draw::Settings last{};
    Clock::time_point changed{};
    bool valid = false, ready = false;

    bool Show(const View& view, float w, float h, ImageFn image) {
        auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
        if (!renderer) return false;
        auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context);
        if (!ctx) return false;
        ComPtr<ID3D11Device> dev;
        ctx->GetDevice(dev.GetAddressOf());
        if (!dev) return false;
        const auto next = draw::Settings::From(view, w / h);
        const bool same = source.lock() == view.mesh && view.token == token;
        const auto now = Clock::now();
        if (!same || (next != last && now - changed >= std::chrono::milliseconds(48))) {
            source = view.mesh;
            token = view.token;
            changed = now;
            last = next;
            valid = ready = false;
            valid = draw::Render(*view.mesh, next, bitmap);
        }
        if (!valid) return false;
        if (!ready || dev.Get() != texture.owner) {
            ready = texture.Upload(dev.Get(), ctx, bitmap);
            if (!ready) return false;
        }
        image(texture.srv.Get(), {w, h}, {0.f, 0.f}, {1.f, 1.f}, {1.f, 1.f, 1.f, 1.f}, {});
        return true;
    }
};
}

bool Draw(const View& view, float width, float height) noexcept {
    if (!view.mesh || !std::isfinite(width) || !std::isfinite(height) ||
        width < 12.f || height < 12.f || width > 8192.f || height > 8192.f) return false;
    static const auto image = ImageApi();
    if (!image) return false;
    try {
        static Preview cache;
        return cache.Show(view, width, height, image);
    } catch (...) {
        return false;
    }
}
}
