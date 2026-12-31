// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include <d3d11.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hsp::gpu {
using Microsoft::WRL::ComPtr;
struct Joint { float m[3][4]; };
struct Seed {
    uint32_t joint[4]; float weights[4]; float uv[4]; float normal[4];
    uint32_t color[2]={0xffffffffu,0xffffffffu};
    float spread=1.f,patch=1.f;
    float wisp[4]{};
};
struct Style {
    unsigned followers=8;
    bool smooth=true, taper=true, density=true, adaptive=true;
    float wet=0;
    bool helmet=false,joined=false,fine=false,page=false,material=false;
    float flyaway=.10f, messiness=.71f;
    float coarseness=.55f;
    float grain=1.f, lengthWaves=1.f;
    float sheen=1.f, highlight=1.f, luster=1.f, rimLight=1.f;
};
struct Params {
    uint32_t strands, samples, count, points;
    uint32_t followers, taper, density, carrier;
    float eye[3], pixel;
    float light[3], width;
    Joint toSkin;
    float wet=0;
    uint32_t extension=0,helmet=0,joined=0;
    uint32_t material=0;
    float flyaway=.10f, messiness=.71f;
    float coarseness=.55f;
    float grain=0.f, atlasMean=0.f, lengthWaves=1.f;
    uint32_t scalpGuides=0;
    float keyLight[3]{}, sheen=0.f;
    float highlight=0.f, luster=0.f, rimLight=0.f;
    uint32_t sunChroma=0;
};
static_assert(sizeof(Seed)==96 && sizeof(Params)==192 && sizeof(Joint)==48);
struct Detail { unsigned followers=0, points=0; };
inline Detail Quality(Style s, unsigned samples, bool player, float distance, Detail last={}) {
    unsigned f=s.followers==2 || s.followers==4 || s.followers==12 ? s.followers : 8;
    if (!player) f=std::min(f,4u);
    if (s.adaptive) {
        const bool distant=distance>(last.followers==2?154.f:178.f);
        const bool medium=distance>(last.followers && last.followers<=4?63.f:76.f);
        if (distant) f=2;
        else if (medium) f=std::min(f,4u);
    }
    return {f,s.smooth?(samples-1)*(f>4?3u:2u)+1:samples};
}
struct Geometry {
    ComPtr<ID3D11Buffer> positions,attributes,indices;
    unsigned vertices=0,indexCount=0,scalpIndices=0;
};
struct Overlay {
    ComPtr<ID3D11ShaderResourceView> positions,previous,attributes;
    ComPtr<ID3D11ShaderResourceView> diffuse,scalpDiffuse;
    ComPtr<ID3D11Buffer> indices;
    unsigned indexCount=0,points=0,group=0,carrier=0,scalpIndices=0;
    void Draw(ID3D11DeviceContext* ctx, unsigned slot) const {
        if (!scalpIndices || !scalpDiffuse) {
            ctx->DrawIndexed(indexCount,0,0);
            return;
        }
        const auto first=indexCount-scalpIndices;
        if (first) ctx->DrawIndexed(first,0,0);
        ctx->PSSetShaderResources(slot,1,scalpDiffuse.GetAddressOf());
        ctx->DrawIndexed(scalpIndices,first,0);
    }
};
struct Program;
struct AtlasPigment {
    enum class State { pending, available, unavailable };
    ComPtr<ID3D11ShaderResourceView> source;
    ComPtr<ID3D11Buffer> staging;
    State state=State::unavailable;
    std::array<float,3> rgb{};
    State sample(ID3D11DeviceContext*,ID3D11ShaderResourceView*) noexcept;
};
class Fibers {
public:
    Fibers();
    ~Fibers();
    Fibers(const Fibers&)=delete;
    Fibers& operator=(const Fibers&)=delete;
    bool Init(ID3D11DeviceContext*,const std::vector<Seed>&,unsigned boneCount,std::string& reason);
    bool Generate(ID3D11DeviceContext*,const Params&,const float* dynamic,const Joint* matrices,std::string& reason,
                  const uint8_t* attributes=nullptr,bool resetHistory=false,ID3D11ShaderResourceView* atlas=nullptr);
    bool RepackAtlas(ID3D11DeviceContext*,bool hairTint) noexcept;
    bool ReadOverlay(ID3D11DeviceContext*,bool motion,Overlay&);
    void ReleaseHistory();
    const Geometry& Get() const;
private:
    std::unique_ptr<Program> impl;
};
}
