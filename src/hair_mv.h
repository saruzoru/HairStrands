// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "gpu_fibers.h"

#include <d3d11.h>

#include <cstdint>
#include <string>
#include <vector>

namespace hsp::mv {
extern const char* const kShader;

struct CB {
    float vp[16];
    float vpCur[16];
    float vpPrev[16];
    float cam[4];
    float prm[4];

    float depth[4];

    float dbg[4];
};
static_assert(sizeof(CB) == 256);

struct Mesh {
    std::uint32_t strands = 0, points = 0;
    std::vector<float> uv;
    std::vector<std::uint32_t> boneIdx;
    std::vector<float> weights;
    ID3D11ShaderResourceView* diffuse = nullptr;
    float alphaRef = 0.3f;
    std::uint32_t vertexCount() const { return strands * points * 2; }
};

class Hair {
public:
    Hair() = default;
    Hair(const Hair&) = delete;
    Hair& operator=(const Hair&) = delete;
    ~Hair() { Release(); }
    bool Build(ID3D11Device* dev, const Mesh& m, std::string& err);
    void Release();
    bool Ready() const { return ok_; }

    bool SetUV(ID3D11Device* dev, ID3D11DeviceContext* ctx, const float* uv, std::uint32_t a, std::uint32_t e);

    bool PushVerts(ID3D11DeviceContext* ctx, const float* verts, std::size_t floats);

    bool SetBones(ID3D11Device* dev, ID3D11DeviceContext* ctx, const float* cur, const float* prev, std::uint32_t boneCount);
    int Latest() const { return latest_; }
    std::uint32_t Points() const { return points_; }
    std::uint32_t BoneCount() const { return bones_; }
    float AlphaRef() const { return alphaRef_; }
    std::uint32_t IndexCount() const { return indexCount_; }

    ID3D11ShaderResourceView* UVView() const { return sUV_; }
    ID3D11ShaderResourceView* SkinIdxView() const { return sIdx_; }
    ID3D11ShaderResourceView* SkinWView() const { return sW_; }
    ID3D11Buffer* IndexBuffer() const { return bIndex_; }

private:
    friend class Pass;
    bool ok_ = false;
    std::uint32_t nv_ = 0, points_ = 0, bones_ = 0, boneCap_ = 0, indexCount_ = 0;
    float alphaRef_ = 0.3f;
    int latest_ = -1;
    bool uvOpen_ = false;
    ID3D11Buffer *bUV_ = nullptr, *bIdx_ = nullptr, *bW_ = nullptr, *bIndex_ = nullptr, *bBones_ = nullptr;
    ID3D11ShaderResourceView *sUV_ = nullptr, *sIdx_ = nullptr, *sW_ = nullptr, *sBones_ = nullptr;
    ID3D11Buffer* bVerts_[2]{};
    ID3D11ShaderResourceView* sVerts_[2]{};
    ID3D11ShaderResourceView* diffuse_ = nullptr;
};

struct Frame {
    ID3D11RenderTargetView* rtv = nullptr;
    ID3D11DepthStencilView* depthRO = nullptr;
    ID3D11ShaderResourceView* depthSRV = nullptr;
    bool reverseZ = false;
    CB cb{};
};

struct Item {
    Hair* hair = nullptr;
    gpu::Overlay expanded{};
};

class Pass {
public:
    Pass() = default;
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    ~Pass() { Release(); }

    using CompileFn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT,
                                       ID3DBlob**, ID3DBlob**);
    bool Init(ID3D11Device* dev, CompileFn compile, std::string& err);
    void Release();
    bool Ready() const { return ok_; }

    int Draw(ID3D11DeviceContext* ctx, const Frame& frame, const std::vector<Item>& items);

private:
    bool ok_ = false;
    ID3D11VertexShader* vs_ = nullptr;
    ID3D11PixelShader* ps_ = nullptr;
    ID3D11Buffer* cb_ = nullptr;
    ID3D11BlendState* blend_ = nullptr;
    ID3D11DepthStencilState* dsLE_ = nullptr;
    ID3D11DepthStencilState* dsGE_ = nullptr;
    ID3D11RasterizerState* rs_ = nullptr;
    ID3D11SamplerState* samp_ = nullptr;
};

}
