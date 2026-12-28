// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "render.h"
#include "wet_rules.h"
#include <utility>

#include "hair_mv.h"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <xmmintrin.h>
#include <atomic>
#include <mutex>

namespace hsp::render {
namespace {
std::atomic<float> g_focalPx{0.0f};

using AccumFn = void (*)(RE::BSShaderAccumulator*, std::uint32_t);

struct Vtx { float p[4]; float c[4]; };

struct State {
    bool installed = false;
    std::string why = "not installed yet";
    std::string chain;
    AccumFn orig = nullptr;

    std::mutex m;
    std::vector<float> pts;
    std::vector<float> mob;
    std::vector<float> coat;
    CoatSettings coatCfg;
    std::uint64_t coatSerial = 0;

    bool coatTried = false, coatOk = false;
    ID3D11VertexShader* cvs = nullptr;
    ID3D11PixelShader* cps = nullptr;
    ID3D11Buffer* cpts = nullptr;
    ID3D11ShaderResourceView* csrv = nullptr;
    UINT cptsCap = 0;
    ID3D11Buffer* ccb = nullptr;
    ID3D11BlendState* cblend = nullptr;

    ID3D11PixelShader* cpsFilm = nullptr;
    ID3D11Texture2D* sceneCopy = nullptr;
    ID3D11ShaderResourceView* sSceneCopy = nullptr;
    UINT copyW = 0, copyH = 0;
    DXGI_FORMAT copyFmt = DXGI_FORMAT_UNKNOWN;
    bool filmFailLogged = false, filmLogged = false;
    bool filmGammaLogged = false;
    float tintNow[3] = {1, 1, 1};
    std::vector<float> cbuf;
    std::uint64_t coatDraws = 0;
    std::vector<std::uint64_t> seenPasses;

    CoatMesh mesh;
    bool meshBuilt = false, meshOk = false;
    ID3D11ShaderResourceView* diffuse = nullptr;
    std::vector<float> frameVerts, frameBones;
    bool frameReady = false;
    bool coatFresh = false;
    std::uint32_t drawnFrame = 0;
    ID3D11Buffer *bUV = nullptr, *bIdx = nullptr, *bW = nullptr, *bVerts = nullptr, *bBones = nullptr, *bCoat = nullptr, *bIndex = nullptr;
    ID3D11ShaderResourceView *sUV = nullptr, *sIdx = nullptr, *sW = nullptr, *sVerts = nullptr, *sBones = nullptr, *sCoat = nullptr;
    ID3D11SamplerState* csamp = nullptr;
    UINT indexCount = 0;

    std::vector<float> extPts;
    int coatCall = 0;
    float coatOx = 0, coatOy = 0;
    float coatMaxNow = 0;

    ID3D11Resource* entryDepthTex = nullptr;
    ID3D11DepthStencilView* entryRO = nullptr;
    bool entryLogged = false;
    bool entryValid = false;
    std::uint32_t S = 0, P = 0;
    std::uint64_t serial = 0, drawnSerial = 0;
    bool testLines = false;

    bool resTried = false, resOk = false;
    ID3D11VertexShader* vs = nullptr;
    ID3D11PixelShader* ps = nullptr;
    ID3D11InputLayout* il = nullptr;
    ID3D11Buffer* vb = nullptr;
    UINT vbCap = 0;
    ID3D11RasterizerState* rs = nullptr;
    ID3D11DepthStencilState* dsGE = nullptr;
    ID3D11DepthStencilState* dsLE = nullptr;
    std::vector<Vtx> verts;

    bool setupLogged = false;
    int convention = -1;
    float camErr = -1;
    int camChecks = 0;
    bool reverseZ = false;
    std::uint64_t calls = 0, draws = 0, skipNotMain = 0, skipFirst = 0, skipNoData = 0, skipCamera = 0;
    std::string lastNote;
};
State& G() { static State s; return s; }

template <class T> void SafeRelease(T*& p) { if (p) { p->Release(); p = nullptr; } }

bool ReadBytes(std::uintptr_t a, void* out, std::size_t n) {
    __try {
        std::memcpy(out, reinterpret_cast<const void*>(a), n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

std::string ModuleOf(std::uintptr_t a) {
    HMODULE h = nullptr;
    if (!::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                              reinterpret_cast<LPCWSTR>(a), &h) || !h)
        return {};
    wchar_t buf[MAX_PATH]{};
    if (!::GetModuleFileNameW(h, buf, MAX_PATH)) return {};
    return std::filesystem::path(buf).filename().string();
}

std::string FileVersion(const wchar_t* module) {
    HMODULE h = ::GetModuleHandleW(module);
    if (!h) return {};
    wchar_t path[MAX_PATH]{};
    if (!::GetModuleFileNameW(h, path, MAX_PATH)) return "loaded";
    DWORD dummy = 0;
    const DWORD sz = ::GetFileVersionInfoSizeW(path, &dummy);
    if (!sz) return "loaded";
    std::vector<std::uint8_t> buf(sz);
    if (!::GetFileVersionInfoW(path, 0, sz, buf.data())) return "loaded";
    VS_FIXEDFILEINFO* fi = nullptr;
    UINT len = 0;
    if (!::VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&fi), &len) || !fi) return "loaded";
    return std::format("{}.{}.{}.{}", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS),
                       LOWORD(fi->dwFileVersionLS));
}

void Draw();
void (*g_frameCb)() = nullptr;
bool (*g_hookGate)() = nullptr;

void CaptureEntryDepth();
void CaptureViewScale();
void BeginMotionPass();
void DrawMotionVectors();
void DrawHairCoats();
void PrepareExtCoats();

void Thunk(RE::BSShaderAccumulator* a_this, std::uint32_t a_flags) {
    if (g_hookGate && !g_hookGate()) { G().orig(a_this, a_flags); return; }
    CaptureEntryDepth();
    CaptureViewScale();
    G().orig(a_this, a_flags);
    BeginMotionPass();
    if (g_frameCb) g_frameCb();
    PrepareExtCoats();
    Draw();
    DrawHairCoats();
    DrawMotionVectors();
}

struct Clip { float x, y, z, w; };
Clip Project(const DirectX::SimpleMath::Matrix& M, int conv, float x, float y, float z) {
    const float v[4] = {x, y, z, 1.0f};
    float o[4];
    for (int k = 0; k < 4; ++k) {
        o[k] = 0;
        for (int i = 0; i < 4; ++i) o[k] += conv == 0 ? v[i] * M.m[i][k] : M.m[k][i] * v[i];
    }
    return {o[0], o[1], o[2], o[3]};
}

bool CheckCamera(State& g, const DirectX::SimpleMath::Matrix& M, const RE::NiPoint3& posAdjust, const RE::NiPoint3& p) {
    auto* cam = RE::Main::WorldRootCamera();
    if (!cam) return false;
    float sx = 0, sy = 0, sz = 0;
    if (!cam->WorldPtToScreenPt3(p, sx, sy, sz, 1e-5f)) return false;
    float best = 1e9f;
    int bestConv = -1;
    for (int conv = 0; conv < 2; ++conv) {
        const Clip c = Project(M, conv, p.x - posAdjust.x, p.y - posAdjust.y, p.z - posAdjust.z);
        if (!(c.w > 1e-3f)) continue;
        const float u = 0.5f + 0.5f * c.x / c.w, v = 0.5f - 0.5f * c.y / c.w;
        const float e = std::max(std::fabs(u - sx), std::min(std::fabs(v - (1.0f - sy)), std::fabs(v - sy)));
        if (e < best) { best = e; bestConv = conv; }
    }
    ++g.camChecks;
    g.camErr = best;
    if (bestConv < 0 || best > 0.03f) {
        if (g.camChecks <= 5 || g.camChecks % 600 == 0)
            spdlog::warn("renderer: camera check failed (best screen error {:.4f}, NiCamera {:.3f},{:.3f}); not drawing", best, sx, sy);
        return false;
    }

    const auto& ct = cam->world.translate;
    const RE::NiPoint3 farPt{ct.x + (p.x - ct.x) * 4.0f, ct.y + (p.y - ct.y) * 4.0f, ct.z + (p.z - ct.z) * 4.0f};
    const Clip cn = Project(M, bestConv, p.x - posAdjust.x, p.y - posAdjust.y, p.z - posAdjust.z);
    const Clip cf = Project(M, bestConv, farPt.x - posAdjust.x, farPt.y - posAdjust.y, farPt.z - posAdjust.z);
    const bool rev = (cn.z / cn.w) > (cf.z / cf.w);
    if (g.convention != bestConv || g.reverseZ != rev || g.camChecks <= 1)
        spdlog::info("renderer: camera check ok: matrix applied as {}, screen error {:.4f}, depth near {:.5f} far {:.5f} -> {}",
                     bestConv == 0 ? "row vector (v*M)" : "column vector (M*v)", best, cn.z / cn.w, cf.z / cf.w,
                     rev ? "REVERSE Z" : "normal Z");
    g.convention = bestConv;
    g.reverseZ = rev;
    return true;
}

const char* kShader = R"(
struct VSIn { float4 pos : POSITION; float4 col : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR; };
VSOut VS(VSIn i) { VSOut o; o.pos = i.pos; o.col = i.col; return o; }
float4 PS(VSOut i) : SV_Target { return i.col; }
)";

bool CreateResources(State& g, ID3D11Device* dev) {
    g.resTried = true;
    HMODULE dc = ::LoadLibraryW(L"d3dcompiler_47.dll");
    auto compile = dc ? reinterpret_cast<pD3DCompile>(::GetProcAddress(dc, "D3DCompile")) : nullptr;
    if (!compile) { g.why = "d3dcompiler_47.dll not found"; spdlog::warn("renderer: {}", g.why); return false; }
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    const std::size_t len = std::strlen(kShader);
    HRESULT hr = compile(kShader, len, "hs_lines", nullptr, nullptr, "VS", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vsb, &err);
    if (FAILED(hr)) { g.why = std::format("vertex shader did not compile: {}", err ? static_cast<const char*>(err->GetBufferPointer()) : "?"); SafeRelease(err); spdlog::warn("renderer: {}", g.why); return false; }
    hr = compile(kShader, len, "hs_lines", nullptr, nullptr, "PS", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &psb, &err);
    if (FAILED(hr)) { g.why = "pixel shader did not compile"; SafeRelease(err); SafeRelease(vsb); spdlog::warn("renderer: {}", g.why); return false; }
    bool ok = SUCCEEDED(dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &g.vs)) &&
              SUCCEEDED(dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &g.ps));
    const D3D11_INPUT_ELEMENT_DESC ied[2] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0}};
    ok = ok && SUCCEEDED(dev->CreateInputLayout(ied, 2, vsb->GetBufferPointer(), vsb->GetBufferSize(), &g.il));
    SafeRelease(vsb); SafeRelease(psb);
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_NONE; rd.DepthClipEnable = TRUE;
    ok = ok && SUCCEEDED(dev->CreateRasterizerState(&rd, &g.rs));
    D3D11_DEPTH_STENCIL_DESC dd{};
    dd.DepthEnable = TRUE; dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
    ok = ok && SUCCEEDED(dev->CreateDepthStencilState(&dd, &g.dsGE));
    dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    ok = ok && SUCCEEDED(dev->CreateDepthStencilState(&dd, &g.dsLE));
    if (!ok) { g.why = "could not create D3D11 resources"; spdlog::warn("renderer: {}", g.why); return false; }
    g.resOk = true;
    spdlog::info("renderer: test-line shaders and states created");
    return true;
}

bool EnsureVB(State& g, ID3D11Device* dev, UINT n) {
    if (g.vb && g.vbCap >= n) return true;
    SafeRelease(g.vb);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = n * UINT(sizeof(Vtx));
    bd.Usage = D3D11_USAGE_DYNAMIC; bd.BindFlags = D3D11_BIND_VERTEX_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &g.vb))) { g.vbCap = 0; return false; }
    g.vbCap = n;
    return true;
}

std::string TexDesc(ID3D11Resource* r) {
    if (!r) return "none";
    ID3D11Texture2D* t = nullptr;
    if (FAILED(r->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&t))) || !t) return "not a 2D texture";
    D3D11_TEXTURE2D_DESC d{};
    t->GetDesc(&d);
    t->Release();
    return std::format("{}x{} format {} samples {}", d.Width, d.Height, int(d.Format), d.SampleDesc.Count);
}

int FindTarget(RE::BSGraphics::RendererData& rd, ID3D11Resource* res) {
    if (!res) return -1;
    for (int i = 0; i < int(RE::RENDER_TARGETS::kTOTAL); ++i)
        if (reinterpret_cast<ID3D11Resource*>(rd.renderTargets[i].texture) == res) return i;
    return -1;
}

void LogSetup(State& g, RE::BSGraphics::RendererData& rd, ID3D11DeviceContext* ctx) {
    g.setupLogged = true;
    const std::string cs = FileVersion(L"CommunityShaders.dll");
    spdlog::info("renderer: setup: Community Shaders DLL {}; hook chained to {}", cs.empty() ? "not loaded" : "version " + cs, g.chain);
    ID3D11RenderTargetView* rtv[8]{};
    ID3D11DepthStencilView* dsv = nullptr;
    ctx->OMGetRenderTargets(8, rtv, &dsv);
    std::string bound;
    for (int i = 0; i < 8; ++i) {
        if (!rtv[i]) continue;
        ID3D11Resource* r = nullptr;
        rtv[i]->GetResource(&r);
        bound += std::format(" [{}]=target {} ({})", i, FindTarget(rd, r), TexDesc(r));
        SafeRelease(r);
        SafeRelease(rtv[i]);
    }
    std::string dsDesc = "none";
    if (dsv) {
        ID3D11Resource* r = nullptr;
        dsv->GetResource(&r);
        const auto& ds = RE::BSGraphics::Renderer::GetSingleton()->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
        dsDesc = std::format("{} ({})", reinterpret_cast<ID3D11Resource*>(ds.texture) == r ? "main depth" : "other depth", TexDesc(r));
        SafeRelease(r);
        SafeRelease(dsv);
    }
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    ctx->RSGetViewports(&nvp, &vp);
    auto* mvTex = reinterpret_cast<ID3D11Resource*>(rd.renderTargets[RE::RENDER_TARGETS::kMOTION_VECTOR].texture);
    auto* mainTex = reinterpret_cast<ID3D11Resource*>(rd.renderTargets[RE::RENDER_TARGETS::kMAIN].texture);
    spdlog::info("renderer: bound at the hook:{}; depth {}; viewport {:.0f}x{:.0f} at {:.0f},{:.0f}", bound.empty() ? " nothing" : bound,
                 dsDesc, vp.Width, vp.Height, vp.TopLeftX, vp.TopLeftY);
    spdlog::info("renderer: main target {}; motion-vector target (index {}) {} (expected format {} = R16G16_FLOAT)",
                 TexDesc(mainTex), int(RE::RENDER_TARGETS::kMOTION_VECTOR), TexDesc(mvTex), int(DXGI_FORMAT_R16G16_FLOAT));
}

void CaptureEntryDepth() {
    State& g = G();
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    if (!renderer) return;
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context);
    auto* dev = reinterpret_cast<ID3D11Device*>(renderer->GetRuntimeData().forwarder);
    if (!ctx || !dev) return;
    g.entryValid = false;
    ID3D11DepthStencilView* dsv = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    ctx->OMGetRenderTargets(1, &rtv, &dsv);
    SafeRelease(rtv);
    if (!dsv) return;
    ID3D11Resource* tex = nullptr;
    dsv->GetResource(&tex);
    if (tex && tex == g.entryDepthTex && g.entryRO) g.entryValid = true;
    if (tex && tex != g.entryDepthTex) {
        D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
        dsv->GetDesc(&dd);
        dd.Flags = D3D11_DSV_READ_ONLY_DEPTH;
        if (dd.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || dd.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) dd.Flags |= D3D11_DSV_READ_ONLY_STENCIL;
        ID3D11DepthStencilView* ro = nullptr;
        if (SUCCEEDED(dev->CreateDepthStencilView(tex, &dd, &ro)) && ro) {
            std::lock_guard lock(g.m);
            SafeRelease(g.entryRO);
            g.entryRO = ro;
            g.entryDepthTex = tex;
            g.entryValid = true;
            if (!g.entryLogged) {
                g.entryLogged = true;
                int idx = -1;
                const auto& dsd = renderer->GetDepthStencilData();
                for (int i = 0; i < int(RE::RENDER_TARGETS_DEPTHSTENCIL::kTOTAL); ++i)
                    if (reinterpret_cast<ID3D11Resource*>(dsd.depthStencils[i].texture) == tex) idx = i;
                spdlog::info("renderer: scene depth on entry: depth target {} ({}), format {}; used for the hair passes", idx, TexDesc(tex), int(dd.Format));
            }
        }
    }
    SafeRelease(tex);
    SafeRelease(dsv);
}

void CaptureViewScale() {
    const State& g = G();
    if (!g.entryValid || !g.entryDepthTex) return;
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    auto* rss = RE::BSGraphics::RendererShadowState::GetSingleton();
    if (!renderer || !rss) return;
    auto& rd = renderer->GetRuntimeData();
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
    auto* mainDepth = reinterpret_cast<ID3D11Resource*>(renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN].texture);
    auto* mainTex = reinterpret_cast<ID3D11Resource*>(rd.renderTargets[RE::RENDER_TARGETS::kMAIN].texture);
    if (!ctx || !mainDepth || !mainTex || g.entryDepthTex != mainDepth) return;
    D3D11_TEXTURE2D_DESC md{};
    {
        ID3D11Texture2D* t = nullptr;
        if (FAILED(mainTex->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&t))) || !t) return;
        t->GetDesc(&md);
        t->Release();
    }
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    ctx->RSGetViewports(&nvp, &vp);
    if (!nvp || vp.Width < 0.3f * float(md.Width) || vp.Height < 0.3f * float(md.Height)) return;
    const auto view = rss->GetRuntimeData().cameraData.getEye(0);
    const float yScale = std::fabs(view.projMatrixUnjittered._22);
    if (!(yScale > 0.05f && yScale < 20.0f)) return;
    const float f = 0.5f * vp.Height * yScale;
    g_focalPx.store(f);
    static float logged = 0.0f;
    static int logs = 0;
    if (logs < 20 && std::fabs(f - logged) > 0.02f * f) {
        logged = f;
        ++logs;
        spdlog::info("renderer: view scale for the minimum strand width: viewport {:.0f}x{:.0f}, vertical FOV {:.1f} deg, {:.0f} px per unit at "
                     "distance 1 ({:.2f} px per unit at 200 units)", vp.Width, vp.Height, 2.0 * std::atan(1.0 / yScale) * 57.2957795, f, f / 200.0f);
    }
}

const char* kCoatShader = R"(
cbuffer CB : register(b0) {
    row_major float4x4 VP;
    float4 camPos;
    float4 sunDir;
    float4 sunCol;
    float4 skyCol;
    float4 prm;
    float4 head;
    float4 film;
    float4 skyHue;
    float4 tintNow;
    float4 fade;
};
Buffer<float4> Verts : register(t0);
Buffer<float2> UVs : register(t1);
Buffer<uint4> SkinIdx : register(t2);
Buffer<float4> SkinW : register(t3);
Buffer<float4> Bones : register(t4);
Buffer<float> Coat : register(t5);
Texture2D Diffuse : register(t6);
Texture2D<float4> Scene : register(t7);
SamplerState Samp : register(s0);
float3 SkinP(float3 p, uint pt) {
    const uint4 bi = SkinIdx[pt];
    const float4 w = SkinW[pt];
    float3 r = 0;
    [unroll] for (int k = 0; k < 4; ++k) {
        const float4 q = float4(p, 1);
        r += w[k] * float3(dot(Bones[bi[k] * 3], q), dot(Bones[bi[k] * 3 + 1], q), dot(Bones[bi[k] * 3 + 2], q));
    }
    return r;
}
struct VSOut { float4 pos : SV_Position; float3 wp : TEXCOORD0; float3 T : TEXCOORD1; float2 uv : TEXCOORD2; float coat : TEXCOORD3; nointerpolation float seed : TEXCOORD4; float3 Nr : TEXCOORD5; };
VSOut VS(uint vid : SV_VertexID) {
    const uint P = (uint)camPos.w;
    const uint pt = vid >> 1, s = pt / P, j = pt % P;
    float3 wp = SkinP(Verts[vid].xyz, pt);
    const uint pn = (j + 1 < P) ? pt + 1 : pt - 1;
    const float3 c0 = SkinP(0.5 * (Verts[pt * 2].xyz + Verts[pt * 2 + 1].xyz), pt);
    const float3 c1 = SkinP(0.5 * (Verts[pn * 2].xyz + Verts[pn * 2 + 1].xyz), pn);
    const float3 T = normalize(((j + 1 < P) ? c1 - c0 : c0 - c1) + float3(1e-6, 0, 0));
    const float3 other = SkinP(Verts[vid ^ 1].xyz, pt);
    const float3 Nr = normalize(cross(T, other - wp) + float3(0, 0, 1e-6));
    const float3 V = normalize(camPos.xyz - wp);
    wp += V * prm.w;
    VSOut o;
    o.pos = mul(float4(wp, 1), VP);
    o.wp = wp; o.T = T; o.uv = UVs[vid]; o.coat = Coat[s]; o.Nr = Nr;
    const float sid = prm.z > 0.5 ? Coat[(uint)prm.z + s] : float(s);
    o.seed = frac(sin(sid * 12.9898) * 43758.5453);
    return o;
}
float4 PS(VSOut i) : SV_Target {
    if (i.coat <= 0.002) discard;
    if (Diffuse.Sample(Samp, i.uv).a < prm.y) discard;
    const float3 V = normalize(camPos.xyz - i.wp);
    if (dot(i.wp - head.xyz, normalize(camPos.xyz - head.xyz)) < -head.w) discard;
    const float3 T = normalize(i.T);
    float3 Nh = i.wp - head.xyz;
    Nh = normalize(Nh - T * dot(Nh, T) + float3(0, 0, 1e-5));
    float3 Nr = normalize(i.Nr);
    Nr = dot(Nr, V) < 0 ? -Nr : Nr;
    const float3 N = normalize(lerp(Nh, Nr, 0.35));
    const float3 L = sunDir.xyz;
    const float3 H = normalize(L + V);
    const float NoH = saturate(dot(N, H)), NoL = saturate(dot(N, L)), VoH = saturate(dot(V, H));
    const float F = saturate((0.04 + 0.96 * pow(1 - VoH, 5)) / 0.04) * 0.25;
    const float band = pow(NoH, prm.x) * NoL * sunDir.w;
    const float glint = 0.35 + 0.65 * i.seed;
    const float3 tint = sunCol.rgb / max(max(sunCol.r, sunCol.g), max(sunCol.b, 1e-3));
    const float3 darken = (1.0 - skyCol.w * i.coat) * pow(max(skyCol.rgb, 0.05), 0.6 * i.coat);
    const float3 lift = 1.0 + tint * (sunCol.w * i.coat * band * F * glint * 24.0);
    return float4(darken * lift, 1);
}
float4 PSFilm(VSOut i) : SV_Target {
    if (i.coat <= 0.002) discard;
    const float4 tex = Diffuse.Sample(Samp, i.uv);
    if (tex.a < prm.y) discard;
    if (dot(i.wp - head.xyz, normalize(camPos.xyz - head.xyz)) < -head.w) discard;
    const float4 sc = Scene.Load(int3(int2(i.pos.xy) - int2(film.xy), 0));
    const float3 V = normalize(camPos.xyz - i.wp);
    const float3 T = normalize(i.T);
    float3 Nh = i.wp - head.xyz;
    Nh = normalize(Nh - T * dot(Nh, T) + float3(0, 0, 1e-5));
    const float3 lw = float3(0.2126, 0.7152, 0.0722);
    const float lumS = max(dot(sc.rgb, lw), 0.0);
    const float lumA = max(dot(pow(max(tex.rgb * tintNow.rgb, 1e-4), skyHue.w), lw), 0.003);
    const float light = min(lumS / lumA, lumS * 60.0);
    const float3 L = sunDir.xyz;
    const float3 Hs = normalize(L + V);
    const float th = dot(T, Hs);
    const float sinS = sqrt(saturate(1.0 - th * th));
    const float F0 = tintNow.w;
    const float Fs = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, Hs)), 5.0);
    const float wrapL = saturate(dot(Nh, L) * 0.7 + 0.3);
    const float sunSpec = (prm.x + 2.0) / 6.2831853 * pow(sinS, prm.x) * wrapL * Fs * sunDir.w;
    const float3 Hk = normalize(float3(0, 0, 1) + V);
    const float tk = dot(T, Hk);
    const float sinK = sqrt(saturate(1.0 - tk * tk));
    const float Fk = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, Hk)), 5.0);
    const float skyVis = saturate(Nh.z * 0.6 + 0.4);
    const float skySpec = (prm.x * 0.25 + 2.0) / 6.2831853 * pow(sinK, prm.x * 0.25) * skyVis * Fk * film.w;
    const float glint = 0.35 + 0.65 * i.seed;
    const float3 sunTint = sunCol.rgb / max(max(sunCol.r, sunCol.g), max(sunCol.b, 1e-3));
    float3 add = light * i.coat * film.z * glint * (sunTint * sunSpec + skyHue.rgb * skySpec);
    add = min(add, light * 1.5);
    float3 darken = (1.0 - skyCol.w * i.coat) * pow(max(skyCol.rgb, 0.05), 0.6 * i.coat);
    if (fade.y > 0) {
        const float u = lumS / (fade.x * fade.y);
        darken = lerp(1.0, min(max(darken * fade.x, fade.z), 1.0), u * u / (1.0 + u * u)) / fade.x;
    }
    return float4(sc.rgb * darken + add, sc.a);
}
)";

bool CreateCoat(State& g, ID3D11Device* dev) {
    g.coatTried = true;
    HMODULE dc = ::LoadLibraryW(L"d3dcompiler_47.dll");
    auto compile = dc ? reinterpret_cast<pD3DCompile>(::GetProcAddress(dc, "D3DCompile")) : nullptr;
    if (!compile) { spdlog::warn("renderer: clearcoat off: d3dcompiler_47.dll not found"); return false; }
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    const std::size_t len = std::strlen(kCoatShader);
    if (FAILED(compile(kCoatShader, len, "hs_coat", nullptr, nullptr, "VS", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vsb, &err))) {
        spdlog::warn("renderer: clearcoat vertex shader: {}", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        SafeRelease(err); return false;
    }
    if (FAILED(compile(kCoatShader, len, "hs_coat", nullptr, nullptr, "PS", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &psb, &err))) {
        spdlog::warn("renderer: clearcoat pixel shader: {}", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        SafeRelease(err); SafeRelease(vsb); return false;
    }
    bool ok = SUCCEEDED(dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &g.cvs)) &&
              SUCCEEDED(dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &g.cps));
    SafeRelease(vsb); SafeRelease(psb);
    {
        ID3DBlob* pfb = nullptr;
        if (SUCCEEDED(compile(kCoatShader, len, "hs_coat", nullptr, nullptr, "PSFilm", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &pfb, &err)) && pfb) {
            if (FAILED(dev->CreatePixelShader(pfb->GetBufferPointer(), pfb->GetBufferSize(), nullptr, &g.cpsFilm))) g.cpsFilm = nullptr;
        } else {
            spdlog::warn("renderer: water film shader: {}", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        }
        SafeRelease(pfb); SafeRelease(err);
    }
    D3D11_BUFFER_DESC cb{};
    cb.ByteWidth = 224; cb.Usage = D3D11_USAGE_DYNAMIC; cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ok = ok && SUCCEEDED(dev->CreateBuffer(&cb, nullptr, &g.ccb));
    D3D11_BLEND_DESC bd{};
    bd.RenderTarget[0].BlendEnable = TRUE;

    bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ZERO; bd.RenderTarget[0].DestBlend = D3D11_BLEND_SRC_COLOR; bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO; bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE; bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
    ok = ok && SUCCEEDED(dev->CreateBlendState(&bd, &g.cblend));
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    ok = ok && SUCCEEDED(dev->CreateSamplerState(&sd, &g.csamp));
    if (!ok) { spdlog::warn("renderer: clearcoat off: could not create its D3D11 objects"); return false; }
    g.coatOk = true;
    spdlog::info("renderer: clearcoat pass ready (multiplies the hair's own lit pixels)");
    return true;
}

bool MakeBuffer(ID3D11Device* dev, UINT bytes, DXGI_FORMAT fmt, UINT count, const void* init, bool dynamic, ID3D11Buffer*& buf, ID3D11ShaderResourceView*& srv) {
    SafeRelease(srv); SafeRelease(buf);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = bytes; bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.Usage = dynamic ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_IMMUTABLE;
    bd.CPUAccessFlags = dynamic ? D3D11_CPU_ACCESS_WRITE : 0;
    D3D11_SUBRESOURCE_DATA sd{init, 0, 0};
    if (FAILED(dev->CreateBuffer(&bd, init ? &sd : nullptr, &buf)) || !buf) return false;
    D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
    vd.Format = fmt; vd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER; vd.Buffer.FirstElement = 0; vd.Buffer.NumElements = count;
    if (FAILED(dev->CreateShaderResourceView(buf, &vd, &srv))) { SafeRelease(buf); return false; }
    return true;
}

bool Upload(ID3D11DeviceContext* ctx, ID3D11Buffer* buf, const void* src, std::size_t bytes) {
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return false;
    std::memcpy(ms.pData, src, bytes);
    ctx->Unmap(buf, 0);
    return true;
}

bool EnsureCoatMesh(State& g, ID3D11Device* dev) {
    if (g.meshBuilt) return g.meshOk;
    g.meshBuilt = true;
    g.meshOk = false;
    const auto& m = g.mesh;
    const UINT nv = m.strands * m.points * 2, np = m.strands * m.points;
    if (!nv || m.uv.size() != std::size_t(nv) * 2 || m.boneIdx.size() != std::size_t(np) * 4 || m.weights.size() != std::size_t(np) * 4) {
        spdlog::warn("renderer: clearcoat mesh incomplete (uv {}, bones {}, weights {} for {} vertices)", m.uv.size(), m.boneIdx.size(), m.weights.size(), nv);
        return false;
    }
    bool ok = MakeBuffer(dev, nv * 8, DXGI_FORMAT_R32G32_FLOAT, nv, m.uv.data(), false, g.bUV, g.sUV) &&
              MakeBuffer(dev, np * 16, DXGI_FORMAT_R32G32B32A32_UINT, np, m.boneIdx.data(), false, g.bIdx, g.sIdx) &&
              MakeBuffer(dev, np * 16, DXGI_FORMAT_R32G32B32A32_FLOAT, np, m.weights.data(), false, g.bW, g.sW) &&
              MakeBuffer(dev, nv * 16, DXGI_FORMAT_R32G32B32A32_FLOAT, nv, nullptr, true, g.bVerts, g.sVerts) &&
              MakeBuffer(dev, 64 * 3 * 16, DXGI_FORMAT_R32G32B32A32_FLOAT, 64 * 3, nullptr, true, g.bBones, g.sBones) &&
              MakeBuffer(dev, m.strands * 4, DXGI_FORMAT_R32_FLOAT, m.strands, nullptr, true, g.bCoat, g.sCoat);

    std::vector<std::uint32_t> idx;
    idx.reserve(std::size_t(m.strands) * (m.points - 1) * 6);
    for (std::uint32_t s = 0; s < m.strands; ++s)
        for (std::uint32_t j = 0; j + 1 < m.points; ++j) {
            const std::uint32_t b = s * m.points * 2 + j * 2;
            idx.insert(idx.end(), {b, b + 1, b + 2, b + 1, b + 3, b + 2});
        }
    D3D11_BUFFER_DESC ib{};
    ib.ByteWidth = UINT(idx.size() * 4); ib.Usage = D3D11_USAGE_IMMUTABLE; ib.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA isd{idx.data(), 0, 0};
    SafeRelease(g.bIndex);
    ok = ok && SUCCEEDED(dev->CreateBuffer(&ib, &isd, &g.bIndex));
    g.indexCount = UINT(idx.size());
    if (!ok) { spdlog::warn("renderer: clearcoat mesh buffers could not be created"); return false; }
    g.meshOk = true;
    spdlog::info("renderer: clearcoat mesh: {} strands x {} points, {} triangles, alpha test {:.2f}", m.strands, m.points, idx.size() / 3, m.alphaRef);
    return true;
}

struct CoatDraw {
    std::uint32_t strands = 0, points = 0;
    const std::vector<std::uint32_t>* boneIdx = nullptr;
    const std::vector<float>* weights = nullptr;
    const std::vector<float>* verts = nullptr;
    const std::vector<float>* bones = nullptr;
    ID3D11ShaderResourceView* srv[6]{};
    ID3D11Buffer* index = nullptr;
    UINT indexCount = 0;
    ID3D11ShaderResourceView* diffuse = nullptr;
    float alphaRef = 0.3f;
    float hue[3] = {1, 1, 1};
    float tint[3] = {1, 1, 1};
    bool head = false;
    float headW[3] = {0, 0, 0};

    const std::vector<std::uint32_t>* hullBones = nullptr;

    std::uint32_t glintIds = 0;
    const std::vector<float>* extPts = nullptr;
    int shared = 0;
};

bool CopySceneUnderHair(State& g, ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11RenderTargetView* rtv,
                        const DirectX::SimpleMath::Matrix& M, const RE::NiPoint3& pa, const CoatDraw& d, float& ox, float& oy) {
    if (!rtv) return false;
    ID3D11Resource* res = nullptr;
    rtv->GetResource(&res);
    ID3D11Texture2D* tex = nullptr;
    if (!res || FAILED(res->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&tex))) || !tex) { SafeRelease(res); return false; }
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    auto fail = [&](const char* why) {
        if (!g.filmFailLogged) { g.filmFailLogged = true; spdlog::info("renderer: water film off: {}", why); }
        SafeRelease(tex); SafeRelease(res);
        return false;
    };
    if (td.SampleDesc.Count != 1 || td.ArraySize != 1) return fail("multisampled or array scene target");
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    ctx->RSGetViewports(&nvp, &vp);
    if (!nvp || vp.Width < 8 || vp.Height < 8) return fail("no viewport");
    const auto& fv = *d.verts;
    const auto& fb = *d.bones;
    const auto& bi = *d.boneIdx;
    const auto& bw = *d.weights;
    const std::size_t nb = fb.size() / 12;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    bool behind = false;
    const std::uint32_t P = d.points;
    const std::uint32_t pick[3] = {0, P / 2, P ? P - 1 : 0};
    if (d.hullBones) {
        __m128 lo4 = _mm_set1_ps(1e30f), hi4 = _mm_set1_ps(-1e30f);
        for (std::size_t v = 0; v + 3 < fv.size(); v += 4) {
            const __m128 q = _mm_loadu_ps(&fv[v]);
            lo4 = _mm_min_ps(q, lo4);
            hi4 = _mm_max_ps(q, hi4);
        }
        alignas(16) float lo[4], hi[4];
        _mm_store_ps(lo, lo4);
        _mm_store_ps(hi, hi4);
        const float pr[3] = {pa.x, pa.y, pa.z};
        for (std::uint32_t b : *d.hullBones) {
            if (b >= nb || !(hi[0] >= lo[0])) { behind = true; break; }
            for (int corner = 0; corner < 8 && !behind; ++corner) {
                const float px = (corner & 1) ? hi[0] : lo[0], py = (corner & 2) ? hi[1] : lo[1], pz = (corner & 4) ? hi[2] : lo[2];
                float w[3];
                for (int r = 0; r < 3; ++r) {
                    const float* row = &fb[b * 12 + r * 4];
                    w[r] = row[0] * px + row[1] * py + row[2] * pz + (row[3] - pr[r]);
                }
                const Clip c = Project(M, g.convention, w[0], w[1], w[2]);
                if (!(c.w > 1e-3f)) { behind = true; break; }
                const float sx = vp.TopLeftX + (c.x / c.w * 0.5f + 0.5f) * vp.Width;
                const float sy = vp.TopLeftY + (0.5f - c.y / c.w * 0.5f) * vp.Height;
                x0 = std::min(x0, sx); y0 = std::min(y0, sy); x1 = std::max(x1, sx); y1 = std::max(y1, sy);
            }
        }
    } else
    for (std::uint32_t s = 0; s < d.strands && !behind; ++s)
        for (std::uint32_t k = 0; k < 3; ++k) {
            const std::uint32_t pt = s * P + pick[k];
            for (std::uint32_t e = 0; e < 2; ++e) {
                const std::size_t v = std::size_t(pt) * 2 + e;
                if (v * 4 + 2 >= fv.size() || pt * 4 + 3 >= bi.size()) continue;
                const float px = fv[v * 4], py = fv[v * 4 + 1], pz = fv[v * 4 + 2];
                float w[3] = {0, 0, 0};
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t b = bi[pt * 4 + q];
                    const float wt = bw[pt * 4 + q];
                    if (wt <= 0 || b >= nb) continue;
                    for (int r = 0; r < 3; ++r) {
                        const float* row = &fb[b * 12 + r * 4];
                        w[r] += wt * (row[0] * px + row[1] * py + row[2] * pz + row[3]);
                    }
                }
                const Clip c = Project(M, g.convention, w[0] - pa.x, w[1] - pa.y, w[2] - pa.z);
                if (!(c.w > 1e-3f)) { behind = true; break; }
                const float sx = vp.TopLeftX + (c.x / c.w * 0.5f + 0.5f) * vp.Width;
                const float sy = vp.TopLeftY + (0.5f - c.y / c.w * 0.5f) * vp.Height;
                x0 = std::min(x0, sx); y0 = std::min(y0, sy); x1 = std::max(x1, sx); y1 = std::max(y1, sy);
            }
        }

    if (d.extPts)
        for (std::size_t i = 0; i + 2 < d.extPts->size() && !behind; i += 3) {
            const float* q = &(*d.extPts)[i];
            const Clip c = Project(M, g.convention, q[0] - pa.x, q[1] - pa.y, q[2] - pa.z);
            if (!(c.w > 1e-3f)) { behind = true; break; }
            const float sx = vp.TopLeftX + (c.x / c.w * 0.5f + 0.5f) * vp.Width;
            const float sy = vp.TopLeftY + (0.5f - c.y / c.w * 0.5f) * vp.Height;
            x0 = std::min(x0, sx); y0 = std::min(y0, sy); x1 = std::max(x1, sx); y1 = std::max(y1, sy);
        }
    if (behind || x1 < x0) { x0 = vp.TopLeftX; y0 = vp.TopLeftY; x1 = vp.TopLeftX + vp.Width; y1 = vp.TopLeftY + vp.Height; }
    const float margin = 12.0f;
    const UINT bx0 = UINT(std::clamp(x0 - margin, 0.0f, float(td.Width))), by0 = UINT(std::clamp(y0 - margin, 0.0f, float(td.Height)));
    const UINT bx1 = UINT(std::clamp(x1 + margin, 0.0f, float(td.Width))), by1 = UINT(std::clamp(y1 + margin, 0.0f, float(td.Height)));
    if (bx1 <= bx0 || by1 <= by0) { SafeRelease(tex); SafeRelease(res); return false; }
    const UINT w = bx1 - bx0, h = by1 - by0;
    if (!g.sceneCopy || g.copyW < w || g.copyH < h || g.copyFmt != td.Format) {
        SafeRelease(g.sSceneCopy); SafeRelease(g.sceneCopy);
        D3D11_TEXTURE2D_DESC cd{};
        cd.Width = std::min(td.Width, (w + 255) / 256 * 256); cd.Height = std::min(td.Height, (h + 255) / 256 * 256);
        cd.MipLevels = 1; cd.ArraySize = 1; cd.Format = td.Format; cd.SampleDesc.Count = 1;
        cd.Usage = D3D11_USAGE_DEFAULT; cd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev->CreateTexture2D(&cd, nullptr, &g.sceneCopy)) || !g.sceneCopy ||
            FAILED(dev->CreateShaderResourceView(g.sceneCopy, nullptr, &g.sSceneCopy)) || !g.sSceneCopy) {
            SafeRelease(g.sceneCopy);
            return fail("could not create the scene copy (format not readable)");
        }
        g.copyW = cd.Width; g.copyH = cd.Height; g.copyFmt = td.Format;
    }
    D3D11_BOX box{bx0, by0, 0, bx1, by1, 1};
    ctx->CopySubresourceRegion(g.sceneCopy, 0, 0, 0, 0, res, 0, &box);
    ox = float(bx0); oy = float(by0);
    if (!g.filmLogged) {
        g.filmLogged = true;
        spdlog::info("renderer: water film on: scene under the hair copied ({}x{} of {}x{}, format {})", w, h, td.Width, td.Height, int(td.Format));
    }
    SafeRelease(tex); SafeRelease(res);
    return true;
}

bool DrawCoatMesh(State& g, ID3D11Device* dev, ID3D11DeviceContext* ctx, const DirectX::SimpleMath::Matrix& M, const RE::NiPoint3& pa,
                  ID3D11RenderTargetView* rtv, const CoatDraw& d, float& sunOut, float& outdoorsOut) {
    float cb[56]{};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) cb[r * 4 + k] = g.convention == 0 ? M.m[r][k] : M.m[k][r];
    RE::NiPoint3 cam{};
    if (auto* c = RE::Main::WorldRootCamera()) cam = c->world.translate;
    cb[16] = cam.x - pa.x; cb[17] = cam.y - pa.y; cb[18] = cam.z - pa.z; cb[19] = float(d.points);
    RE::NiPoint3 sd{0.3f, 0.3f, 0.9f};
    RE::NiColor sc{1, 1, 1}, sky{0.5f, 0.6f, 0.8f};
    float outdoors = 0;
    if (auto* skyS = RE::Sky::GetSingleton()) {
        if (skyS->sun && skyS->sun->light) {
            const auto& wd = skyS->sun->light->GetWorldDirection();
            sd = {-wd.x, -wd.y, -wd.z};
            sc = skyS->sun->light->GetLightRuntimeData().diffuse;
            outdoors = skyS->mode.get() == RE::Sky::Mode::kFull ? 1.0f : 0.0f;
        }
        sky = skyS->skyColor[0];
    }
    const float sl = std::sqrt(sd.x * sd.x + sd.y * sd.y + sd.z * sd.z);
    if (sl > 1e-5f) { sd.x /= sl; sd.y /= sl; sd.z /= sl; }
    cb[20] = sd.x; cb[21] = sd.y; cb[22] = sd.z; cb[23] = outdoors;
    cb[24] = sc.red; cb[25] = sc.green; cb[26] = sc.blue; cb[27] = g.coatCfg.intensity;
    {
        const float mx = std::max({d.hue[0], d.hue[1], d.hue[2], 1e-3f});
        cb[28] = d.hue[0] / mx; cb[29] = d.hue[1] / mx; cb[30] = d.hue[2] / mx;
        (void)sky;
    }
    cb[31] = std::clamp(g.coatCfg.sky, 0.0f, 0.9f);
    cb[32] = g.coatCfg.gloss; cb[33] = d.alphaRef; cb[34] = float(d.glintIds); cb[35] = 0.05f;

    cb[36] = 0; cb[37] = 0; cb[38] = 0; cb[39] = 1e9f;

    float ox = 0, oy = 0;
    bool film = false;
    if (d.shared == 2) {
        film = g.cpsFilm && g.sSceneCopy;
        ox = g.coatOx; oy = g.coatOy;
    } else if (d.shared == 0) {
        film = g.cpsFilm && CopySceneUnderHair(g, dev, ctx, rtv, M, pa, d, ox, oy);
    }
    {
        const float mx = std::max({sky.red, sky.green, sky.blue, 1e-3f});

        const bool cs = CommunityShadersLoaded();
        cb[44] = sky.red / mx; cb[45] = sky.green / mx; cb[46] = sky.blue / mx; cb[47] = cs ? 2.2f : 1.0f;
        if (!g.filmGammaLogged) {
            g.filmGammaLogged = true;
            spdlog::info("renderer: water film: the hair's albedo for its light estimate is taken {}", cs ? "linearised (gamma 2.2, Community Shaders)" :
                                                                                                         "as is (the game lights in gamma space without Community Shaders)");
        }
        cb[40] = ox; cb[41] = oy; cb[42] = std::max(g.coatCfg.intensity, 0.0f); cb[43] = 0.35f;
        cb[48] = d.tint[0]; cb[49] = d.tint[1]; cb[50] = d.tint[2]; cb[51] = 0.04f;
        if (!cs) {
            const float dry = d.hue[0] + d.hue[1] + d.hue[2], now = d.tint[0] + d.tint[1] + d.tint[2];
            cb[52] = std::clamp(dry > 0.01f ? now / dry : 1.0f, std::max(1.0f - g.coatCfg.darkenVanilla, 0.05f), 1.0f);
            cb[53] = hs::wet::kDarkFade;
            cb[54] = 1.0f / 9.0f;
        }
    }
    if (d.head) {
        cb[36] = d.headW[0] - pa.x; cb[37] = d.headW[1] - pa.y; cb[38] = d.headW[2] - pa.z - 4.0f;
        if (!g.entryValid) cb[39] = 1.5f;
    }
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(ctx->Map(g.ccb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return false;
    std::memcpy(ms.pData, cb, sizeof(cb));
    ctx->Unmap(g.ccb, 0);
    const float bf[4]{};
    ctx->OMSetBlendState(film ? nullptr : g.cblend, bf, 0xFFFFFFFFu);
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->IASetIndexBuffer(d.index, DXGI_FORMAT_R32_UINT, 0);
    ctx->VSSetShader(g.cvs, nullptr, 0);
    ctx->PSSetShader(film ? g.cpsFilm : g.cps, nullptr, 0);
    ctx->VSSetConstantBuffers(0, 1, &g.ccb);
    ctx->PSSetConstantBuffers(0, 1, &g.ccb);
    ctx->VSSetShaderResources(0, 6, d.srv);
    ctx->PSSetShaderResources(6, 1, &d.diffuse);
    if (film) ctx->PSSetShaderResources(7, 1, &g.sSceneCopy);
    ctx->PSSetSamplers(0, 1, &g.csamp);
    ctx->DrawIndexed(d.indexCount, 0, 0);
    sunOut = sc.red + sc.green + sc.blue;
    outdoorsOut = outdoors;
    if (d.extPts) { g.coatCall = film ? 2 : 1; g.coatOx = ox; g.coatOy = oy; }
    return true;
}

void DrawCoat(State& g, ID3D11Device* dev, ID3D11DeviceContext* ctx, const DirectX::SimpleMath::Matrix& M, const RE::NiPoint3& pa,
              ID3D11RenderTargetView* rtv) {
    if (!g.coatCfg.on || g.coat.empty() || g.convention < 0 || !g.frameReady || !g.diffuse) return;
    float maxCoat = 0;
    for (float c : g.coat) maxCoat = std::max(maxCoat, c);
    if (maxCoat <= 0.002f) return;
    if (!g.coatTried) CreateCoat(g, dev);
    if (!g.coatOk || !EnsureCoatMesh(g, dev)) return;
    const auto& m = g.mesh;
    const UINT nv = m.strands * m.points * 2;
    if (g.frameVerts.size() != std::size_t(nv) * 4 || g.frameBones.empty() || g.frameBones.size() > 64 * 12 || g.coat.size() != m.strands) return;

    std::vector<float> bones(64 * 12, 0.0f);
    const std::size_t nb = g.frameBones.size() / 12;
    for (std::size_t b = 0; b < nb; ++b)
        for (int r = 0; r < 3; ++r) {
            const float* src = &g.frameBones[b * 12 + r * 4];
            float* dst = &bones[b * 12 + r * 4];
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            dst[3] = src[3] - (r == 0 ? pa.x : r == 1 ? pa.y : pa.z);
        }
    if (!Upload(ctx, g.bVerts, g.frameVerts.data(), g.frameVerts.size() * 4) || !Upload(ctx, g.bBones, bones.data(), bones.size() * 4) ||
        !Upload(ctx, g.bCoat, g.coat.data(), g.coat.size() * 4))
        return;

    CoatDraw d;
    d.strands = m.strands;
    d.points = m.points;
    d.boneIdx = &m.boneIdx;
    d.weights = &m.weights;
    d.verts = &g.frameVerts;
    d.bones = &g.frameBones;
    d.srv[0] = g.sVerts; d.srv[1] = g.sUV; d.srv[2] = g.sIdx; d.srv[3] = g.sW; d.srv[4] = g.sBones; d.srv[5] = g.sCoat;
    d.index = g.bIndex;
    d.indexCount = g.indexCount;
    d.diffuse = g.diffuse;
    d.alphaRef = m.alphaRef;
    d.extPts = &g.extPts;
    g.coatMaxNow = maxCoat;
    for (int k = 0; k < 3; ++k) { d.hue[k] = m.hue[k]; d.tint[k] = g.tintNow[k]; }
    if (!g.pts.empty()) {
        double hx = 0, hy = 0, hz = 0;
        for (std::uint32_t s2 = 0; s2 < g.S; ++s2) {
            const std::size_t i = std::size_t(s2) * g.P * 3;
            hx += g.pts[i]; hy += g.pts[i + 1]; hz += g.pts[i + 2];
        }
        const double inv = g.S ? 1.0 / g.S : 0.0;
        d.head = true;
        d.headW[0] = float(hx * inv); d.headW[1] = float(hy * inv); d.headW[2] = float(hz * inv);
    }
    float sun = 0, outdoors = 0;
    if (!DrawCoatMesh(g, dev, ctx, M, pa, rtv, d, sun, outdoors)) return;
    if (g.coatDraws++ == 0)
        spdlog::info("renderer: first clearcoat draw on the hair mesh ({} strands, sun {:.2f}, outdoors {}, scene depth {})", m.strands,
                     sun, outdoors, g.entryValid ? "from entry" : "fallback");
}

struct SavedDrawState {
    static constexpr UINT kSrv = D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT;
    ID3D11RenderTargetView* oRTV[8]{};
    ID3D11DepthStencilView* oDSV = nullptr;
    ID3D11BlendState* oBS = nullptr; float oBF[4]{}; UINT oMask = 0;
    ID3D11DepthStencilState* oDSS = nullptr; UINT oRef = 0;
    ID3D11RasterizerState* oRS = nullptr;
    D3D11_PRIMITIVE_TOPOLOGY oTopo{};
    ID3D11InputLayout* oIL = nullptr;
    ID3D11Buffer* oVB = nullptr; UINT oStride = 0, oOff = 0;
    ID3D11VertexShader* oVS = nullptr; ID3D11PixelShader* oPS = nullptr; ID3D11GeometryShader* oGS = nullptr;
    ID3D11HullShader* oHS = nullptr; ID3D11DomainShader* oDS = nullptr;
    ID3D11ClassInstance* ci[4][256]{};
    UINT nci[5] = {256, 256, 256, 256, 256};
    ID3D11ClassInstance* ciDS[256]{};
    ID3D11ShaderResourceView* oPSsrv[kSrv]{};
    ID3D11ShaderResourceView* oVSsrv[kSrv]{};
    ID3D11Buffer* oVScb = nullptr; ID3D11Buffer* oPScb = nullptr;
    ID3D11Buffer* oIB = nullptr; DXGI_FORMAT oIBf = DXGI_FORMAT_UNKNOWN; UINT oIBo = 0;
    ID3D11SamplerState* oSamp = nullptr;

    void Save(ID3D11DeviceContext* ctx) {
        ctx->OMGetRenderTargets(8, oRTV, &oDSV);
        ctx->OMGetBlendState(&oBS, oBF, &oMask);
        ctx->OMGetDepthStencilState(&oDSS, &oRef);
        ctx->RSGetState(&oRS);
        ctx->IAGetPrimitiveTopology(&oTopo);
        ctx->IAGetInputLayout(&oIL);
        ctx->IAGetVertexBuffers(0, 1, &oVB, &oStride, &oOff);
        ctx->VSGetShader(&oVS, ci[0], &nci[0]);
        ctx->PSGetShader(&oPS, ci[1], &nci[1]);
        ctx->GSGetShader(&oGS, ci[2], &nci[2]);
        ctx->HSGetShader(&oHS, ci[3], &nci[3]);
        ctx->DSGetShader(&oDS, ciDS, &nci[4]);
        ctx->PSGetShaderResources(0, kSrv, oPSsrv);
        ctx->VSGetShaderResources(0, kSrv, oVSsrv);
        ctx->IAGetIndexBuffer(&oIB, &oIBf, &oIBo);
        ctx->PSGetSamplers(0, 1, &oSamp);
        ctx->VSGetConstantBuffers(0, 1, &oVScb);
        ctx->PSGetConstantBuffers(0, 1, &oPScb);
    }

    void Restore(ID3D11DeviceContext* ctx) {
        ctx->OMSetRenderTargets(8, oRTV, oDSV);
        ctx->OMSetBlendState(oBS, oBF, oMask);
        ctx->OMSetDepthStencilState(oDSS, oRef);
        ctx->RSSetState(oRS);
        ctx->IASetPrimitiveTopology(oTopo);
        ctx->IASetInputLayout(oIL);
        ctx->IASetVertexBuffers(0, 1, &oVB, &oStride, &oOff);
        ctx->VSSetShader(oVS, ci[0], nci[0]);
        ctx->PSSetShader(oPS, ci[1], nci[1]);
        ctx->GSSetShader(oGS, ci[2], nci[2]);
        ctx->HSSetShader(oHS, ci[3], nci[3]);
        ctx->DSSetShader(oDS, ciDS, nci[4]);
        ctx->PSSetShaderResources(0, kSrv, oPSsrv);
        ctx->VSSetShaderResources(0, kSrv, oVSsrv);
        ctx->VSSetConstantBuffers(0, 1, &oVScb);
        ctx->PSSetConstantBuffers(0, 1, &oPScb);
        SafeRelease(oVScb); SafeRelease(oPScb);
        ctx->IASetIndexBuffer(oIB, oIBf, oIBo);
        ctx->PSSetSamplers(0, 1, &oSamp);
        SafeRelease(oIB); SafeRelease(oSamp);
        for (auto*& r : oRTV) SafeRelease(r);
        SafeRelease(oDSV); SafeRelease(oBS); SafeRelease(oDSS); SafeRelease(oRS); SafeRelease(oIL); SafeRelease(oVB);
        SafeRelease(oVS); SafeRelease(oPS); SafeRelease(oGS); SafeRelease(oHS); SafeRelease(oDS);
        for (int k = 0; k < 4; ++k) for (UINT i = 0; i < nci[k] && i < 256; ++i) SafeRelease(ci[k][i]);
        for (UINT i = 0; i < nci[4] && i < 256; ++i) SafeRelease(ciDS[i]);
        for (auto*& v : oPSsrv) SafeRelease(v);
        for (auto*& v : oVSsrv) SafeRelease(v);
    }
};

void Draw() {
    State& g = G();
    ++g.calls;
    if (!g.testLines && !(g.coatCfg.on && !g.coat.empty())) return;
    std::lock_guard lock(g.m);

    const bool fresh = std::exchange(g.coatFresh, false);
    auto* frameState = RE::BSGraphics::State::GetSingleton();
    const std::uint32_t frame = frameState ? frameState->GetFrameCount() : 0u;
    const bool again = fresh && g.coatCfg.on && frameState && frame != g.drawnFrame;
    if (g.pts.empty() || (g.serial == g.drawnSerial && !again)) { ++g.skipNoData; return; }
    if (auto* pc = RE::PlayerCamera::GetSingleton(); pc && pc->IsInFirstPerson()) { ++g.skipFirst; return; }
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    auto* rss = RE::BSGraphics::RendererShadowState::GetSingleton();
    if (!renderer || !rss) return;
    auto& rd = renderer->GetRuntimeData();
    auto* dev = reinterpret_cast<ID3D11Device*>(rd.forwarder);
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
    if (!dev || !ctx) return;
    if (!g.setupLogged) LogSetup(g, rd, ctx);

    auto* mainTex = reinterpret_cast<ID3D11Resource*>(rd.renderTargets[RE::RENDER_TARGETS::kMAIN].texture);
    ID3D11RenderTargetView* sceneRTV = nullptr;
    ID3D11DepthStencilView* sceneDSV = nullptr;
    {
        ctx->OMGetRenderTargets(1, &sceneRTV, &sceneDSV);
        D3D11_VIEWPORT vp{};
        UINT nvp = 1;
        ctx->RSGetViewports(&nvp, &vp);
        D3D11_TEXTURE2D_DESC md{};
        ID3D11Texture2D* mt = nullptr;
        if (mainTex && SUCCEEDED(mainTex->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&mt))) && mt) { mt->GetDesc(&md); mt->Release(); }
        ID3D11Resource* r = nullptr;
        if (sceneRTV) sceneRTV->GetResource(&r);
        const int idx = FindTarget(rd, r);
        const bool full = nvp && md.Width && vp.Width >= 0.3f * float(md.Width) && vp.Height >= 0.3f * float(md.Height);

        const bool useMain = full && !sceneRTV && rd.renderTargets[RE::RENDER_TARGETS::kMAIN].RTV;

        const std::uint64_t key = (std::uint64_t(std::uint32_t(idx + 1)) << 40) ^ (std::uint64_t(std::uint32_t(vp.Width)) << 20) ^ std::uint64_t(std::uint32_t(vp.Height));
        if (g.seenPasses.size() < 12 && std::find(g.seenPasses.begin(), g.seenPasses.end(), key) == g.seenPasses.end()) {
            g.seenPasses.push_back(key);
            spdlog::info("renderer: pass at the hook: target {} ({}), viewport {:.0f}x{:.0f}, depth {} -> {}", idx, TexDesc(r), vp.Width, vp.Height,
                         sceneDSV ? "bound" : "none", full && sceneRTV ? "drawn into" : (useMain ? "drawn into the main target" : "skipped"));
        }
        SafeRelease(r);
        if (useMain) {
            sceneRTV = reinterpret_cast<ID3D11RenderTargetView*>(rd.renderTargets[RE::RENDER_TARGETS::kMAIN].RTV);
            sceneRTV->AddRef();
        }
        if (!full || !sceneRTV) { ++g.skipNotMain; SafeRelease(sceneRTV); SafeRelease(sceneDSV); return; }
    }
    if (!g.resTried) CreateResources(g, dev);
    if (!g.resOk) { SafeRelease(sceneRTV); SafeRelease(sceneDSV); return; }

    auto& sd = rss->GetRuntimeData();
    const RE::NiPoint3 pa = sd.posAdjust.getEye(0);
    const auto view = sd.cameraData.getEye(0);
    const DirectX::SimpleMath::Matrix M = view.viewProjMat;
    const RE::NiPoint3 root{g.pts[0], g.pts[1], g.pts[2]};
    if (g.convention < 0 || g.draws % 600 == 0) {
        if (!CheckCamera(g, M, pa, root)) { ++g.skipCamera; SafeRelease(sceneRTV); SafeRelease(sceneDSV); return; }
    }

    g.verts.clear();
    const std::uint32_t P = g.P;
    for (std::uint32_t s = 0; s < (g.testLines ? g.S : 0u); ++s) {
        for (std::uint32_t j = 0; j + 1 < P; ++j) {
            const float* a = &g.pts[(std::size_t(s) * P + j) * 3];
            const float* b = a + 3;
            const Clip ca = Project(M, g.convention, a[0] - pa.x, a[1] - pa.y, a[2] - pa.z);
            const Clip cb = Project(M, g.convention, b[0] - pa.x, b[1] - pa.y, b[2] - pa.z);
            if (!(ca.w > 1e-3f) || !(cb.w > 1e-3f)) continue;
            const float m = s < g.mob.size() ? std::clamp(g.mob[s], 0.0f, 1.0f) : 1.0f;
            const float u0 = 0.6f + 0.4f * float(j) / float(P - 1), u1 = 0.6f + 0.4f * float(j + 1) / float(P - 1);
            const float r = 0.1f + 0.9f * m, gg = 0.2f, bl = 1.0f - 0.9f * m;
            g.verts.push_back({{ca.x, ca.y, ca.z, ca.w}, {r * u0, gg * u0, bl * u0, 1.0f}});
            g.verts.push_back({{cb.x, cb.y, cb.z, cb.w}, {r * u1, gg * u1, bl * u1, 1.0f}});
        }
    }
    const UINT n = UINT(g.verts.size());
    if (n) {
        D3D11_MAPPED_SUBRESOURCE ms{};
        if (!EnsureVB(g, dev, n) || FAILED(ctx->Map(g.vb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) { SafeRelease(sceneRTV); SafeRelease(sceneDSV); return; }
        std::memcpy(ms.pData, g.verts.data(), n * sizeof(Vtx));
        ctx->Unmap(g.vb, 0);
    }

    SavedDrawState saved;
    saved.Save(ctx);

    const auto& ds = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
    auto* dsv = sceneDSV ? sceneDSV : (g.entryValid && g.entryRO ? g.entryRO : reinterpret_cast<ID3D11DepthStencilView*>(ds.readOnlyViews[0] ? ds.readOnlyViews[0] : ds.views[0]));

    ctx->OMSetRenderTargets(1, &sceneRTV, dsv);
    ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    ctx->OMSetDepthStencilState(g.reverseZ ? g.dsGE : g.dsLE, 0);
    ctx->RSSetState(g.rs);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    ctx->IASetInputLayout(g.il);
    const UINT stride = sizeof(Vtx), off = 0;
    ctx->IASetVertexBuffers(0, 1, &g.vb, &stride, &off);
    ctx->VSSetShader(g.vs, nullptr, 0);
    ctx->PSSetShader(g.ps, nullptr, 0);
    ctx->GSSetShader(nullptr, nullptr, 0);
    ctx->HSSetShader(nullptr, nullptr, 0);
    ctx->DSSetShader(nullptr, nullptr, 0);
    if (n) ctx->Draw(n, 0);
    DrawCoat(g, dev, ctx, M, pa, sceneRTV);

    saved.Restore(ctx);

    SafeRelease(sceneRTV);
    SafeRelease(sceneDSV);
    g.drawnSerial = g.serial;
    g.drawnFrame = frame;
    if (n && g.draws++ == 0) spdlog::info("renderer: first test-line draw: {} line vertices", n);
    if (!n) ++g.draws;
}

constexpr std::size_t kMaxMVHairs = 32;
constexpr float kMVJump = 256.0f;
constexpr float kMVPull = 0.05f;
constexpr float kMVTolerance = 0.15f;
constexpr float kMVDebug = 0.03f;

struct MVHair {
    MVHair() = default;
    MVHair(const MVHair&) = delete;
    MVHair& operator=(const MVHair&) = delete;
    ~MVHair() {
        SafeRelease(diffuse);
        SafeRelease(csVerts); SafeRelease(csBones); SafeRelease(csFilm);
        SafeRelease(cbVerts); SafeRelease(cbBones); SafeRelease(cbFilm);
    }
    std::uintptr_t key = 0;
    bool player = false;
    hsp::mv::Mesh mesh;
    ID3D11ShaderResourceView* diffuse = nullptr;
    std::uint32_t maxBone = 0;
    hsp::mv::Hair gpu;
    bool built = false;
    std::vector<float> lastVerts;
    std::vector<float> pendVerts;

    std::vector<float> probeCur, probePrev;
    float at[4] = {0, 0, 0, 0}, atPrev[4] = {0, 0, 0, 0};
    bool direct = false, pushed = false;
    std::vector<float> curBones, prevBones;
    std::vector<float> relCur, relPrev;
    bool submitted = false, changed = false;
    std::uint64_t lastPass = 0;
    std::uint32_t lastCounter = 0;
    std::uint64_t seenPass = 0;

    std::vector<float> coat;
    std::vector<float> coatId;
    std::vector<float> coatUp;
    float coatMax = 0;
    float coatTint[3] = {1, 1, 1}, coatHue[3] = {1, 1, 1}, coatHead[3] = {0, 0, 0};
    bool coatHeadOk = false;
    std::uint64_t coatSeen = 0;
    std::uint64_t coatSerial = 0, coatDrawnSerial = 0;
    std::uint64_t coatDraws = 0;
    bool coatFailed = false;
    std::uint64_t coatDrawnPass = 0;
    ID3D11Buffer *cbVerts = nullptr, *cbBones = nullptr, *cbFilm = nullptr;
    ID3D11ShaderResourceView *csVerts = nullptr, *csBones = nullptr, *csFilm = nullptr;
    std::uint32_t cBoneCap = 0;
    std::vector<float> coatBones;
    bool coatHullChecked = false;
    std::vector<std::uint32_t> coatHullBones;
};

struct MVState {
    std::mutex m;
    MotionVectorSettings cfg;
    bool cfgLogged = false;
    std::vector<std::unique_ptr<MVHair>> hairs;
    hsp::mv::Pass pass;
    bool passTried = false;
    bool npcCoat = false;
    bool extCoat = false;
    bool coatNow = false;

    bool now = false;
    bool first = false;
    bool mvNow = false;
    std::uint64_t passNo = 0;
    std::uint32_t lastCounter = 0;
    int counterSame = 0;
    bool counterBad = false;
    std::uint32_t curCounter = 0;
    bool counterOk = false;
    std::chrono::steady_clock::time_point lastPassAt{};
    bool gap = false;

    ID3D11Resource* depthTex = nullptr;
    ID3D11ShaderResourceView* depthSRV = nullptr;
    DXGI_FORMAT depthFmt = DXGI_FORMAT_UNKNOWN;
    std::vector<std::string> offLogged;

    std::uint64_t passes = 0, hairDraws = 0, skipFirst = 0, skipSameFrame = 0, skipUnchanged = 0, skipNoPrev = 0,
                  skipJump = 0, skipNotMain = 0, skipOther = 0, totalDraws = 0;
    double ms = 0;
    std::chrono::steady_clock::time_point logAt{};
    std::string summary;

    std::uint64_t coatFrames = 0, coatDraws = 0, coatSkipCamera = 0;
    std::uint32_t coatPeak = 0;
    double coatMs = 0;
    std::string coatSummary;

    std::uint64_t extCoatFrames = 0, extCoatDraws = 0, extCoatSkips = 0;
    std::uint32_t extCoatPeak = 0;
    float extCoatMax = 0, extMainMax = 0;
    bool extCoatFilm = false;
};

MVState& MV() { static MVState* s = new MVState(); return *s; }

void MVOff(MVState& s, const std::string& why) {
    if (std::find(s.offLogged.begin(), s.offLogged.end(), why) != s.offLogged.end()) return;
    if (s.offLogged.size() < 32) s.offLogged.push_back(why);
    spdlog::warn("renderer: hair motion vectors not drawn: {}", why);
}

MVHair* FindHair(MVState& s, std::uintptr_t key) {
    for (auto& h : s.hairs)
        if (h->key == key) return h.get();
    return nullptr;
}

void BeginMotionPass() {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    s.now = false;
    s.mvNow = false;
    s.coatNow = false;
    if (!s.cfg.on && !s.npcCoat && !s.extCoat) return;
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    if (!renderer) return;
    auto& rd = renderer->GetRuntimeData();
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
    if (!ctx) return;
    const State& g = G();
    auto* mainDepth = reinterpret_cast<ID3D11Resource*>(renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN].texture);
    auto* mvTex = reinterpret_cast<ID3D11Resource*>(rd.renderTargets[RE::RENDER_TARGETS::kMOTION_VECTOR].texture);
    if (!g.entryValid || !g.entryRO || !mainDepth || g.entryDepthTex != mainDepth || !mvTex) { ++s.skipNotMain; return; }
    D3D11_TEXTURE2D_DESC md{};
    {
        ID3D11Texture2D* t = nullptr;
        if (FAILED(mvTex->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&t))) || !t) { ++s.skipNotMain; return; }
        t->GetDesc(&md);
        t->Release();
    }
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    ctx->RSGetViewports(&nvp, &vp);
    if (!nvp || vp.Width < 0.3f * float(md.Width) || vp.Height < 0.3f * float(md.Height)) { ++s.skipNotMain; return; }
    {
        ID3D11RenderTargetView* rtv = nullptr;
        ctx->OMGetRenderTargets(1, &rtv, nullptr);
        int idx = -2;
        if (rtv) {
            ID3D11Resource* r = nullptr;
            rtv->GetResource(&r);
            idx = FindTarget(rd, r);
            SafeRelease(r);
            SafeRelease(rtv);
        }
        if (idx != -2 && idx != int(RE::RENDER_TARGETS::kMAIN)) { ++s.skipNotMain; return; }
    }

    std::uint32_t counter = 0;
    bool haveCounter = false;
    if (!s.counterBad) {
        if (auto* st = RE::BSGraphics::State::GetSingleton()) {
            counter = st->GetFrameCount();
            haveCounter = true;
        }
    }
    if (haveCounter && s.passNo && counter == s.lastCounter) {
        if (++s.counterSame <= 120) { ++s.skipSameFrame; return; }
        s.counterBad = true;
        spdlog::warn("renderer: the renderer's frame counter stays at {}: hair motion vectors count main passes instead", counter);
    } else {
        s.counterSame = 0;
    }
    s.lastCounter = counter;
    s.curCounter = counter;
    s.counterOk = haveCounter && !s.counterBad;
    const auto now = std::chrono::steady_clock::now();
    s.gap = s.lastPassAt.time_since_epoch().count() == 0 || now - s.lastPassAt > std::chrono::milliseconds(250);
    s.lastPassAt = now;
    ++s.passNo;
    auto* pc = RE::PlayerCamera::GetSingleton();
    const bool first = pc && pc->IsInFirstPerson();
    if (first && s.cfg.on) ++s.skipFirst;

    s.first = first;
    s.mvNow = s.cfg.on;

    s.coatNow = s.extCoat && !first;

    s.now = s.mvNow || s.npcCoat || s.coatNow;
}

struct ClipD { double x, y, z, w; };
ClipD ProjectD(const DirectX::SimpleMath::Matrix& M, int conv, double x, double y, double z) {
    const double v[4] = {x, y, z, 1.0};
    double o[4];
    for (int k = 0; k < 4; ++k) {
        o[k] = 0;
        for (int i = 0; i < 4; ++i) o[k] += conv == 0 ? v[i] * double(M.m[i][k]) : double(M.m[k][i]) * v[i];
    }
    return {o[0], o[1], o[2], o[3]};
}

void RowVec(const DirectX::SimpleMath::Matrix& M, int conv, float out[16]) {
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) out[r * 4 + k] = conv == 0 ? M.m[r][k] : M.m[k][r];
}

bool SkinProbe(const MVHair& h, const std::vector<float>& verts, const std::vector<float>& bones, RE::NiPoint3& out, bool prev = false) {
    const std::uint32_t pt = h.mesh.points / 2, v = pt * 2;
    if ((!h.direct && verts.size() < std::size_t(v + 1) * 4) || h.mesh.boneIdx.size() < std::size_t(pt + 1) * 4) return false;
    const float* p = h.direct ? (prev ? h.atPrev : h.at) : &verts[v * 4];
    const double px = p[0], py = p[1], pz = p[2];
    const std::size_t nb = bones.size() / 12;
    double w[3] = {0, 0, 0};
    for (int q = 0; q < 4; ++q) {
        const std::uint32_t b = h.mesh.boneIdx[pt * 4 + q];
        const float wt = h.mesh.weights[pt * 4 + q];
        if (!(wt > 0)) continue;
        if (b >= nb) return false;
        for (int r = 0; r < 3; ++r) {
            const float* row = &bones[std::size_t(b) * 12 + r * 4];
            w[r] += wt * (row[0] * px + row[1] * py + row[2] * pz + row[3]);
        }
    }
    out = {float(w[0]), float(w[1]), float(w[2])};
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
}

float BoneJump(const MVHair& h) {
    float mx = 0;
    const std::size_t nb = std::min(h.curBones.size(), h.prevBones.size()) / 12;
    for (std::size_t b = 0; b < nb; ++b) {
        const float dx = h.curBones[b * 12 + 3] - h.prevBones[b * 12 + 3], dy = h.curBones[b * 12 + 7] - h.prevBones[b * 12 + 7],
                    dz = h.curBones[b * 12 + 11] - h.prevBones[b * 12 + 11];
        mx = std::max(mx, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    return mx;
}

bool EnsureDepthSRV(MVState& s, ID3D11Device* dev, ID3D11Resource* tex) {
    if (s.depthSRV && s.depthTex == tex) return true;
    SafeRelease(s.depthSRV);
    s.depthTex = tex;
    ID3D11Texture2D* t = nullptr;
    if (!tex || FAILED(tex->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&t))) || !t) {
        MVOff(s, "the scene depth is not a 2D texture");
        return false;
    }
    D3D11_TEXTURE2D_DESC d{};
    t->GetDesc(&d);
    t->Release();
    DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN;
    switch (d.Format) {
    case DXGI_FORMAT_R24G8_TYPELESS: f = DXGI_FORMAT_R24_UNORM_X8_TYPELESS; break;
    case DXGI_FORMAT_R32_TYPELESS: f = DXGI_FORMAT_R32_FLOAT; break;
    case DXGI_FORMAT_R32G8X24_TYPELESS: f = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS; break;
    case DXGI_FORMAT_R16_TYPELESS: f = DXGI_FORMAT_R16_UNORM; break;
    default: break;
    }
    if (f == DXGI_FORMAT_UNKNOWN || !(d.BindFlags & D3D11_BIND_SHADER_RESOURCE) || d.SampleDesc.Count != 1 || d.ArraySize != 1) {
        MVOff(s, std::format("the scene depth is not readable (format {}, bind flags {:X}, samples {})", int(d.Format), d.BindFlags, d.SampleDesc.Count));
        return false;
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
    vd.Format = f;
    vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    vd.Texture2D.MostDetailedMip = 0;
    vd.Texture2D.MipLevels = 1;
    if (FAILED(dev->CreateShaderResourceView(tex, &vd, &s.depthSRV)) || !s.depthSRV) {
        s.depthSRV = nullptr;
        MVOff(s, "could not create a view of the scene depth");
        return false;
    }
    s.depthFmt = d.Format;
    return true;
}

bool EnsureMVPass(MVState& s, ID3D11Device* dev) {
    if (s.passTried) return s.pass.Ready();
    s.passTried = true;
    HMODULE dc = ::LoadLibraryW(L"d3dcompiler_47.dll");
    auto compile = dc ? reinterpret_cast<hsp::mv::Pass::CompileFn>(::GetProcAddress(dc, "D3DCompile")) : nullptr;
    std::string err;
    if (!s.pass.Init(dev, compile, err)) {
        MVOff(s, "pass could not be created: " + err);
        return false;
    }
    spdlog::info("renderer: hair motion vector pass ready");
    return true;
}

bool EnsureHairGpu(MVState& s, MVHair& h, ID3D11Device* dev) {
    if (!h.built) {
        h.built = true;
        std::string err;
        if (!h.gpu.Build(dev, h.mesh, err)) MVOff(s, std::format("hair {:X}: {}", h.key, err));
        else
            spdlog::info("renderer: hair motion vectors: {} hair {:X} ready ({} strands x {} points, alpha test {:.2f})",
                         h.player ? "player" : "NPC", h.key, h.mesh.strands, h.mesh.points, h.mesh.alphaRef);
    }
    return h.gpu.Ready();
}

void RunMotionPass(MVState& s) {
    ++s.passes;
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    auto* rss = RE::BSGraphics::RendererShadowState::GetSingleton();
    if (!renderer || !rss) return;
    auto& rd = renderer->GetRuntimeData();
    auto* dev = reinterpret_cast<ID3D11Device*>(rd.forwarder);
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
    if (!dev || !ctx) return;
    State& g = G();
    auto& sd = rss->GetRuntimeData();
    const RE::NiPoint3 pa = sd.posAdjust.getEye(0), ppa = sd.previousPosAdjust.getEye(0);
    const float camMove = (pa - ppa).Length();

    std::vector<MVHair*> draw;
    for (auto& hp : s.hairs) {
        MVHair& h = *hp;
        if (!h.submitted) continue;
        h.submitted = false;
        if (s.first && h.player) continue;

        const bool seqOk = s.counterOk ? h.lastCounter + 1u == s.curCounter : h.lastPass + 1 == s.passNo;
        const bool prevOk = h.lastPass != 0 && seqOk && !s.gap && h.prevBones.size() == h.curBones.size();
        h.lastPass = s.passNo;
        h.lastCounter = s.curCounter;
        bool ok = EnsureHairGpu(s, h, dev);
        if (!ok) ++s.skipOther;
        if (ok && h.changed && h.direct) {
            if (!h.pushed) { ++s.skipOther; h.lastPass = 0; h.probeCur.clear(); ok = false; }
        } else if (ok && h.changed) {
            if (h.gpu.PushVerts(ctx, h.pendVerts.data(), h.pendVerts.size())) {
                std::swap(h.pendVerts, h.lastVerts);
            } else {
                ++s.skipOther;
                h.lastVerts.clear();
                h.lastPass = 0;
                ok = false;
            }
        }
        if (!ok) {
        } else if (!prevOk) {
            ++s.skipNoPrev;
            ok = false;
        } else if (!h.changed) {
            ++s.skipUnchanged;
            ok = false;
        } else if (camMove > kMVJump || BoneJump(h) > kMVJump) {
            ++s.skipJump;
            ok = false;
        }
        if (ok) {
            h.relCur = h.curBones;
            h.relPrev = h.prevBones;
            for (std::size_t b = 0; b < h.relCur.size() / 12; ++b) {
                h.relCur[b * 12 + 3] -= pa.x; h.relCur[b * 12 + 7] -= pa.y; h.relCur[b * 12 + 11] -= pa.z;
                h.relPrev[b * 12 + 3] -= ppa.x; h.relPrev[b * 12 + 7] -= ppa.y; h.relPrev[b * 12 + 11] -= ppa.z;
            }
            draw.push_back(&h);
        }
        h.prevBones = h.curBones;
    }
    if (draw.empty()) return;

    auto& mvRT = rd.renderTargets[RE::RENDER_TARGETS::kMOTION_VECTOR];
    auto* mvRTV = reinterpret_cast<ID3D11RenderTargetView*>(mvRT.RTV);
    D3D11_TEXTURE2D_DESC md{};
    if (auto* mvTex = reinterpret_cast<ID3D11Texture2D*>(mvRT.texture)) mvTex->GetDesc(&md);
    if (!mvRTV || md.Format != DXGI_FORMAT_R16G16_FLOAT) {
        MVOff(s, std::format("the motion-vector target is {} (format {}), expected R16G16_FLOAT", mvRTV ? "there" : "missing", int(md.Format)));
        ++s.skipOther;
        return;
    }
    if (!g.entryRO || !EnsureDepthSRV(s, dev, g.entryDepthTex) || !EnsureMVPass(s, dev)) { ++s.skipOther; return; }

    const auto view = sd.cameraData.getEye(0);
    RE::NiPoint3 probe{}, probePrev{};
    MVHair* ph = nullptr;
    for (auto* h : draw) {
        RE::NiPoint3 p{};
        if (!SkinProbe(*h, h->lastVerts, h->curBones, p)) continue;
        if (g.convention >= 0 && !(ProjectD(view.viewProjMat, g.convention, p.x - pa.x, p.y - pa.y, p.z - pa.z).w > 1e-3)) continue;
        probe = p;
        ph = h;
        break;
    }
    if (!ph) { ++s.skipOther; return; }
    if (g.convention < 0 || s.passes % 600 == 1) {
        if (!CheckCamera(g, view.viewProjMat, pa, probe)) { ++s.skipOther; return; }
    }
    const int conv = g.convention;
    RE::NiPoint3 cam = pa;
    if (auto* c = RE::Main::WorldRootCamera()) cam = c->world.translate;
    const ClipD c1 = ProjectD(view.viewProjMat, conv, probe.x - pa.x, probe.y - pa.y, probe.z - pa.z);
    const ClipD c2 = ProjectD(view.viewProjMat, conv, cam.x + (probe.x - cam.x) * 4.0 - pa.x, cam.y + (probe.y - cam.y) * 4.0 - pa.y,
                              cam.z + (probe.z - cam.z) * 4.0 - pa.z);
    if (!(c1.w > 1e-3) || !(c2.w > c1.w + 1e-3)) { ++s.skipOther; return; }
    const double A = (c1.z - c2.z) / (c1.w - c2.w), B = c1.z - A * c1.w;
    if (!std::isfinite(A) || !std::isfinite(B) || std::fabs(B) < 1e-6) { MVOff(s, std::format("projection depth fit failed (A {}, B {})", A, B)); ++s.skipOther; return; }
    const bool reverseZ = B > 0;
    {
        const ClipD u = ProjectD(view.viewProjMatrixUnjittered, conv, probe.x - pa.x, probe.y - pa.y, probe.z - pa.z);
        if (!(u.w > 1e-3) || std::fabs(u.x / u.w - c1.x / c1.w) > 0.02 || std::fabs(u.y / u.w - c1.y / c1.w) > 0.02) {
            MVOff(s, std::format("the unjittered view-projection does not match the jittered one (ndc {:.3f},{:.3f} vs {:.3f},{:.3f})",
                                 u.x / u.w, u.y / u.w, c1.x / c1.w, c1.y / c1.w));
            ++s.skipOther;
            return;
        }

        const auto& pv = ph->pendVerts.size() == ph->lastVerts.size() ? ph->pendVerts : ph->lastVerts;
        if (SkinProbe(*ph, pv, ph->relPrev, probePrev, true)) {
            const ClipD p = ProjectD(view.previousViewProjMatrixUnjittered, conv, probePrev.x, probePrev.y, probePrev.z);
            if (!(p.w > 1e-3)) { ++s.skipOther; MVOff(s, "no previous-frame view-projection"); return; }
            if (std::fabs(p.x / p.w - u.x / u.w) > 1.0 || std::fabs(p.y / p.w - u.y / u.w) > 1.0) { ++s.skipJump; return; }
        }
    }
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    ctx->RSGetViewports(&nvp, &vp);
    const float mipBias = std::clamp(std::log2(std::max(vp.Width, 1.0f) / float(std::max(md.Width, 1u))) - 1.0f, -3.0f, 0.0f);
    const double lsb = s.depthFmt == DXGI_FORMAT_R16_TYPELESS ? 1.0 / 65535.0 : 1.0 / 16777215.0;

    hsp::mv::Frame fr;
    fr.rtv = mvRTV;
    fr.depthRO = g.entryRO;
    fr.depthSRV = s.depthSRV;
    fr.reverseZ = reverseZ;
    RowVec(view.viewProjMat, conv, fr.cb.vp);
    RowVec(view.viewProjMatrixUnjittered, conv, fr.cb.vpCur);
    RowVec(view.previousViewProjMatrixUnjittered, conv, fr.cb.vpPrev);
    fr.cb.cam[0] = cam.x - pa.x; fr.cb.cam[1] = cam.y - pa.y; fr.cb.cam[2] = cam.z - pa.z;
    fr.cb.prm[1] = mipBias; fr.cb.prm[2] = kMVPull; fr.cb.prm[3] = kMVTolerance;
    fr.cb.depth[0] = float(A); fr.cb.depth[1] = float(B); fr.cb.depth[2] = float(4.0 * lsb / std::fabs(B));
    fr.cb.depth[3] = s.cfg.debug ? 1.0f : 0.0f;
    fr.cb.dbg[0] = kMVDebug; fr.cb.dbg[1] = kMVDebug;

    std::vector<hsp::mv::Item> items;
    for (auto* h : draw) {
        const std::uint32_t nb = std::uint32_t(h->relCur.size() / 12);
        if (nb <= h->maxBone) { MVOff(s, std::format("hair {:X}: {} bones submitted, the mesh uses bone {}", h->key, nb, h->maxBone)); ++s.skipOther; continue; }
        if (!h->gpu.SetBones(dev, ctx, h->relCur.data(), h->relPrev.data(), nb)) { ++s.skipOther; continue; }
        items.push_back({&h->gpu});
    }
    const int drawn = s.pass.Draw(ctx, fr, items);
    s.hairDraws += std::uint64_t(drawn);
    if (drawn > 0 && s.totalDraws == 0)
        spdlog::info("renderer: hair motion vectors: first draw ({} hair(s){}) into the {}x{} motion-vector target, viewport {:.0f}x{:.0f}, "
                     "depth format {} ({}), NDC depth = {:.6f} + {:.4f} / w, mip bias {:.2f}",
                     drawn, s.cfg.debug ? ", DEBUG constant vector" : "", md.Width, md.Height, vp.Width, vp.Height, int(s.depthFmt),
                     reverseZ ? "reverse Z" : "normal Z", A, B, mipBias);
    s.totalDraws += std::uint64_t(drawn);
}

const std::vector<float>& FrameVerts(const MVHair& h) { return h.changed ? h.pendVerts : h.lastVerts; }

bool CoatWanted(const MVState& s, const MVHair& h) {
    return h.submitted && !h.coatFailed && h.coatMax > 0.002f && h.coat.size() == h.mesh.strands && s.passNo - h.coatSeen <= 600 &&
           (s.counterOk || h.coatSerial != h.coatDrawnSerial) && (h.player ? s.coatNow : s.npcCoat);
}

bool DrawNpcCoat(State& g, MVState& s, MVHair& h, ID3D11Device* dev, ID3D11DeviceContext* ctx, const DirectX::SimpleMath::Matrix& M,
                 const RE::NiPoint3& pa, ID3D11RenderTargetView* rtv, int shared = 0) {
    const auto& verts = FrameVerts(h);
    const std::uint32_t nv = h.mesh.vertexCount();
    const std::size_t nb = h.curBones.size() / 12;
    if (verts.size() != std::size_t(nv) * 4 || !nb || nb <= h.maxBone) return false;
    if (!EnsureHairGpu(s, h, dev)) return false;
    if (!h.coatHullChecked) {
        h.coatHullChecked = true;
        std::vector<std::uint8_t> used(std::size_t(h.maxBone) + 1, 0);
        bool convex = h.mesh.weights.size() == h.mesh.boneIdx.size() && !h.mesh.weights.empty();
        for (std::size_t i = 0; convex && i + 3 < h.mesh.weights.size(); i += 4) {
            float sum = 0;
            for (int k = 0; k < 4; ++k) {
                const float w = h.mesh.weights[i + k];
                if (!(w >= 0.0f)) { convex = false; break; }
                sum += w;
                if (w > 0) used[h.mesh.boneIdx[i + k]] = 1;
            }
            if (!(std::fabs(sum - 1.0f) <= 1e-3f)) convex = false;
        }
        for (std::uint32_t b = 0; convex && b < used.size(); ++b)
            if (used[b]) h.coatHullBones.push_back(b);
        spdlog::info("renderer: clearcoat on {} {:X}: scene copy bounded by {}", h.player ? "the player's added hair" : "NPC hair", h.key,
                     h.coatHullBones.empty() ? std::string("sample points (weights not convex)")
                                             : std::format("the hair's box on its {} bone(s)", h.coatHullBones.size()));
    }
    if (!h.cbVerts || nb > h.cBoneCap) {
        bool ok = true;
        if (!h.cbVerts)
            ok = MakeBuffer(dev, nv * 16, DXGI_FORMAT_R32G32B32A32_FLOAT, nv, nullptr, true, h.cbVerts, h.csVerts) &&
                 MakeBuffer(dev, h.mesh.strands * 8, DXGI_FORMAT_R32_FLOAT, h.mesh.strands * 2, nullptr, true, h.cbFilm, h.csFilm);
        if (ok && nb > h.cBoneCap) {
            const UINT cap = UINT(std::max<std::size_t>(nb, 64));
            ok = MakeBuffer(dev, cap * 3 * 16, DXGI_FORMAT_R32G32B32A32_FLOAT, cap * 3, nullptr, true, h.cbBones, h.csBones);
            h.cBoneCap = ok ? cap : 0;
        }
        if (!ok) {
            h.coatFailed = true;
            SafeRelease(h.csVerts); SafeRelease(h.csBones); SafeRelease(h.csFilm);
            SafeRelease(h.cbVerts); SafeRelease(h.cbBones); SafeRelease(h.cbFilm);
            spdlog::warn("renderer: clearcoat off for NPC hair {:X}: its buffers could not be created", h.key);
            return false;
        }
    }

    h.coatBones.resize(nb * 12);
    for (std::size_t b = 0; b < nb; ++b)
        for (int r = 0; r < 3; ++r) {
            const float* src = &h.curBones[b * 12 + r * 4];
            float* dst = &h.coatBones[b * 12 + r * 4];
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            dst[3] = src[3] - (r == 0 ? pa.x : r == 1 ? pa.y : pa.z);
        }

    const bool ids = !h.coat.empty() && h.coatId.size() == h.coat.size();
    if (ids) {
        h.coatUp.assign(h.coat.begin(), h.coat.end());
        h.coatUp.insert(h.coatUp.end(), h.coatId.begin(), h.coatId.end());
    }
    const std::vector<float>& filmUp = ids ? h.coatUp : h.coat;
    if (!Upload(ctx, h.cbVerts, verts.data(), verts.size() * 4) || !Upload(ctx, h.cbBones, h.coatBones.data(), h.coatBones.size() * 4) ||
        !Upload(ctx, h.cbFilm, filmUp.data(), filmUp.size() * 4))
        return false;
    CoatDraw d;
    d.strands = h.mesh.strands;
    d.points = h.mesh.points;
    d.boneIdx = &h.mesh.boneIdx;
    d.weights = &h.mesh.weights;
    d.verts = &verts;
    d.bones = &h.curBones;
    d.srv[0] = h.csVerts; d.srv[1] = h.gpu.UVView(); d.srv[2] = h.gpu.SkinIdxView(); d.srv[3] = h.gpu.SkinWView();
    d.srv[4] = h.csBones; d.srv[5] = h.csFilm;
    d.index = h.gpu.IndexBuffer();
    d.indexCount = h.gpu.IndexCount();
    d.diffuse = h.diffuse;
    d.alphaRef = h.mesh.alphaRef;
    for (int k = 0; k < 3; ++k) { d.hue[k] = h.coatHue[k]; d.tint[k] = h.coatTint[k]; d.headW[k] = h.coatHead[k]; }
    d.head = h.coatHeadOk;
    d.hullBones = h.coatHullBones.empty() ? nullptr : &h.coatHullBones;
    d.glintIds = ids ? h.mesh.strands : 0u;
    d.shared = shared;
    ID3D11ShaderResourceView* none = nullptr;
    ctx->PSSetShaderResources(7, 1, &none);
    float sun = 0, outdoors = 0;
    if (!DrawCoatMesh(g, dev, ctx, M, pa, rtv, d, sun, outdoors)) return false;
    h.coatDrawnSerial = h.coatSerial;
    h.coatDrawnPass = s.passNo;
    if (h.coatDraws++ == 0)
        spdlog::info("renderer: first clearcoat draw on {} {:X} ({} strands, film up to {:.2f}{}, sun {:.2f}, outdoors {}, scene depth {})",
                     h.player ? "the player's added hair" : "NPC hair", h.key, h.mesh.strands, h.coatMax,
                     shared == 2 ? ", the hair's own scene copy, glint from the parent strands" : shared == 1 ? ", multiplier" : "", sun,
                     outdoors, g.entryValid ? "from entry" : "fallback");
    return true;
}

void DrawHairCoats() {
    State& g = G();
    MVState& s = MV();
    std::scoped_lock lock(g.m, s.m);
    if (!s.now || !g.coatCfg.on || !(s.npcCoat || s.coatNow)) return;

    MVHair* wet[kMaxMVHairs]{};
    std::size_t n = 0;
    bool extLeftOut = false;
    for (int pass = 0; pass < 2; ++pass)
        for (auto& hp : s.hairs) {
            MVHair& h = *hp;
            if (h.player != (pass == 0) || n >= kMaxMVHairs || !CoatWanted(s, h)) continue;
            if (h.player && !g.coatCall) { extLeftOut = true; continue; }
            wet[n++] = &h;
        }
    if (extLeftOut) ++s.extCoatSkips;
    if (!n) return;
    const auto t0 = std::chrono::steady_clock::now();
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    auto* rss = RE::BSGraphics::RendererShadowState::GetSingleton();
    if (!renderer || !rss) return;
    auto& rd = renderer->GetRuntimeData();
    auto* dev = reinterpret_cast<ID3D11Device*>(rd.forwarder);
    auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
    if (!dev || !ctx) return;
    if (!g.resTried) CreateResources(g, dev);
    if (!g.coatTried) CreateCoat(g, dev);
    if (!g.resOk || !g.coatOk) return;

    ID3D11RenderTargetView* sceneRTV = nullptr;
    ID3D11DepthStencilView* sceneDSV = nullptr;
    ctx->OMGetRenderTargets(1, &sceneRTV, &sceneDSV);
    if (!sceneRTV && rd.renderTargets[RE::RENDER_TARGETS::kMAIN].RTV) {
        sceneRTV = reinterpret_cast<ID3D11RenderTargetView*>(rd.renderTargets[RE::RENDER_TARGETS::kMAIN].RTV);
        sceneRTV->AddRef();
    }
    if (!sceneRTV) { SafeRelease(sceneDSV); return; }

    auto& sd = rss->GetRuntimeData();
    const RE::NiPoint3 pa = sd.posAdjust.getEye(0);
    const auto view = sd.cameraData.getEye(0);
    const DirectX::SimpleMath::Matrix M = view.viewProjMat;
    if (g.convention < 0) {
        RE::NiPoint3 probe{};
        bool ok = false;
        for (std::size_t i = 0; i < n && !ok; ++i) ok = SkinProbe(*wet[i], FrameVerts(*wet[i]), wet[i]->curBones, probe);
        if (!ok || !CheckCamera(g, M, pa, probe)) {
            ++s.coatSkipCamera;
            SafeRelease(sceneRTV);
            SafeRelease(sceneDSV);
            return;
        }
    }
    SavedDrawState saved;
    saved.Save(ctx);

    const auto& ds = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
    auto* dsv = sceneDSV ? sceneDSV : (g.entryValid && g.entryRO ? g.entryRO : reinterpret_cast<ID3D11DepthStencilView*>(ds.readOnlyViews[0] ? ds.readOnlyViews[0] : ds.views[0]));
    ctx->OMSetRenderTargets(1, &sceneRTV, dsv);
    ctx->OMSetDepthStencilState(g.reverseZ ? g.dsGE : g.dsLE, 0);
    ctx->RSSetState(g.rs);
    ctx->GSSetShader(nullptr, nullptr, 0);
    ctx->HSSetShader(nullptr, nullptr, 0);
    ctx->DSSetShader(nullptr, nullptr, 0);
    std::uint32_t drawn = 0, drawnExt = 0;
    float extMax = 0;
    for (std::size_t i = 0; i < n; ++i) {
        MVHair& h = *wet[i];
        if (!DrawNpcCoat(g, s, h, dev, ctx, M, pa, sceneRTV, h.player ? g.coatCall : 0)) continue;
        if (h.player) { ++drawnExt; extMax = std::max(extMax, h.coatMax); }
        else ++drawn;
    }
    saved.Restore(ctx);
    SafeRelease(sceneRTV);
    SafeRelease(sceneDSV);
    if (drawn || !drawnExt) {
        ++s.coatFrames;
        s.coatDraws += drawn;
        s.coatPeak = std::max(s.coatPeak, drawn);
        s.coatMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (drawnExt) {
        ++s.extCoatFrames;
        s.extCoatDraws += drawnExt;
        s.extCoatPeak = std::max(s.extCoatPeak, drawnExt);
        s.extCoatMax = std::max(s.extCoatMax, extMax);
        s.extMainMax = std::max(s.extMainMax, g.coatMaxNow);
        s.extCoatFilm = g.coatCall == 2;
    }
}

void PrepareExtCoats() {
    State& g = G();
    MVState& s = MV();
    std::scoped_lock lock(g.m, s.m);
    g.coatCall = 0;
    g.extPts.clear();
    if (!s.now || !s.coatNow || !g.coatCfg.on) return;
    for (auto& hp : s.hairs) {
        const MVHair& h = *hp;
        if (!h.player || !CoatWanted(s, h)) continue;
        const auto& fv = FrameVerts(h);
        const std::size_t nb = h.curBones.size() / 12;
        if (fv.size() != std::size_t(h.mesh.vertexCount()) * 4 || !nb || nb <= h.maxBone) continue;
        __m128 lo4 = _mm_set1_ps(1e30f), hi4 = _mm_set1_ps(-1e30f);
        for (std::size_t v = 0; v + 3 < fv.size(); v += 4) {
            const __m128 q = _mm_loadu_ps(&fv[v]);
            lo4 = _mm_min_ps(q, lo4);
            hi4 = _mm_max_ps(q, hi4);
        }
        alignas(16) float lo[4], hi[4];
        _mm_store_ps(lo, lo4);
        _mm_store_ps(hi, hi4);
        if (!(hi[0] >= lo[0])) continue;
        for (std::uint32_t b = 0; b <= h.maxBone; ++b)
            for (int corner = 0; corner < 8; ++corner) {
                const float px = (corner & 1) ? hi[0] : lo[0], py = (corner & 2) ? hi[1] : lo[1], pz = (corner & 4) ? hi[2] : lo[2];
                for (int r = 0; r < 3; ++r) {
                    const float* row = &h.curBones[std::size_t(b) * 12 + r * 4];
                    g.extPts.push_back(row[0] * px + row[1] * py + row[2] * pz + row[3]);
                }
            }
    }
}

void MVSummary(MVState& s) {
    const auto now = std::chrono::steady_clock::now();
    if (s.logAt.time_since_epoch().count() == 0) { s.logAt = now; return; }
    if (now - s.logAt < std::chrono::seconds(10)) return;
    s.logAt = now;

    const std::string coat =
        s.coatFrames ? std::format("{} draws in {} frames (up to {} hair(s) at once{}), {:.3f} ms/frame CPU", s.coatDraws, s.coatFrames,
                                   s.coatPeak, s.coatSkipCamera ? std::format(", camera check failed {}", s.coatSkipCamera) : std::string(),
                                   s.coatMs / double(s.coatFrames))
                     : std::string();
    s.coatSummary = s.coatFrames ? std::format("NPC clearcoat: {} draws in {} frames", s.coatDraws, s.coatFrames) : std::string();
    if (s.cfg.on && (s.passes || s.skipFirst || !s.hairs.empty())) {
        s.summary = std::format("{} hair draws in {} frames, {:.2f} ms/frame{}", s.hairDraws, s.passes,
                                s.passes ? s.ms / double(s.passes) : 0.0, s.cfg.debug ? ", DEBUG vector" : "");
        spdlog::info("renderer: hair motion vectors, last 10 s: {} hair(s), {} main passes, {} hair draws{}; skipped: unchanged {}, "
                     "no previous frame {}, jump {}, first person {}, same frame {}, not main {}, other {}; {:.3f} ms/frame CPU{}",
                     s.hairs.size(), s.passes, s.hairDraws, s.cfg.debug ? " (DEBUG vector)" : "", s.skipUnchanged, s.skipNoPrev,
                     s.skipJump, s.skipFirst, s.skipSameFrame, s.skipNotMain, s.skipOther, s.passes ? s.ms / double(s.passes) : 0.0,
                     coat.empty() ? std::string() : "; NPC clearcoat: " + coat);
    } else if (!coat.empty()) {
        spdlog::info("renderer: NPC clearcoat, last 10 s: {}", coat);
    }
    s.passes = s.hairDraws = s.skipFirst = s.skipSameFrame = s.skipUnchanged = s.skipNoPrev = s.skipJump = s.skipNotMain = s.skipOther = 0;
    s.ms = 0;
    s.coatFrames = s.coatDraws = s.coatSkipCamera = 0;
    s.coatPeak = 0;
    s.coatMs = 0;

    if (s.extCoatFrames || s.extCoatSkips)
        spdlog::info("renderer: clearcoat on the added hair, last 10 s: {} draws in {} frames (up to {} shape(s) at once, {}), film up to "
                     "{:.2f}; the hair's own film up to {:.2f}; left out on {} frame(s) (the hair's own coat did not draw)",
                     s.extCoatDraws, s.extCoatFrames, s.extCoatPeak,
                     s.extCoatFilm ? "water film from the hair's scene copy" : "multiplier, no scene copy", s.extCoatMax, s.extMainMax,
                     s.extCoatSkips);
    s.extCoatFrames = s.extCoatDraws = s.extCoatSkips = 0;
    s.extCoatPeak = 0;
    s.extCoatMax = s.extMainMax = 0;
}

void DrawMotionVectors() {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    if (s.now) {
        s.now = false;
        if (s.mvNow) {
            const auto t0 = std::chrono::steady_clock::now();
            RunMotionPass(s);
            s.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } else {
            for (auto& h : s.hairs) h->submitted = false;
        }

        if (s.mvNow || !s.cfg.on) {
            const std::size_t before = s.hairs.size();
            std::erase_if(s.hairs, [&](const auto& h) { return s.passNo > h->seenPass + 7200; });
            if (s.hairs.size() != before) spdlog::info("renderer: hair motion vectors: {} idle hair(s) dropped", before - s.hairs.size());
        }
        s.mvNow = false;
    }
    MVSummary(s);
}

}

namespace {
struct RenderCall {
    std::uintptr_t fn{}, target{};
    unsigned hint{};
    std::uint8_t before[6]{}, after[6]{};
};
RenderCall observed;

std::uintptr_t ReadCall(std::uintptr_t at) {
    std::uint8_t op{};
    std::int32_t rel{};
    if (!ReadBytes(at, &op, 1) || op != 0xE8 || !ReadBytes(at + 1, &rel, 4)) return 0;
    return at + 5 + std::intptr_t(rel);
}

std::uintptr_t FindCallTo(const RenderCall& c) {
    if (!c.fn || !c.target) return 0;
    std::uintptr_t found = 0;
    for (unsigned i = c.hint - 32; i <= c.hint + 32; ++i) {
        const auto p = c.fn + i;
        const auto dest = ReadCall(p);
        if (!dest || (dest != c.target && i != c.hint)) continue;
        std::uint8_t a[6], b[6];
        if (!ReadBytes(p - 6, a, 6) || !ReadBytes(p + 5, b, 6) ||
            std::memcmp(a, c.before, 6) || std::memcmp(b, c.after, 6)) continue;
        if (found) return 0;
        found = p;
    }
    return found;
}
}

void ObserveCall() {
    if (REL::Module::IsVR()) return;
    RenderCall c{};
    c.fn = REL::Relocation<std::uintptr_t>{RELOCATION_ID(99938, 106583)}.address();
    if (!c.fn) return;
    c.hint = REL::Relocate(0x319u, 0x308u);
    const auto p = c.fn + c.hint;
    c.target = ReadCall(p);
    if (c.target && ReadBytes(p - 6, c.before, 6) && ReadBytes(p + 5, c.after, 6)) observed = c;
}

void Install() {
    State& g = G();
    if (g.installed) return;
    if (REL::Module::IsVR()) {
        g.why = "stereo render pass unverified";
        spdlog::warn("renderer: NOT installed: {}", g.why);
        return;
    }
    const auto site = FindCallTo(observed);
    const auto target = site ? ReadCall(site) : 0;
    if (!target) {
        g.why = "no unique blended-decals call";
        spdlog::warn("renderer: NOT installed: {}", g.why);
        return;
    }

    std::uintptr_t dest = target;
    int hops = 0;
    for (; hops < 4; ++hops) {
        std::uint8_t b[6]{};
        if (!ReadBytes(dest, b, 6) || b[0] != 0xFF || b[1] != 0x25) break;
        std::int32_t disp = 0;
        std::memcpy(&disp, b + 2, 4);
        std::uintptr_t next = 0;
        if (!ReadBytes(dest + 6 + std::intptr_t(disp), &next, 8) || !next) break;
        dest = next;
    }
    const std::string mod = ModuleOf(dest);
    if (mod.empty()) {
        g.why = "hook site calls outside any loaded module";
        spdlog::warn("renderer: NOT installed: {} (after {} jump stubs)", g.why, hops);
        return;
    }

    g.orig = reinterpret_cast<AccumFn>(target);
    const auto was = reinterpret_cast<AccumFn>(SKSE::GetTrampoline().write_call<5>(site, Thunk));
    if (was && was != g.orig) g.orig = was;
    g.chain = hops ? std::format("{} (through {} jump stub{})", mod, hops, hops > 1 ? "s" : "") : mod;
    g.installed = true;
    g.why = "installed";
    spdlog::info("renderer: installed: world render hook (blended decals call), previous target in {}", mod);
}

void Submit(const std::vector<float>& xyz, std::uint32_t strands, std::uint32_t points, const std::vector<float>& mobility,
            const std::vector<float>& coat) {
    State& g = G();
    std::lock_guard lock(g.m);
    if (!g.testLines && !g.coatCfg.on) return;
    g.pts = xyz;
    g.mob = mobility;
    g.coat = coat;
    g.S = strands;
    g.P = points;
    ++g.serial;
}

void ClearSubmitted() {
    State& g = G();
    std::lock_guard lock(g.m);
    g.pts.clear();
    g.coat.clear();
    g.S = g.P = 0;
}

void SetFrameCallback(void (*fn)()) { g_frameCb = fn; }
void SetHookGate(bool (*fn)()) { g_hookGate = fn; }

void SetCoatMesh(const CoatMesh& m) {
    State& g = G();
    std::lock_guard lock(g.m);
    g.mesh = m;
    g.meshBuilt = false;
    g.frameReady = false;
    if (g.diffuse) g.diffuse->Release();
    g.diffuse = static_cast<ID3D11ShaderResourceView*>(m.diffuse);
    if (g.diffuse) g.diffuse->AddRef();
}

void SubmitCoatFrame(const float* verts, std::size_t vertFloats, const float* bones, std::size_t boneFloats, const float tintNow[3]) {
    State& g = G();
    std::lock_guard lock(g.m);
    if (tintNow) { g.tintNow[0] = tintNow[0]; g.tintNow[1] = tintNow[1]; g.tintNow[2] = tintNow[2]; }
    g.frameVerts.assign(verts, verts + vertFloats);
    g.frameBones.assign(bones, bones + boneFloats);
    g.frameReady = vertFloats > 0 && boneFloats > 0;
    g.coatFresh = g.frameReady;
}

void MirrorShade(RE::BSGeometry* from, RE::BSGeometry* to) {
    auto of = [](RE::BSGeometry* g) { return g ? netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().shaderProperty.get()) : nullptr; };
    auto *a = of(from), *b = of(to);
    if (!a || !b || a == b || !a->emissiveColor || !b->emissiveColor) return;
    using F = RE::BSShaderProperty::EShaderPropertyFlag;
    if (a->flags.all(F::kExternalEmittance) || b->flags.all(F::kExternalEmittance)) return;
    if (a->emissiveColor != b->emissiveColor) *b->emissiveColor = *a->emissiveColor;
    b->emissiveMult = a->emissiveMult;
    const bool own = a->flags.all(F::kOwnEmit);
    if (b->flags.all(F::kOwnEmit) != own) b->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kOwnEmit, own);
}

RE::NiColor ShadeAmbient() {
    const auto& t = RE::BSShaderManager::State::GetSingleton().directionalAmbientTransform.translate;
    auto f = [](float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; };
    return {f(t.x), f(t.y), f(t.z)};
}

float SceneLight(float shade) {
    auto lum = [](const RE::NiColor& c) { return 0.2126f * c.red + 0.7152f * c.green + 0.0722f * c.blue; };
    float l = lum(ShadeAmbient()) * (1.0f + std::max(shade, 0.0f));
    if (auto* sky = RE::Sky::GetSingleton(); sky && sky->mode.get() == RE::Sky::Mode::kFull && sky->sun && sky->sun->light)
        l += 0.5f * std::max(lum(sky->sun->light->GetLightRuntimeData().diffuse), 0.0f);
    return std::isfinite(l) ? l : 1.0f;
}

void SetCoat(const CoatSettings& c) {
    State& g = G();
    std::lock_guard lock(g.m);
    g.coatCfg = c;
    if (!c.on) g.coat.clear();
}

bool WantsPoints() {
    State& g = G();
    std::lock_guard lock(g.m);
    return g.testLines || g.coatCfg.on;
}

void SetTestLines(bool on) {
    State& g = G();
    std::lock_guard lock(g.m);
    if (on && !g.testLines) spdlog::info("renderer: test lines ON");
    if (!on && g.testLines) spdlog::info("renderer: test lines off");
    g.testLines = on;
    if (!on) g.pts.clear();
}

void SetMotionVectors(const MotionVectorSettings& c) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    if (!s.cfgLogged || c.on != s.cfg.on || c.debug != s.cfg.debug)
        spdlog::info("renderer: hair motion vectors {}{}", c.on ? "ON" : "off", c.on && c.debug ? " (DEBUG: constant vector, the hair smears)" : "");
    s.cfgLogged = true;
    s.cfg = c;
}

bool SetHairMesh(std::uintptr_t key, const CoatMesh& m, bool player) {
    if (!key) return false;
    const std::size_t nv = std::size_t(m.strands) * m.points * 2, np = std::size_t(m.strands) * m.points;
    if (!nv || m.points < 2 || m.uv.size() != nv * 2 || m.boneIdx.size() != np * 4 || m.weights.size() != np * 4 || !m.diffuse) {
        spdlog::info("renderer: hair motion vectors: mesh {:X} refused (uv {}, bones {}, weights {} for {} vertices, texture {})", key,
                     m.uv.size(), m.boneIdx.size(), m.weights.size(), nv, m.diffuse ? "yes" : "no");
        return false;
    }
    auto h = std::make_unique<MVHair>();
    h->key = key;
    h->player = player;
    h->mesh.strands = m.strands;
    h->mesh.points = m.points;
    h->mesh.uv = m.uv;
    h->mesh.boneIdx = m.boneIdx;
    h->mesh.weights = m.weights;
    h->mesh.alphaRef = m.alphaRef;
    h->diffuse = static_cast<ID3D11ShaderResourceView*>(m.diffuse);
    h->diffuse->AddRef();
    h->mesh.diffuse = h->diffuse;
    for (std::size_t i = 0; i < m.boneIdx.size(); ++i)
        if (m.weights[i] > 0) h->maxBone = std::max(h->maxBone, m.boneIdx[i]);
    MVState& s = MV();
    std::lock_guard lock(s.m);
    h->seenPass = s.passNo;
    auto it = std::find_if(s.hairs.begin(), s.hairs.end(), [&](const auto& e) { return e->key == key; });
    if (it != s.hairs.end()) {
        *it = std::move(h);
    } else {
        if (s.hairs.size() >= kMaxMVHairs) {
            auto npc = std::find_if(s.hairs.begin(), s.hairs.end(), [](const auto& e) { return !e->player; });
            if (!player || npc == s.hairs.end()) {
                static std::vector<std::uintptr_t> refused;
                if (refused.size() < 64 && std::find(refused.begin(), refused.end(), key) == refused.end()) {
                    refused.push_back(key);
                    spdlog::warn("renderer: hair motion vectors: no room for {} hair {:X}, the list of {} is full", player ? "player" : "NPC", key,
                                 kMaxMVHairs);
                }
                return false;
            }
            spdlog::info("renderer: hair motion vectors: NPC hair {:X} makes room for the player's", (*npc)->key);
            s.hairs.erase(npc);
        }
        s.hairs.push_back(std::move(h));
    }
    spdlog::info("renderer: hair motion vectors: {} hair {:X} registered ({} strands x {} points, alpha test {:.2f}; {} hair(s))",
                 player ? "player" : "NPC", key, m.strands, m.points, m.alphaRef, s.hairs.size());
    return true;
}

bool SetHairUV(std::uintptr_t key, const std::vector<float>& uv) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    MVHair* h = FindHair(s, key);
    if (!h || h->mesh.uv.size() != uv.size()) return false;
    auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
    auto* dev = renderer ? reinterpret_cast<ID3D11Device*>(renderer->GetRuntimeData().forwarder) : nullptr;
    auto* ctx = renderer ? reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context) : nullptr;
    const std::size_t per = std::size_t(h->mesh.points) * 4, n = h->mesh.strands;
    auto differs = [&](std::size_t k) { return std::memcmp(&h->mesh.uv[k * per], &uv[k * per], per * 4) != 0; };
    for (std::size_t k = 0; k < n; ++k) {
        if (!differs(k)) continue;
        const std::size_t a = k;
        while (k < n && differs(k)) ++k;
        std::memcpy(&h->mesh.uv[a * per], &uv[a * per], (k - a) * per * 4);
        if (h->built) h->gpu.SetUV(dev, ctx, uv.data(), std::uint32_t(a * per / 2), std::uint32_t(k * per / 2));
    }
    return true;
}

void RemoveHairMesh(std::uintptr_t key) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    auto it = std::find_if(s.hairs.begin(), s.hairs.end(), [&](const auto& e) { return e->key == key; });
    if (it == s.hairs.end()) return;
    s.hairs.erase(it);
    spdlog::info("renderer: hair motion vectors: hair {:X} removed ({} left)", key, s.hairs.size());
}

float RenderFocalPx() { return g_focalPx.load(); }

bool CommunityShadersLoaded() {
    static const bool loaded = ::GetModuleHandleW(L"CommunityShaders.dll") != nullptr;
    return loaded;
}

bool OwnSideNormals(int setting) { return setting > 0 || (setting < 0 && !CommunityShadersLoaded()); }

bool WantsHairFrames() {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    return s.now;
}

bool HairFramesForMotion() {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    return s.mvNow;
}

bool SubmitHairFrame(std::uintptr_t key, const float* drawnVerts, std::size_t vertexCount, const float* bones, std::size_t boneCount) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    if (!s.now) return true;
    MVHair* h = FindHair(s, key);
    if (!h) return false;
    if (!s.mvNow && h->coat.empty()) {
        h->seenPass = s.passNo;
        return true;
    }
    if (!drawnVerts || !bones || vertexCount != h->mesh.vertexCount() || !boneCount || boneCount > 1024) {
        MVOff(s, std::format("hair {:X}: {} vertices / {} bones submitted, the mesh has {} vertices", key, vertexCount, boneCount, h->mesh.vertexCount()));
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    h->curBones.assign(bones, bones + boneCount * 12);
    const std::size_t n = vertexCount * 4;
    if (h->coat.empty()) {
        constexpr std::size_t kSamples = 512;
        const std::size_t ns = std::min(kSamples, vertexCount), step = vertexCount / ns;
        h->probePrev.swap(h->probeCur);
        h->probeCur.resize(ns * 3);
        for (std::size_t i = 0; i < ns; ++i) std::memcpy(&h->probeCur[i * 3], drawnVerts + i * step * 4, 12);
        h->changed = !h->direct || h->probePrev != h->probeCur;
        const std::size_t v = std::size_t(h->mesh.points / 2) * 2;
        std::memcpy(h->atPrev, h->direct ? h->at : drawnVerts + v * 4, 16);
        std::memcpy(h->at, drawnVerts + v * 4, 16);
        h->direct = true;
        h->pushed = false;
        h->lastVerts.clear();
        h->pendVerts.clear();
        if (h->changed) {
            auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
            auto* dev = renderer ? reinterpret_cast<ID3D11Device*>(renderer->GetRuntimeData().forwarder) : nullptr;
            auto* ctx = renderer ? reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context) : nullptr;
            h->pushed = dev && ctx && EnsureHairGpu(s, *h, dev) && h->gpu.PushVerts(ctx, drawnVerts, n);
        }
        h->submitted = true;
        h->seenPass = s.passNo;
        s.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    h->direct = false;

    h->changed = h->lastVerts.size() != n || std::memcmp(h->lastVerts.data(), drawnVerts, n * sizeof(float)) != 0;
    if (h->changed) h->pendVerts.assign(drawnVerts, drawnVerts + n);
    h->submitted = true;
    h->seenPass = s.passNo;
    s.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SubmitHairCoat(std::uintptr_t key, const float* coat, std::size_t strands, const float tint[3], const float hue[3],
                    const float head[3], const float* glintId) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    MVHair* h = FindHair(s, key);
    if (!h) return false;
    if (!coat || !strands || !(s.npcCoat || h->player)) {
        h->coat.clear();
        h->coatId.clear();
        h->coatMax = 0;
        return true;
    }
    h->coat.assign(coat, coat + strands);
    if (glintId) h->coatId.assign(glintId, glintId + strands);
    else h->coatId.clear();
    float mx = 0;
    for (float c : h->coat) mx = std::max(mx, c);
    h->coatMax = mx;
    for (int k = 0; k < 3; ++k) {
        h->coatTint[k] = tint ? tint[k] : 1.0f;
        h->coatHue[k] = hue ? hue[k] : 1.0f;
        h->coatHead[k] = head ? head[k] : 0.0f;
    }
    h->coatHeadOk = head != nullptr;
    h->coatSeen = s.passNo;
    ++h->coatSerial;
    return true;
}

bool HairCoatDrawn(std::uintptr_t key) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    const MVHair* h = FindHair(s, key);
    return h && h->coatDraws && s.passNo - h->coatDrawnPass <= 30;
}

void SetNpcCoat(bool on) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    if (on != s.npcCoat) spdlog::info("renderer: clearcoat on NPC hair {}", on ? "ON" : "off");
    s.npcCoat = on;
    if (!on)
        for (auto& h : s.hairs) {
            if (h->player) continue;
            h->coat.clear();
            h->coatMax = 0;
        }
}

void SetPlayerHairCoat(bool wanted) {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    s.extCoat = wanted;
}

bool HairFramesForPlayerCoat() {
    MVState& s = MV();
    std::lock_guard lock(s.m);
    return s.coatNow;
}

std::string StatusLine() {
    std::string mv;
    {
        MVState& v = MV();
        std::lock_guard lock(v.m);
        mv = !v.cfg.on ? " | hair motion vectors off"
                       : std::format(" | hair motion vectors: {} hair(s), {}", v.hairs.size(), v.summary.empty() ? "no draw yet" : v.summary);
        if (!v.coatSummary.empty()) mv += " | " + v.coatSummary;
    }
    State& g = G();
    std::lock_guard lock(g.m);
    if (!g.installed) return "Own renderer: " + g.why;
    std::string s = std::format("Own renderer: hook installed (after {})", g.chain);
    if (!g.testLines) return s + ", test lines off" + mv;
    s += std::format(", drawn {} frames", g.draws);
    if (g.convention >= 0) s += std::format(", camera ok (error {:.3f}), {}", g.camErr, g.reverseZ ? "reverse Z" : "normal Z");
    else if (g.camChecks) s += std::format(", camera check failing (error {:.3f})", g.camErr);
    if (!g.resOk && g.resTried) s += ", " + g.why;
    s += std::format(" | skipped: not main {}, 1st person {}, camera {}", g.skipNotMain, g.skipFirst, g.skipCamera);
    return s + mv;
}

}
