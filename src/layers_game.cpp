// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "layers_game.h"
#include "config.h"
#include "helmet.h"
#include "render.h"
#include "wet_rules.h"
#include "tan_gpu.h"
#include "park.h"
#include "hair_report.h"

#include <atomic>

namespace hsp::layers {
namespace {
bool g_safePoint = true;

using hsp::Cfg;

hs::M34 ToM34(const RE::NiTransform& t) {
    hs::M34 m;
    const float s = std::isfinite(t.scale) ? t.scale : 1.0f;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) m.m[r][c] = t.rotate.entry[r][c] * s;
    m.m[0][3] = t.translate.x; m.m[1][3] = t.translate.y; m.m[2][3] = t.translate.z;
    return m;
}

ID3D11DeviceContext* D3DContext(ID3D11Device** dev = nullptr) {
    auto* r = RE::BSGraphics::Renderer::GetSingleton();
    if (!r) return nullptr;
    if (dev) *dev = reinterpret_cast<ID3D11Device*>(r->GetRuntimeData().forwarder);
    return reinterpret_cast<ID3D11DeviceContext*>(r->GetRuntimeData().context);
}

float HalfToFloat(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            std::uint32_t m = mant, e = 113;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::unordered_map<ID3D11Buffer*, std::weak_ptr<LayerBuf>>& Bufs() {
    static auto* m = new std::unordered_map<ID3D11Buffer*, std::weak_ptr<LayerBuf>>();
    return *m;
}

bool LogOnce(const std::string& key) {
    static std::unordered_set<std::string> seen;
    if (seen.size() > 256) seen.clear();
    return seen.insert(key).second;
}

std::string BaseOf(const std::string& model) {
    if (model.size() > 4) {
        std::string ext = model.substr(model.size() - 4);
        for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".nif") return model.substr(0, model.size() - 4);
    }
    return model;
}

RE::NiPointer<RE::NiNode> Demand(const std::string& model, int& rc) {
    RE::BSModelDB::DBTraits::ArgsType args{};
    RE::NiPointer<RE::NiNode> root;
    auto r = RE::BSModelDB::Demand(model.c_str(), root, args);
    if (r != RE::BSResource::ErrorCode::kNone || !root) {
        const std::string withPrefix = "meshes\\" + model;
        r = RE::BSModelDB::Demand(withPrefix.c_str(), root, args);
    }
    rc = int(r);
    return r == RE::BSResource::ErrorCode::kNone ? root : RE::NiPointer<RE::NiNode>();
}

void CollectDyn(RE::NiAVObject* o, int depth, std::vector<RE::BSDynamicTriShape*>& out) {
    if (!o || depth > 12) return;
    if (auto* d = o->AsDynamicTriShape()) { out.push_back(d); return; }
    if (auto* n = o->AsNode())
        for (auto& c : n->GetChildren()) CollectDyn(c.get(), depth + 1, out);
}

std::unordered_map<std::string, std::vector<hs::V3>> g_l0Rest;

auto& g_protos = *new std::unordered_map<std::string, RE::NiPointer<RE::NiNode>>();

std::unordered_map<std::string, std::shared_ptr<const hs::layers::Binding>> g_bindings;

bool Layer0Rest(const std::string& model, std::uint32_t shapeVerts, std::uint32_t strandVerts, std::vector<hs::V3>& out, std::string& why) {
    if (auto it = g_l0Rest.find(model); it != g_l0Rest.end() && it->second.size() == strandVerts) { out = it->second; return true; }
    int rc = 0;
    auto root = Demand(model, rc);
    if (!root) { why = std::format("could not load the hair mesh '{}' (error {}) for the binding check", model, rc); return false; }
    std::vector<RE::BSDynamicTriShape*> shapes;
    CollectDyn(root.get(), 0, shapes);
    for (auto* s : shapes) {
        if (s->GetTrishapeRuntimeData().vertexCount != shapeVerts) continue;
        auto& dyn = s->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (!dyn.dynamicData || dyn.dataSize < strandVerts * 16u) continue;
        const float* src = static_cast<const float*>(dyn.dynamicData);
        out.resize(strandVerts);
        for (std::uint32_t v = 0; v < strandVerts; ++v) out[v] = {src[v * 4], src[v * 4 + 1], src[v * 4 + 2]};
        if (g_l0Rest.size() >= 4) g_l0Rest.clear();
        g_l0Rest[model] = out;
        return true;
    }
    why = std::format("the hair mesh '{}' has no dynamic shape with {} vertices", model, shapeVerts);
    return false;
}

bool CopyMaterial(RE::BSGeometry* shape, RE::BSLightingShaderMaterialBase* src) {
    auto* lp = netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get());
    if (!lp || !src) return false;
    auto* nm = static_cast<RE::BSLightingShaderMaterialBase*>(src->Create());
    if (!nm) return false;
    nm->CopyMembers(src);
    lp->SetMaterial(nm, true);
    lp->SetupGeometry(shape);
    lp->FinishSetupGeometry(shape);
    nm->~BSLightingShaderMaterialBase();
    RE::free(nm);
    return true;
}

RE::BSLightingShaderMaterialBase* MaterialOf(RE::BSGeometry* g) {
    auto* lp = g ? netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().shaderProperty.get()) : nullptr;
    return lp ? static_cast<RE::BSLightingShaderMaterialBase*>(lp->material) : nullptr;
}

void SetCulled(ShapeSlot& sl, bool cull) {
    if (!sl.shape) return;
    if (sl.shape->GetAppCulled() != cull) sl.shape->SetAppCulled(cull);
    sl.culled = cull;
}

bool Private(const ShapeSlot& sl) { return sl.buf && sl.buf->users.size() == 1 && sl.buf->users[0] == &sl; }

void UploadDirty(ShapeSlot& sl, std::uint32_t P) {
    if (!sl.buf || !sl.buf->target || sl.dirty.empty()) return;
    auto* ctx = D3DContext();
    if (!ctx) return;
    auto& b = *sl.buf;
    if (auto* q = b.qp.load(std::memory_order_acquire)) hsp::tangpu::Drain(*q);
    static std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
    static std::vector<std::uint8_t> now;
    hs::takeDirty(sl.dirty, sl.turn++, sl.tanCadence.bands(), now);
    hs::dirtyRuns(now.data(), std::uint32_t(now.size()), 16, runs);
    const std::uint32_t per = P * 2;
    for (const auto& [a, e] : runs) {
        const std::uint32_t v0 = a * per, v1 = std::min(e * per, b.count);
        if (v1 <= v0) continue;
        const D3D11_BOX box{v0 * b.stride, 0, 0, v1 * b.stride, 1, 1};
        ctx->UpdateSubresource(b.target, 0, &box, b.data.data() + std::size_t(v0) * b.stride, 0, 0);
        sl.tanKB += double(v1 - v0) * b.stride / 1024.0;
    }
}

void QueueDirty(ShapeSlot& sl, std::uint8_t* dirty, std::uint32_t units, std::uint32_t per) {
    if (!sl.buf || !sl.buf->target || !units) return;
    auto& b = *sl.buf;
    if (!b.q) {
        b.q = hsp::tangpu::Open(b.target);
        b.qp.store(b.q.get(), std::memory_order_release);
    }
    const auto st = b.q->publish(b.data.data(), b.stride, b.count, per, dirty, units, 16);
    if (!st.runs) return;
    hsp::tangpu::NotePath(true, ::GetCurrentThreadId(), 0);
    sl.tanKB += double(st.bytes) / 1024.0;
}

void StopTangents(ShapeSlot& sl, const std::string& name, const char* why, D3D d3d) {
    if (!sl.tanWriting) return;
    sl.tanWriting = false;
    sl.tanOn = false;
    if (sl.buf && sl.buf->rest8.size() >= std::size_t(sl.verts) * 8 && sl.buf->data.size() >= std::size_t(sl.verts) * sl.buf->stride) {
        auto& b = *sl.buf;
        for (std::uint32_t v = 0; v < sl.verts; ++v) std::memcpy(&b.data[std::size_t(v) * b.stride + b.nbtOff], &b.rest8[std::size_t(v) * 8], 8);
        if (d3d == D3D::kQueue) {
            std::uint8_t all = 1;
            QueueDirty(sl, &all, 1, b.count);
            std::fill(sl.dirty.begin(), sl.dirty.end(), std::uint8_t(0));
        } else if (auto* ctx = D3DContext(); ctx && b.target) {
            if (auto* q = b.qp.load(std::memory_order_acquire)) hsp::tangpu::Drain(*q);
            ctx->UpdateSubresource(b.target, 0, nullptr, b.data.data(), 0, 0);
        }
    }
    for (std::uint32_t v = 0; v < sl.verts && v * 4 + 3 < sl.out.size(); ++v) sl.out[v * 4 + 3] = sl.restDyn[v * 4 + 3];
    if (sl.shape) {
        auto& dyn = sl.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= sl.verts * 16u) {
            auto* d = static_cast<float*>(dyn.dynamicData);
            for (std::uint32_t v = 0; v < sl.verts; ++v) d[v * 4 + 3] = sl.restDyn[v * 4 + 3];
        }
    }
    spdlog::info("layers: '{}' layer {}: live tangents stopped ({}): the original tangent bytes and w are back{}", name, sl.index + 1, why,
                 d3d == D3D::kQueue ? " (the bytes go up at the next render hook)" : "");
}

void LeaveBuf(ShapeSlot& sl) {
    if (!sl.buf) return;
    sl.bufReady.store(false, std::memory_order_release);
    auto sp = std::move(sl.buf);
    auto& u = sp->users;
    u.erase(std::remove(u.begin(), u.end(), &sl), u.end());
    if (!u.empty()) return;

    if (sp->q) hs::tanq::Close(*sp->q);
    if (sp->swapped && sp->target) {
        for (auto* rd : sp->owners)
            if (rd && rd->vertexBuffer == reinterpret_cast<REX::W32::ID3D11Buffer*>(sp->target))
                rd->vertexBuffer = reinterpret_cast<REX::W32::ID3D11Buffer*>(sp->orig);
        sp->target->Release();
        sp->target = nullptr;
    }
    if (auto it = Bufs().find(sp->game); it != Bufs().end() && it->second.lock() == sp) Bufs().erase(it);
    if (sp->game) { sp->game->Release(); sp->game = nullptr; }
}

void SetupBuffer(Set& s, ShapeSlot& sl, D3D d3d) {
    sl.bufTried = true;
    ++sl.bufTries;
    sl.bufNext = s.serial + 120;
    auto fail = [&](const std::string& why) {
        spdlog::info("layers: '{}' layer {}: no vertex buffer copy (no live tangents; motion vectors take the CPU vertex data if there "
                     "is any): {}", s.name, sl.index + 1, why);
    };
    auto* skin = sl.shape ? sl.shape->GetGeometryRuntimeData().skinInstance.get() : nullptr;
    auto* part = skin ? skin->skinPartition.get() : nullptr;
    if (!part || part->numPartitions == 0) return fail("no skin partition");
    ID3D11Buffer* vb = nullptr;
    std::vector<RE::BSGraphics::TriShape*> owners;
    for (std::uint32_t pi = 0; pi < part->numPartitions; ++pi) {
        auto* rd = part->partitions[pi].buffData;
        auto* b = rd ? reinterpret_cast<ID3D11Buffer*>(rd->vertexBuffer) : nullptr;
        if (!b) {
            sl.bufTried = sl.bufTries >= 5;
            return fail(std::format("partition {} has no vertex buffer yet (try {} of 5)", pi, sl.bufTries));
        }
        if (vb && b != vb) return fail("the partitions draw from different vertex buffers");
        vb = b;
        if (std::find(owners.begin(), owners.end(), rd) == owners.end()) owners.push_back(rd);
    }
    ID3D11Device* dev = nullptr;
    auto* ctx = D3DContext(&dev);
    if (!ctx || !dev) return fail("no D3D11 device");
    vb->AddRef();
    const ULONG d3dRefs = vb->Release();
    const std::uint32_t triRefs = owners[0]->refCount, partRefs = part->GetRefCount();
    for (auto& [key, wp] : Bufs()) {
        auto sp = wp.lock();
        if (!sp || (key != vb && sp->target != vb)) continue;
        sl.buf = sp;
        sp->users.push_back(&sl);
        sl.bufReady.store(true, std::memory_order_release);
        sl.rbReq.reset();
        spdlog::info("layers: '{}' layer {}: vertex buffer {} is already used by {} layer shape(s) of ours (shared partition): no live tangents "
                     "for any of them", s.name, sl.index + 1, static_cast<const void*>(sp->game), sp->users.size() - 1);
        return;
    }
    RE::BSGraphics::VertexDesc vd = owners[0]->vertexDesc;
    D3D11_BUFFER_DESC bd{};
    vb->GetDesc(&bd);
    if (!sl.verts || bd.ByteWidth % sl.verts != 0 || bd.ByteWidth / sl.verts < 12)
        return fail(std::format("buffer of {} bytes does not hold {} vertices", bd.ByteWidth, sl.verts));

    std::vector<std::uint8_t> hookCopy;
    if (d3d == D3D::kQueue) {
        if (!sl.rbReq || sl.rbReq->src != static_cast<void*>(vb)) sl.rbReq = hsp::tangpu::RequestReadback(vb);
        const int st = sl.rbReq->state.load(std::memory_order_acquire);
        if (st == 0) {
            sl.bufTried = false;
            --sl.bufTries;
            sl.bufNext = s.serial + 1;
            return;
        }
        const auto req = std::move(sl.rbReq);
        if (st != 1) return fail("render hook readback: " + req->why);
        hookCopy = std::move(req->bytes);
        if (hookCopy.size() != bd.ByteWidth) return fail(std::format("render hook readback: {} bytes, the buffer has {}", hookCopy.size(), bd.ByteWidth));
    }
    auto b = std::make_shared<LayerBuf>();
    b->game = vb;
    b->count = sl.verts;
    b->stride = bd.ByteWidth / sl.verts;
    const std::uint32_t full = vd.GetSize();
    std::uint32_t uvOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
    std::uint32_t nOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_NORMAL), tOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_BINORMAL);
    if (b->stride != full) {
        const std::uint32_t pos = full > b->stride ? full - b->stride : 0;
        if (b->stride > full) return fail(std::format("vertex size {} vs format {}", b->stride, full));
        uvOff = uvOff >= pos ? uvOff - pos : 0;
        nOff = nOff >= pos ? nOff - pos : 0;
        tOff = tOff >= pos ? tOff - pos : 0;
    }
    b->uvOff = uvOff;
    const bool hasNbt = vd.HasFlag(RE::BSGraphics::Vertex::VF_NORMAL) && vd.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT) && tOff == nOff + 4 &&
                        nOff + 8 <= b->stride;
    if (d3d == D3D::kQueue) {
        b->data = std::move(hookCopy);
    } else {
        D3D11_BUFFER_DESC sd = bd;
        sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0;
        ID3D11Buffer* staging = nullptr;
        if (FAILED(dev->CreateBuffer(&sd, nullptr, &staging)) || !staging) return fail("could not create a staging buffer");
        ctx->CopyResource(staging, vb);
        D3D11_MAPPED_SUBRESOURCE ms{};
        if (FAILED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &ms))) { staging->Release(); return fail("could not read the vertex buffer"); }
        b->data.assign(static_cast<const std::uint8_t*>(ms.pData), static_cast<const std::uint8_t*>(ms.pData) + bd.ByteWidth);
        ctx->Unmap(staging, 0);
        staging->Release();
    }
    std::uint32_t unitN = 0;
    if (hasNbt)
        for (std::uint32_t v = 0; v < b->count; ++v) {
            const std::uint8_t* q = &b->data[std::size_t(v) * b->stride + nOff];
            auto d = [](std::uint8_t x) { return float(x) / 127.5f - 1.0f; };
            const hs::V3 n{d(q[0]), d(q[1]), d(q[2])}, t{d(q[4]), d(q[5]), d(q[6])};
            if (std::fabs(hs::len(n) - 1.0f) < 0.05f && std::fabs(hs::len(t) - 1.0f) < 0.05f && std::fabs(hs::dot(n, t)) < 0.2f) ++unitN;
        }
    b->nbtOk = hasNbt && unitN >= b->count - b->count / 100;
    if (b->nbtOk) {
        b->nbtOff = nOff;
        b->rest8.resize(std::size_t(b->count) * 8);
        for (std::uint32_t v = 0; v < b->count; ++v) std::memcpy(&b->rest8[std::size_t(v) * 8], &b->data[std::size_t(v) * b->stride + nOff], 8);
    }
    b->owners = owners;
    if (bd.Usage == D3D11_USAGE_DEFAULT) {
        b->target = vb;
    } else if (b->nbtOk) {
        D3D11_BUFFER_DESC od = bd;
        od.Usage = D3D11_USAGE_DEFAULT; od.CPUAccessFlags = 0;
        D3D11_SUBRESOURCE_DATA init{b->data.data(), 0, 0};
        if (SUCCEEDED(dev->CreateBuffer(&od, &init, &b->target)) && b->target) {
            b->orig = vb;
            b->swapped = true;
            for (auto* rd : owners) rd->vertexBuffer = reinterpret_cast<REX::W32::ID3D11Buffer*>(b->target);
        } else {
            b->target = nullptr;
        }
    }
    vb->AddRef();
    Bufs()[vb] = b;
    b->users.push_back(&sl);
    sl.buf = b;
    sl.bufReady.store(true, std::memory_order_release);
    std::string tan = "live tangents off in the settings";
    if (!b->nbtOk) tan = std::format("no live tangents: the normal/tangent bytes are not where the format says ({} of {} unit)", unitN, b->count);
    else if (!b->target) tan = "no live tangents: the buffer is not updatable";
    else {
        std::vector<hs::V3> rest(sl.verts);
        std::vector<float> restW(sl.verts);
        for (std::uint32_t v = 0; v < sl.verts; ++v) {
            rest[v] = {sl.restDyn[v * 4], sl.restDyn[v * 4 + 1], sl.restDyn[v * 4 + 2]};
            restW[v] = sl.restDyn[v * 4 + 3];
        }
        std::string why;
        const auto& bin = *s.binding;
        if (hs::buildTangentRest(rest, sl.children, bin.P, b->rest8.data(), restW.data(), sl.verts, sl.tanRest, why)) {
            sl.dirty.assign(sl.children, 0);
            sl.tanReady = true;
            tan = std::format("live tangents ready ({} handedness +1, {} degenerate rest points){}", sl.tanRest.posHand, sl.tanRest.degen,
                              Cfg().liveTangents ? "" : ", off in the settings");
        } else {
            tan = "no live tangents: " + why;
        }
    }
    spdlog::info("layers: '{}' layer {}: vertex buffer {} (D3D refs {}, TriShape refs {}, NiSkinPartition {} refs {}): {} vertices, {} bytes "
                 "each, UV at {}, normal/tangent at {}, usage {}{}; {}",
                 s.name, sl.index + 1, static_cast<const void*>(vb), d3dRefs, triRefs, static_cast<const void*>(part), partRefs, b->count,
                 b->stride, b->uvOff, nOff, int(bd.Usage), b->swapped ? ", updatable copy" : "", tan);
}

void MirrorLook(Set& s) {
    auto* hm = MaterialOf(s.layer0.get());
    if (!hm) return;
    if (hm != s.matSeen && g_safePoint) {
        int n = 0;
        for (auto& sl : s.shapes) n += CopyMaterial(sl->shape.get(), hm) ? 1 : 0;
        if (s.matSeen) spdlog::info("layers: '{}': the hair got a new material: copied into {} layer(s)", s.name, n);
        s.matSeen = hm;
    }
    const bool tint = hm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint;
    for (auto& sl : s.shapes) {
        if (!hsp::render::CommunityShadersLoaded()) hsp::render::MirrorShade(s.layer0.get(), sl->shape.get());
        auto* lm = MaterialOf(sl->shape.get());
        if (!lm) continue;
        lm->specularPower = hm->specularPower;
        lm->specularColorScale = hm->specularColorScale;
        lm->specularColor = hm->specularColor;
        if (tint && lm->GetFeature() == RE::BSShaderMaterial::Feature::kHairTint) {
            auto& t = static_cast<RE::BSLightingShaderMaterialHairTint*>(lm)->tintColor;
            t = static_cast<RE::BSLightingShaderMaterialHairTint*>(hm)->tintColor;
            if (Cfg().coatPass && (s.player || Cfg().npcWetLook) && s.wetSeen > 0.01f) {
                const float w = s.wetSeen, k = 1.0f - std::clamp(Cfg().coatSky, 0.0f, 0.9f) * w;
                const float mx = std::max({t.red, t.green, t.blue, 1e-3f});
                const bool cs = hsp::render::CommunityShadersLoaded();
                const float tk = cs ? 1.0f : hs::wet::TintScaleVanilla(w, Cfg().wetDarkenVanilla);
                const float dry = cs ? 1.0f : hs::wet::PartLight(t.red / tk, t.green / tk, t.blue / tk, hsp::render::SceneLight(Cfg().shadeLight));
                auto f = [&](float c) {
                    const float pass = k * std::pow(std::max(c / mx, 0.05f), 0.6f * w);
                    return c * (cs ? pass : hs::wet::WetFade(tk, pass, dry, Cfg().shadeLight));
                };
                t = {f(t.red), f(t.green), f(t.blue)};
            }
        }
    }
}

bool HeadgearWorn(RE::Actor* a) {
    return hsp::helmet::HeadgearShelterClass(a) > 0;
}

auto& g_deferred = *new std::vector<std::unique_ptr<Set>>();
std::atomic<bool> g_taskQueued{false};

void SyncBones(Set& s) {
    if (s.s2b.empty() || !s.layer0) return;
    auto* s0 = s.layer0->GetGeometryRuntimeData().skinInstance.get();
    const std::uint32_t nb = std::uint32_t(s.s2b.size());
    if (!s0 || !s0->skinData || !s0->bones || !s0->boneWorldTransforms || s0->skinData->GetBoneCount() != nb) return;
    s.bones.resize(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        auto* n = s0->bones[b] ? static_cast<RE::NiAVObject*>(s0->bones[b]) : s.headBone.get();
        if (!n || (s.bones[b].get() == n && s.synced)) continue;
        for (auto& sl : s.shapes) {
            auto* sk = sl->shape ? sl->shape->GetGeometryRuntimeData().skinInstance.get() : nullptr;
            if (!sk || !sk->bones || !sk->boneWorldTransforms) continue;
            sk->bones[b] = n;
            sk->boneWorldTransforms[b] = &n->world;
        }
        s.bones[b] = RE::NiPointer<RE::NiAVObject>(n);
    }
    s.synced = true;
}

void LayerMats(const Set& s, std::vector<hs::M34>& out) {
    out.clear();
    if (!s.s2b.empty() && s.bones.size() == s.s2b.size()) {
        for (std::size_t b = 0; b < s.bones.size(); ++b)
            out.push_back(s.bones[b] ? ToM34(s.bones[b]->world * s.s2b[b]) : hs::M34::zero());
    } else if (s.headBone) {
        out.push_back(ToM34(s.headBone->world * s.skinToBone));
    }
}

void FinishDetach(Set& s) {
    for (auto& sl : s.shapes) {
        if (!sl->shape) continue;
        if (auto* p = sl->shape->parent) p->DetachChild(sl->shape.get());
        hsp::ParkSkinBones(sl->shape.get());
    }
}

}

ShapeSlot::~ShapeSlot() {
    if (buf) {
        auto& u = buf->users;
        u.erase(std::remove(u.begin(), u.end(), this), u.end());
    }
}

std::unique_ptr<Set> TryAttach(const AttachIn& in, AttachResult& res, std::string& why) {
    res = AttachResult::kFailed;
    if (!in.actor || !in.layer0 || !in.headNode || !in.layer0->parent) { why = "no hair shape, head bone or face node"; return nullptr; }
    const std::string base = BaseOf(in.model);
    const std::string nifRel = base + ".layers.nif", binRel = base + ".layers.bin";
    const auto meshes = std::filesystem::path("Data") / "Meshes";
    std::error_code ec;
    if (!std::filesystem::exists(meshes / nifRel, ec) || !std::filesystem::exists(meshes / binRel, ec)) {
        res = AttachResult::kNoFiles;
        why = std::format("no layers: no {} + .layers.bin as loose files", nifRel);
        return nullptr;
    }
    auto set = std::make_unique<Set>();
    set->name = in.name;
    set->model = in.model;
    set->file = nifRel;
    set->actorID = in.actor->GetFormID();
    set->player = in.player;
    const auto c0 = std::chrono::steady_clock::now();
    if (auto it = g_bindings.find(binRel); it != g_bindings.end()) set->binding = it->second;
    if (!set->binding) {
        auto nb = std::make_shared<hs::layers::Binding>();
        if (!nb->load((meshes / binRel).string(), why)) { res = AttachResult::kRefused; why = "binding unreadable: " + why; return nullptr; }
        if (g_bindings.size() >= 2) g_bindings.clear();
        g_bindings[binRel] = nb;
        set->binding = std::move(nb);
    }
    const auto& bin = *set->binding;

    const std::uint32_t shapeVerts = in.layer0->GetTrishapeRuntimeData().vertexCount;
    const std::uint32_t strandVerts = in.layout.strands * in.layout.points * 2;
    std::vector<hs::V3> rest0;
    if (!Layer0Rest(in.model, shapeVerts, strandVerts, rest0, why)) return nullptr;
    if (!bin.matches(in.tag, in.layout, shapeVerts, rest0, why)) { res = AttachResult::kRefused; return nullptr; }
    {
        std::vector<hs::V3> restG(rest0.size() / 2);
        for (std::size_t i = 0; i < restG.size(); ++i) restG[i] = (rest0[2 * i] + rest0[2 * i + 1]) * 0.5f;
        if (!set->ev.init(bin, restG, why)) return nullptr;
    }
    {
        std::vector<float> w;
        w.reserve(bin.N);
        for (std::uint32_t k = 0; k < bin.N; ++k) {
            const std::size_t base = std::size_t(k) * bin.P;
            if (base + bin.P > bin.points.size()) break;
            float widest2 = 0.0f;
            for (std::uint32_t j = 0; j < bin.P; ++j) {
                const auto& h = bin.points[base + j].halfSide;
                const float d2 = h.x * h.x + h.y * h.y + h.z * h.z;
                if (std::isfinite(d2)) widest2 = std::max(widest2, d2);
            }
            if (widest2 > 0.0f) w.push_back(2.0f * std::sqrt(widest2));
        }
        if (!w.empty()) {
            std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
            set->peakWidth = w[w.size() / 2];
        }
    }

    RE::NiPointer<RE::NiNode> proto;
    if (auto it = g_protos.find(nifRel); it != g_protos.end()) proto = it->second;
    if (!proto) {
        int rc = 0;
        proto = Demand(nifRel, rc);
        if (!proto) { why = std::format("could not load '{}' (error {})", nifRel, rc); return nullptr; }
        if (g_protos.size() >= 2) g_protos.clear();
        g_protos[nifRel] = proto;
    }
    const double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    RE::NiPointer<RE::NiObject> cl(proto->Clone());
    auto* clRoot = cl ? cl->AsNode() : nullptr;
    if (!clRoot) { why = "the clone has no root node"; return nullptr; }
    std::vector<RE::BSDynamicTriShape*> mine, theirs;
    CollectDyn(clRoot, 0, mine);
    CollectDyn(proto.get(), 0, theirs);

    if (mine.size() < bin.K || theirs.size() != mine.size()) {
        why = std::format("the layers NIF has {} dynamic shapes, the binding {}", mine.size(), bin.K);
        res = AttachResult::kRefused;
        return nullptr;
    }
    std::vector<bool> taken(mine.size(), false);
    auto& g0 = in.layer0->GetGeometryRuntimeData();
    auto* hairMat = MaterialOf(in.layer0);
    auto* s0 = g0.skinInstance.get();
    std::string probe;
    for (std::uint32_t k = 0; k < bin.K; ++k) {
        std::size_t pick = k;
        const std::string tail = std::format("Layer{}", k + 1);
        for (std::size_t i = 0; i < mine.size(); ++i) {
            const char* nm = mine[i]->name.c_str();
            const std::string n = nm ? nm : "";
            if (n.size() >= tail.size() && n.compare(n.size() - tail.size(), tail.size(), tail) == 0) { pick = i; break; }
        }
        if (taken[pick]) { res = AttachResult::kRefused; why = std::format("layer {} maps to a shape another layer already uses", k + 1); return nullptr; }
        taken[pick] = true;
        auto* sh = mine[pick];
        auto* ps = theirs[pick];
        const std::uint32_t nv = sh->GetTrishapeRuntimeData().vertexCount;
        if (nv != bin.shapes[k].vertexCount) { res = AttachResult::kRefused; why = std::format("layer {} has {} vertices, the binding {}", k + 1, nv, bin.shapes[k].vertexCount); return nullptr; }
        auto& g = sh->GetGeometryRuntimeData();
        auto& pg = ps->GetGeometryRuntimeData();
        auto* skin = g.skinInstance.get();
        auto* pskin = pg.skinInstance.get();
        if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms || skin == pskin || (pskin && skin->bones == pskin->bones)) {
            why = std::format("layer {}: the clone shares its skin with the loaded mesh", k + 1);
            res = AttachResult::kRefused;
            return nullptr;
        }

        const std::uint32_t nb = skin->skinData->GetBoneCount();
        const std::uint32_t nb0 = s0 && s0->skinData ? s0->skinData->GetBoneCount() : 0;
        if (nb != 1 && (nb != nb0 || !in.pointSkin)) { res = AttachResult::kRefused; why = std::format("layer {} is skinned to {} bones, the hair to {}", k + 1, nb, nb0); return nullptr; }
        if (k == 0) for (std::uint32_t b = 0; nb > 1 && b < nb; ++b) set->s2b.push_back(skin->skinData->GetBoneDataSkinToBone(b));
        else if (set->s2b.size() != (nb > 1 ? nb : 0)) { res = AttachResult::kRefused; why = "the layers are skinned differently from each other"; return nullptr; }

        if (hsp::OwnBoneTransforms(skin, pskin, nb)) spdlog::info("layers: '{}' layer {}: the clone's bone transform list was the loaded mesh's: it got its own", in.name, k + 1);
        {
            auto& d1 = sh->GetDynamicTrishapeRuntimeData();
            auto& d0 = ps->GetDynamicTrishapeRuntimeData();
            if (!d1.dynamicData || d1.dynamicData == d0.dynamicData || d1.dataSize < nv * 16u) { res = AttachResult::kRefused; why = std::format("layer {}: the clone shares its vertex data with the loaded mesh", k + 1); return nullptr; }
        }
        if (g.shaderProperty && g.shaderProperty == pg.shaderProperty) {
            RE::NiPointer<RE::NiObject> pc(g.shaderProperty->Clone());
            auto* np = netimmerse_cast<RE::BSShaderProperty*>(pc.get());
            if (!np || np == pg.shaderProperty.get()) { why = "could not copy the layer's shader property"; return nullptr; }
            g.shaderProperty = RE::NiPointer<RE::BSShaderProperty>(np);
        }
        if (!netimmerse_cast<RE::BSLightingShaderProperty*>(g.shaderProperty.get())) { res = AttachResult::kRefused; why = std::format("layer {} has no lighting shader", k + 1); return nullptr; }
        auto sl = std::make_unique<ShapeSlot>();
        sl->shape = RE::NiPointer<RE::BSDynamicTriShape>(sh);
        sl->index = k;
        sl->verts = nv;
        sl->children = bin.shapes[k].childCount;
        {
            auto& dyn = sh->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            const float* src = static_cast<const float*>(dyn.dynamicData);
            sl->restDyn.assign(src, src + std::size_t(nv) * 4);
        }
        sl->out = sl->restDyn;
        auto* part = skin->skinPartition.get();
        auto* rd = part && part->numPartitions ? part->partitions[0].buffData : nullptr;
        probe += std::format("{}layer {} '{}': {} partition(s), vertex buffer {}{}", probe.empty() ? "" : "; ", k + 1, sh->name.c_str() ? sh->name.c_str() : "",
                             part ? part->numPartitions : 0u, rd ? static_cast<const void*>(rd->vertexBuffer) : nullptr,
                             pskin && part == pskin->skinPartition.get() ? " (partition shared with the loaded model)" : " (own partition)");
        set->shapes.push_back(std::move(sl));
    }

    auto* head = in.headNode;
    set->headBone = RE::NiPointer<RE::NiAVObject>(head);
    set->headIdx = in.headIdx;
    float s2bDiff = -1.0f;
    if (!set->s2b.empty()) {
        float worst = 0.0f;
        for (std::size_t b = 0; b < set->s2b.size(); ++b) {
            const hs::M34 x = ToM34(set->s2b[b]), y = ToM34(s0->skinData->GetBoneDataSkinToBone(std::uint32_t(b)));
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c) worst = std::max(worst, std::fabs(x.m[r][c] - y.m[r][c]));
        }
        if (!(worst < 0.05f)) { res = AttachResult::kRefused; why = std::format("the layers' bone data differ from the hair's by {:.2f}: run layers_skin.py", worst); return nullptr; }
        hs::layers::childSkin(bin, *in.pointSkin, set->skin);
    }
    for (auto& sl : set->shapes) {
        auto& g = sl->shape->GetGeometryRuntimeData();
        auto* skin = g.skinInstance.get();
        for (std::uint32_t b = 0, n = skin->skinData->GetBoneCount(); b < n; ++b) {
            skin->bones[b] = head;
            skin->boneWorldTransforms[b] = &head->world;
        }
        skin->rootParent = (s0 && s0->rootParent) ? s0->rootParent : static_cast<RE::NiAVObject*>(in.layer0->parent);
        if (sl->index == 0) set->skinToBone = set->s2b.empty() ? skin->skinData->GetBoneDataSkinToBone(0) : set->s2b[in.headIdx];
        g.alphaProperty = g0.alphaProperty;
        if (hairMat) CopyMaterial(sl->shape.get(), hairMat);
        if (auto* prop = g.shaderProperty.get()) prop->SetFlags(RE::BSShaderProperty::EShaderPropertyFlag8::kCastShadows, false);
        sl->shape->GetFlags().set(RE::NiAVObject::Flag::kNoDecals);
    }
    set->matSeen = hairMat;
    if (s0 && s0->skinData && in.headIdx < s0->skinData->GetBoneCount()) {
        const hs::M34 a = ToM34(head->world * set->skinToBone), b = ToM34(head->world * s0->skinData->GetBoneDataSkinToBone(in.headIdx));
        s2bDiff = 0.0f;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) s2bDiff = std::max(s2bDiff, std::fabs(a.m[r][c] - b.m[r][c]));
    }

    set->parent = RE::NiPointer<RE::NiNode>(in.layer0->parent);
    set->layer0 = RE::NiPointer<RE::BSDynamicTriShape>(in.layer0);
    set->cloneRoot = RE::NiPointer<RE::NiNode>(clRoot);
    SyncBones(*set);
    RE::NiUpdateData ud{};
    for (auto& sl : set->shapes) {
        auto* sh = sl->shape.get();
        if (sh->parent) sh->parent->DetachChild(sh);
        sh->SetAppCulled(true);
        sl->culled = true;
        set->parent->AttachChild(sh, true);
        sh->Update(ud);
    }
    float liveDev = 0.0f;
    if (auto* sk = s0; sk) {
        auto& dyn = in.layer0->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= strandVerts * 16u) {
            const float* src = static_cast<const float*>(dyn.dynamicData);
            for (std::uint32_t v = 0; v < strandVerts; v += 2) liveDev = std::max(liveDev, hs::len(hs::V3{src[v * 4], src[v * 4 + 1], src[v * 4 + 2]} - rest0[v]));
        }
    }
    std::string counts;
    for (auto& sl : set->shapes) counts += std::format("{}{}", counts.empty() ? "" : " + ", sl->verts);
    spdlog::info("layers: '{}' ({:08X}): {} x {} verts attached ({}; {} children x {} points, binding {} KB, loaded in {:.1f} ms): head bone '{}', "
                 "its skin-to-bone vs layer 0's differs by {:.2e}; hair material {}, shadows off; layer 0's vertex data is {:.2f} units off its NIF "
                 "(weight morph / last pose); skinned to {} bone(s); {}",
                 set->name, set->actorID, set->shapes.size(), counts, nifRel, bin.N, bin.P, bin.bytes / 1024, loadMs, head->name.c_str(),
                 s2bDiff, hairMat ? "copied" : "NOT FOUND", liveDev, std::max<std::size_t>(set->s2b.size(), 1), probe);

    if (LogOnce("overrun|" + binRel))
        spdlog::info("layers: '{}': {} of {} children would reach past a guide's tip{}", binRel, set->ev.overrunChildren(), bin.N,
                     set->ev.overrunChildren() ? std::format(" (up to {:.2f} guide segments): they end at the tip; an older binding, rebuild it "
                                                             "with build_layers.py 0.12.2", set->ev.overrunChildren() ? set->ev.overrunMax() : 0.0f)
                                               : std::string(" (none)"));
    res = AttachResult::kAttached;
    return set;
}

bool Alive(const Set& s) {
    if (!s.layer0 || !s.parent || s.layer0->parent != s.parent.get() || !s.headBone) return false;
    for (auto& sl : s.shapes)
        if (!sl->shape || sl->shape->parent != s.parent.get()) return false;
    return true;
}

void Detach(std::unique_ptr<Set> sp, const std::string& why, bool safePoint) {
    if (!sp) return;
    Set& s = *sp;
    for (auto& sl : s.shapes) {
        SetCulled(*sl, true);
        if (sl->mvKey) { hsp::render::RemoveHairMesh(sl->mvKey); sl->mvKey = 0; }
        StopTangents(*sl, s.name, "detached", CurrentD3D());
        LeaveBuf(*sl);
    }
    spdlog::info("layers: '{}' ({:08X}): detached ({}){}", s.name, s.actorID, why, safePoint ? "" : "; taken out of the scene at the next safe point");
    if (safePoint) {
        FinishDetach(s);
        return;
    }
    g_deferred.push_back(std::move(sp));
    if (g_taskQueued.exchange(true)) return;
    if (auto* tasks = SKSE::GetTaskInterface()) tasks->AddTask([] { FlushDeferred(); });
    else g_taskQueued = false;
}

void SetSafePoint(bool safe) { g_safePoint = safe; }

void FlushDeferred() {
    g_taskQueued = false;
    for (auto& s : g_deferred)
        if (s) FinishDetach(*s);
    g_deferred.clear();
}

bool Maintain(Set& s, RE::Actor* actor, const hs::StrandSim& sim) {
    const auto& c = Cfg();
    ++s.frames;
    s.wetSeen = std::clamp(sim.lookWetness(), 0.0f, 1.0f);
    SyncBones(s);
    bool want = c.enabled && c.hairLayers && (s.player || c.hairLayersNPCs) && actor && Alive(s);
    auto* ui = s.player ? RE::UI::GetSingleton() : nullptr;
    const bool raceMenu = ui && ui->IsMenuOpen(RE::RaceSexMenu::MENU_NAME);
    if (want && s.player && !raceMenu)
        if (auto* pc = RE::PlayerCamera::GetSingleton(); pc && pc->IsInFirstPerson()) want = false;

    if (want && s.lengthOn && !c.hairLayersWithLength) want = false;

    if (want && (s.layer0->GetAppCulled() || s.layer0->GetFlags().any(RE::NiAVObject::Flag::kHidden) || sim.hasHelmetFit() ||
                 hsp::helmet::HairShapeHidden(s.layer0.get(), s.player))) want = false;
    if (want) {
        bool recheck = s.headgearFrame == 0;
        if (s.player) {
            static std::uint32_t lastSerial = ~0u;
            const std::uint32_t ser = hsp::helmet::PlayerHeadEquipSerial();
            recheck = recheck || ser != lastSerial || s.frames - s.headgearFrame >= 60;
            lastSerial = ser;
        } else {
            recheck = recheck || s.frames - s.headgearFrame >= 10;
        }
        if (recheck) {
            s.headgearFrame = s.frames;
            s.headgear = HeadgearWorn(actor);
        }
        want = !s.headgear;
    }
    float fade = 0.0f, d = 1e9f;
    if (want) {
        auto* cam = RE::Main::WorldRootCamera();
        if (cam) d = cam->world.translate.GetDistance(s.headBone->world.translate);
        const float D = std::max(c.layerDistance, 1.0f);
        float zoom = 1.0f;
        if (cam) {
            const float top = cam->GetRuntimeData2().viewFrustum.fTop;
            if (std::isfinite(top) && top > 0.02f && top < 2.0f) zoom = std::clamp(0.44f / top, 1.0f, 6.0f);
        }
        const float dEff = d / zoom;
        float full = D * zoom;

        const float minPx = s.player ? c.layerMinPixelsPlayer : c.layerMinPixels;
        if (!raceMenu && minPx > 0.0f && s.peakWidth > 0.0f) {
            float f = hsp::render::RenderFocalPx();
            if (!(f > 0.0f)) {
                const float top = cam ? cam->GetRuntimeData2().viewFrustum.fTop : 0.0f;
                f = (top > 0.05f && top < 5.0f) ? 540.0f / top : 1048.0f;
            }
            const float w = s.peakWidth * std::clamp(c.layerWidth, 0.05f, 2.0f);
            full = std::min(D * zoom, std::max(f * w / minPx, 1.0f));
        }

        const float share = !raceMenu && std::isfinite(d) ? std::clamp(full / std::max(d, 1.0f), 0.35f, 1.0f) : 1.0f;
        const float density = s.player && !raceMenu && std::isfinite(c.layerDensity)
            ? std::clamp(c.layerDensity, 0.f, 1.f) : 1.f;
        s.widen = 1.0f / share;
        if (density > 0.f && density < 1.f)
            s.widen *= std::min(1.25f, 1.f / std::sqrt(density));
        s.distLimit = D;
        s.distLimitMin = std::min(s.distLimitMin, full);
        fade = std::isfinite(dEff) ? std::clamp((D - dEff) / (0.25f * D), 0.0f, 1.0f) : 0.0f;

        if (raceMenu) fade = 1.0f;
        fade *= share;
        if (density < 1.f) {
            const float range = 1.f - (s.binding ? s.binding->rank0 : 0.f);
            const float cap = range / (range + hs::layers::kRankBand);
            const float extra = std::max(0.f, fade - cap);
            fade = (fade - extra) * density + extra * std::max(0.f, 2.f * density - 1.f);
        }
        want = fade > 0.0f;
    }

    {
        const auto tn = std::chrono::steady_clock::now();
        const float dtS = s.showLast.time_since_epoch().count() ? std::clamp(std::chrono::duration<float>(tn - s.showLast).count(), 0.0f, 0.1f) : 0.0f;
        s.showLast = tn;
        if (!want) {
            if (s.hideFrames < 255) ++s.hideFrames;
            if (s.hideFrames >= 10) s.showRamp = 0.0f;
        } else {
            s.hideFrames = 0;
            s.showRamp = std::min(1.0f, s.showRamp + dtS / 0.8f);
        }
        const float r = s.showRamp;
        fade *= r * r * (3.0f - 2.0f * r);
    }
    s.preview = raceMenu;
    s.wantNow = want;
    s.fadeNow = fade;
    s.distNow = d;
    if (!want) {
        for (auto& sl : s.shapes) SetCulled(*sl, true);
        s.jobWant = false;
    } else {
        s.fadeMin = std::min(s.fadeMin, fade);
        s.distMin = std::min(s.distMin, d);
    }

    const auto now = std::chrono::steady_clock::now();
    if (c.logEverySeconds > 0 && now - s.logAt > std::chrono::seconds(c.logEverySeconds)) {
        if (s.logAt.time_since_epoch().count() != 0 && s.frames) {
            double kb = 0;
            for (auto& sl : s.shapes) {
                auto& t = sl->tanCadence;
                if (t.poses) {
                    spdlog::info("'{}': tangent schedule layer={} interval={} packed={} visited={} refresh={} poses={} uploadKB/pose={:.1f}",
                        s.name, sl->index + 1, t.interval, t.work, t.visits, t.forced, t.poses, sl->tanKB / double(t.poses));
                    t.resetStats();
                }
                kb += sl->tanKB;
                sl->tanKB = 0;
            }
            const double r = std::max<std::uint32_t>(s.runs, 1), pr = std::max<std::uint32_t>(s.presents, 1);
            spdlog::info("'{}': layers: shown {:.0f}% of {} frames (nearest {:.0f} units, all of them within {:.0f} (peak {:.3f} x {:.2f} "
                         "wide), fade down to {:.2f}); worker {:.3f} ms/step (drawn centres "
                         "{:.3f}, guides {:.3f}, children {:.3f}) over {} steps; main thread {:.3f} ms/frame (copy + uploads); live tangents {:.0f} "
                         "KB/frame; clamped children {:.1f}/step, non-finite {}; follow-up to the drawn hair {:.3f} ms/frame ({} of {} presents; "
                         "write guard moved {} strands, {} children evaluated again; largest guide change {:.2f} units)",
                         s.name, 100.0 * s.shownFrames / std::max<std::uint32_t>(s.frames, 1), s.frames, s.distMin < 1e8f ? s.distMin : 0.0f,
                         s.distLimitMin < 1e8f ? s.distLimitMin : 0.0f, s.peakWidth, c.layerWidth, s.fadeMin, (s.msCentres + s.msGuides + s.msEval) / r, s.msCentres / r, s.msGuides / r, s.msEval / r, s.runs,

                         s.msMain / std::max<std::uint32_t>(s.frames, 1), kb / pr, double(s.clamped) / r, s.nonFinite,
                         s.msFollow / std::max<std::uint32_t>(s.frames, 1), s.followRuns, s.presents, s.guardStrands, s.guardChildren, s.followMax);
        }
        if (s.player && s.logAt.time_since_epoch().count() && s.frames) {
            const double jobs = std::max<std::uint32_t>(1, s.runs);
            spdlog::info("Layers density={:.3f} jobs={} evaluated={:.1f} visible={:.1f} shapes={:.2f} vertices={:.0f}",
                c.layerDensity, s.runs, s.densityEval / jobs, s.densityVisible / jobs,
                s.densityShapes / jobs, s.densityVerts / jobs);
        }
        s.densityEval = s.densityVisible = s.densityShapes = s.densityVerts = 0;
        s.logAt = now;
        s.msCentres = s.msGuides = s.msEval = s.msMain = s.msFollow = 0;
        s.runs = s.presents = s.frames = s.shownFrames = s.clamped = s.nonFinite = 0;
        s.followRuns = s.guardStrands = s.guardChildren = 0;
        s.followMax = 0.0f;
        s.fadeMin = 1.0f;
        s.distMin = 1e9f;
        s.distLimitMin = 1e9f;
    }
    return want;
}

void Prepare(Set& s, D3D d3d) {
    s.jobWant = s.wantNow && s.headBone;
    if (!s.jobWant) return;
    const auto& c = Cfg();
    hs::layers::EvalParams ep;
    ep.fade = s.fadeNow;
    ep.bone = ToM34(s.headBone->world * s.skinToBone);
    ep.parallel = c.p.parallel;
    if (c.faceCamera > 0.0f) {
        if (auto* cam = RE::Main::WorldRootCamera()) {
            float f = hsp::render::RenderFocalPx();
            if (!(f > 0.0f)) {
                const float top = cam->GetRuntimeData2().viewFrustum.fTop;
                f = (top > 0.05f && top < 5.0f) ? 540.0f / top : 1048.0f;
            }
            ep.view = true;
            ep.cam = {cam->world.translate.x, cam->world.translate.y, cam->world.translate.z};
            ep.focalPx = f;
            ep.faceCamera = c.faceCamera;
        }
    }
    for (auto& sl : s.shapes) {
        sl->tanOn = d3d != D3D::kNone && c.liveTangents && sl->tanReady && Private(*sl) && sl->buf->target;
        if (sl->tanOn) {
            const bool own = hsp::render::OwnSideNormals(c.shadingNormals);
            sl->tanCadence.prepare(s.player && !s.preview ? c.tangentInterval : 1, sl->tanRest.strands, sl->tanRest.points, &ep.bone, ep.view ? &ep.cam : nullptr,
                                   !sl->tanWriting || sl->culled || (s.paced && s.cut), own);
        }
    }
    s.jobP = ep;
    s.jobWiden = s.widen;
}

constexpr bool kFollowBones = false;

static void ShapeOuts(Set& s, std::vector<hs::layers::ShapeOut>& so) {
    so.assign(s.shapes.size(), {});
    for (std::size_t k = 0; k < s.shapes.size(); ++k) {
        auto& sl = *s.shapes[k];
        if (!sl.evaluated) continue;
        so[k].dyn4 = sl.out.data();
        if (sl.tanOn && sl.buf) {
            so[k].tanRest = &sl.tanRest;
            so[k].tan = hs::TangentOut{sl.buf->data.data() + sl.buf->nbtOff, sl.buf->stride, sl.dirty.data()};
            so[k].tan.cadence = sl.tanCadence.interval > 1 ? &sl.tanCadence : nullptr;
            so[k].tan.ownSide = sl.tanCadence.own;
        }
    }
}

void Run(Set& s, const hs::StrandSim& sim, const std::vector<hs::M34>& mats, const hs::Params& p, bool fromDrawn) {
    if (!s.jobWant || !s.binding) return;
    EarSync(s, sim);
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = std::size_t(sim.layout().strands) * sim.layout().points;

    s.resultExact = fromDrawn && s.drawnFresh && s.drawn.size() == n;
    if (s.resultExact) {
        s.centres = s.drawn;
    } else {
        s.centres.resize(n);
        sim.write(nullptr, nullptr, nullptr, nullptr, s.centres.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (s.skin.empty()) hs::layers::guidesFromCentres(s.centres, sim.pointSkin(), mats, s.headIdx, s.jobP.bone, s.guides);
    const auto t2 = std::chrono::steady_clock::now();
    s.runMats = mats;
    hs::layers::EvalParams ep = s.jobP;
    ep.mats = &s.runMats;
    if (!s.skin.empty()) ep.skin = &s.skin;
    if (!s.tails.empty()) {
        for (std::size_t g = 0; g < s.tails.size(); ++g)
            if (s.tails[g].v && sim.strandReversed(std::uint32_t(g))) s.tails[g].code |= 0x80;
        ep.tails = &s.tails;
    }
    const float wet = std::clamp(sim.lookWetness(), 0.0f, 1.0f);
    s.wetSeen = wet;
    const bool under = sim.stats().underwater > 0.5f;
    ep.s = under ? 1.0f : 1.0f - std::clamp(p.wetCollapse * wet, 0.0f, 1.0f);
    ep.ws = under ? 1.0f : 1.0f - std::clamp(p.wetThin * wet, 0.0f, 0.9f);
    ep.ws *= std::clamp(Cfg().layerWidth, 0.05f, 2.0f) * s.jobWiden;
    if (Cfg().collisionsOn && Cfg().p.headSDF && sim.headSDF()) {
        s.runSdf = sim.headSDFPtr();
        ep.headSdf = s.runSdf.get();
        ep.sdfToSkin = sim.sdfToSkin();
        ep.headBone = sim.headBoneIndex();
        ep.headSdfClear = 0.08f;
        ep.headSdfHideDeep = sim.hideDeep();
    } else {
        s.runSdf.reset();
        ep.headSdf = nullptr;
    }
    for (std::size_t k = 0; k < s.shapes.size(); ++k) s.shapes[k]->evaluated = s.ev.shapeVisible(std::uint32_t(k), ep.fade);
    std::vector<hs::layers::ShapeOut> so;
    for (auto& sl : s.shapes)
        if (sl->tanOn && sl->evaluated) sl->tanCadence.checkReset(sim.stats().resets);
    ShapeOuts(s, so);
    const auto& guidePoints = s.skin.empty() ? s.guides : s.centres;
    const auto st = s.ev.run(guidePoints.data(), ep, so.data());
    s.densityEval += st.children;
    s.densityVisible += st.visible;
    for (const auto& sl : s.shapes) {
        if (!sl->evaluated) continue;
        ++s.densityShapes;
        s.densityVerts += sl->verts;
    }
    const auto t3 = std::chrono::steady_clock::now();
    s.runBone = s.jobP.bone;
    s.runP = ep;
    s.msCentres += std::chrono::duration<double, std::milli>(t1 - t0).count();
    s.msGuides += std::chrono::duration<double, std::milli>(t2 - t1).count();
    s.msEval += std::chrono::duration<double, std::milli>(t3 - t2).count();
    ++s.runs;
    s.clamped += st.clamped;
    s.nonFinite += st.nonFinite;
    s.resultReady = true;
}

bool EarSync(Set& s, const hs::StrandSim& sim) {
    if (!s.binding || !s.ev.ready()) return false;
    const std::uint32_t v = sim.headFixVersion();
    if (v == s.earVersion) return false;
    s.earVersion = v;
    s.earStats = {};
    std::vector<hs::V3> cen, children, others;
    std::vector<std::uint8_t> drawn, childDrawn, hide;
    if (sim.headSDF()) sim.fittedRest(cen, drawn);
    s.ev.fitFills(sim.headSDF(), sim.sdfToSkin(), cen, drawn);
    if (!sim.earStats().on) {
        if (!s.ev.earHide().empty()) s.ev.setEarHide({});
        return true;
    }
    if (cen.size() != std::size_t(s.binding->G) * s.binding->P0) { s.ev.setEarHide({}); return true; }
    others.reserve(cen.size());
    for (std::size_t i = 0; i < cen.size(); ++i)
        if (drawn[i]) others.push_back(cen[i]);
    s.ev.centresFor(cen.data(), children);
    s.ev.drawnPoints(childDrawn);
    s.earStats = sim.earHideCurves(children, s.binding->P, childDrawn, &others, hide);
    s.ev.setEarHide(s.earStats.points ? std::move(hide) : std::vector<std::uint8_t>{});
    return true;
}

hs::V3* DrawnCentres(Set& s, const hs::Layout& L) {
    if (!s.wantNow) { s.drawnFresh = false; return nullptr; }
    s.drawn.resize(std::size_t(L.strands) * L.points);
    s.drawnFresh = true;
    return s.drawn.data();
}

void Pace(Set& s, bool paced, double time, double want, bool cut, bool parallel) {
    s.paced = paced;
    s.poseTime = time;
    s.poseWant = want;
    s.cut = cut;
    s.paceParallel = parallel;
}

void Place(Set& s, double want) {
    if (!s.paced) return;
    const std::size_t per = std::size_t(s.binding ? s.binding->P : 12) * 2;
    for (auto& slp : s.shapes) {
        auto& sl = *slp;
        if (!sl.shape || sl.shape->GetAppCulled() || sl.track.now.size() != std::size_t(sl.verts) * 4) continue;
        auto& dyn = sl.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (dyn.dynamicData && dyn.dataSize >= sl.verts * 16u) sl.track.place(static_cast<float*>(dyn.dynamicData), want, per, s.paceParallel);
    }
}

void Present(Set& s, D3D d3d, const std::vector<hs::M34>* mats, const hs::StrandSim* sim) {
    const auto t0 = std::chrono::steady_clock::now();

    if (s.resultReady && mats && sim && s.wantNow && s.jobWant && !s.resultExact && s.headBone && s.binding) {
        const hs::M34 bone = ToM34(s.headBone->world * s.skinToBone);
        std::vector<hs::layers::ShapeOut> so;
        ShapeOuts(s, so);
        static const std::vector<hs::V3> kNone;
        const auto fs = hs::layers::follow(s.ev, s.centres, s.skin.empty() ? s.guides : s.centres, s.drawnFresh ? s.drawn : kNone, sim->pointSkin(), s.runMats, s.runBone,
                                           *mats, bone, s.headIdx, kFollowBones, s.runP, so.data(), sim->layout().points, s.follow);
        if (fs.ran) {
            ++s.followRuns;
            s.guardStrands += fs.changedStrands;
            s.guardChildren += fs.redone;
            s.followMax = std::max(s.followMax, fs.maxMove);
        }
        s.msFollow += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    s.drawnFresh = false;
    ++s.serial;
    MirrorLook(s);
    for (auto& sl : s.shapes) {
        if (d3d != D3D::kNone && !sl->bufTried && s.serial >= sl->bufNext) SetupBuffer(s, *sl, d3d);
        if (sl->tanWriting && (!Cfg().liveTangents || !Private(*sl)))
            StopTangents(*sl, s.name, Cfg().liveTangents ? "the buffer is shared" : "off in the settings", d3d);
        if (sl->buf && !Private(*sl) && sl->tanReady && !sl->tanSharedLogged) {
            sl->tanSharedLogged = true;
            spdlog::info("layers: '{}' layer {}: buffer shared with {} other layer shape(s) of ours: rest tangents", s.name, sl->index + 1, sl->buf->users.size() - 1);
        }
    }
    if (s.resultReady) {
        s.resultReady = false;
        bool any = false;
        const std::uint32_t P = s.binding ? s.binding->P : 12;
        for (auto& slp : s.shapes) {
            auto& sl = *slp;
            const bool show = s.wantNow && s.jobWant && sl.evaluated;
            if (show) {
                {
                    auto& dyn = sl.shape->GetDynamicTrishapeRuntimeData();
                    RE::BSSpinLockGuard guard(dyn.lock);
                    if (dyn.dynamicData && dyn.dataSize >= sl.verts * 16u && sl.out.size() == std::size_t(sl.verts) * 4 && s.paced) {
                        sl.track.take(sl.out, s.poseTime, s.cut || sl.shape->GetAppCulled(), false);
                        sl.track.place(static_cast<float*>(dyn.dynamicData), s.poseWant, std::size_t(P) * 2, s.paceParallel);
                    } else if (dyn.dynamicData && dyn.dataSize >= sl.verts * 16u && sl.out.size() >= std::size_t(sl.verts) * 4) {
                        sl.track.clear();
                        std::memcpy(dyn.dynamicData, sl.out.data(), std::size_t(sl.verts) * 16);
                    }
                }
                if (sl.tanOn) {
                    sl.tanWriting = true;
                    sl.tanCadence.submitted();
                    if (d3d == D3D::kNow) UploadDirty(sl, P);
                    else if (d3d == D3D::kQueue) {
                        static std::vector<std::uint8_t> now;
                        hs::takeDirty(sl.dirty, sl.turn++, sl.tanCadence.bands(), now);
                        QueueDirty(sl, now.data(), std::uint32_t(now.size()), P * 2);
                    }
                }
                any = true;
            }
            SetCulled(sl, !show);
        }
        ++s.presents;
        s.shownFrames += any ? 1u : 0u;
    }
    s.msMain += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

namespace {
bool RegisterMV(Set& s, ShapeSlot& sl) {
    const auto& bin = *s.binding;
    const std::uint32_t nv = sl.verts;
    const std::uint8_t* src = nullptr;
    std::uint32_t stride = 0, uvOff = 0;

    if (sl.bufReady.load(std::memory_order_acquire) && sl.buf && sl.buf->data.size() >= std::size_t(nv) * sl.buf->stride &&
        sl.buf->uvOff + 4 <= sl.buf->stride) {
        src = sl.buf->data.data();
        stride = sl.buf->stride;
        uvOff = sl.buf->uvOff;
    } else if (auto* skin = sl.shape->GetGeometryRuntimeData().skinInstance.get(); skin && skin->skinPartition) {
        auto* part = skin->skinPartition.get();
        auto* bd = part->numPartitions ? part->partitions[0].buffData : nullptr;
        if (bd && bd->rawVertexData && part->vertexCount >= nv) {
            auto vd = bd->vertexDesc;
            if (vd.HasFlag(RE::BSGraphics::Vertex::VF_UV) && vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0) + 4 <= vd.GetSize()) {
                src = bd->rawVertexData;
                stride = vd.GetSize();
                uvOff = vd.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
            }
        }
    }
    if (!src) return false;
    hsp::render::CoatMesh m;
    m.strands = sl.children;
    m.points = bin.P;
    m.uv.resize(std::size_t(nv) * 2);
    for (std::uint32_t v = 0; v < nv; ++v) {
        std::uint16_t h[2];
        std::memcpy(h, src + std::size_t(v) * stride + uvOff, 4);
        m.uv[v * 2] = HalfToFloat(h[0]);
        m.uv[v * 2 + 1] = HalfToFloat(h[1]);
        if (!(std::fabs(m.uv[v * 2]) < 16.0f) || !(std::fabs(m.uv[v * 2 + 1]) < 16.0f)) {
            if (LogOnce("mvuv|" + s.file)) spdlog::info("layers: '{}' layer {}: motion vectors off: UVs not plausible (vertex {})", s.name, sl.index + 1, v);
            sl.mvRetry = 0xFFFFFFFFu;
            return false;
        }
    }
    const std::size_t np = std::size_t(sl.children) * bin.P;
    m.boneIdx.assign(np * 4, 0u);
    m.weights.assign(np * 4, 0.0f);
    const std::size_t p0 = std::size_t(bin.shapes[sl.index].firstChild) * bin.P;
    for (std::size_t i = 0; i < np; ++i) {
        if (s.skin.size() >= p0 + np)
            for (int q = 0; q < 4; ++q) { m.boneIdx[i * 4 + q] = s.skin[p0 + i].bone[q]; m.weights[i * 4 + q] = s.skin[p0 + i].w[q]; }
        else m.weights[i * 4] = 1.0f;
    }
    auto* lm = MaterialOf(sl.shape.get());
    if (lm && lm->diffuseTexture && lm->diffuseTexture->rendererTexture) m.diffuse = lm->diffuseTexture->rendererTexture->resourceView;
    if (!m.diffuse) return false;
    if (auto* ap = sl.shape->GetGeometryRuntimeData().alphaProperty.get()) m.alphaRef = float(ap->alphaThreshold) / 255.0f;
    const auto key = reinterpret_cast<std::uintptr_t>(sl.shape.get());
    if (!hsp::render::SetHairMesh(key, m, s.player)) return false;
    sl.mvKey = key;
    return true;
}
}

void ReportShapes(const Set& s, std::vector<hsp::report::Shape>& out) {
    if (!s.binding || !s.headBone) return;
    const hs::layers::Binding& B = *s.binding;
    std::vector<hs::M34> mats;
    LayerMats(s, mats);
    if (mats.empty()) return;
    for (const auto& slp : s.shapes) {
        if (!slp || !slp->shape || slp->index >= B.shapes.size()) continue;
        const ShapeSlot& sl = *slp;
        const hs::layers::ShapeRec& rec = B.shapes[sl.index];
        const std::uint32_t K = rec.childCount, P = B.P;
        const std::size_t nv = std::size_t(K) * P * 2;
        if (!K || !P || nv > sl.verts || std::size_t(rec.firstChild) + K > B.children.size()) continue;
        hsp::report::Shape r;
        r.name = sl.shape->name.c_str() ? sl.shape->name.c_str() : "";
        r.kind = hsp::report::kLayerChild;
        r.part = sl.index;
        r.units = K;
        r.points = P;
        r.unitBase = rec.firstChild;
        r.visible = (s.wantNow && !sl.culled && !sl.shape->GetAppCulled()) ? 1u : 0u;
        r.source = hsp::report::kSourceDynamic;
        r.world.resize(nv * 3);
        {
            auto& dyn = sl.shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if (!dyn.dynamicData || dyn.dataSize < nv * 16u) continue;
            const float* fp = static_cast<const float*>(dyn.dynamicData);
            const std::size_t p0 = std::size_t(rec.firstChild) * P;
            for (std::size_t v = 0; v < nv; ++v) {
                hs::M34 m = mats[0];
                if (s.skin.size() > p0 + v / 2) {
                    const hs::PointSkin& k = s.skin[p0 + v / 2];
                    m = hs::M34::zero();
                    for (int q = 0; q < 4; ++q)
                        if (k.w[q] > 0.0f && k.bone[q] < mats.size()) m.addScaled(mats[k.bone[q]], k.w[q]);
                }
                const hs::V3 w = m.point({fp[v * 4], fp[v * 4 + 1], fp[v * 4 + 2]});
                r.world[v * 3] = w.x; r.world[v * 3 + 1] = w.y; r.world[v * 3 + 2] = w.z;
            }
        }
        r.unit.resize(K);
        for (std::uint32_t c = 0; c < K; ++c) {
            const hs::layers::ChildRec& ch = B.children[rec.firstChild + c];
            hsp::report::Unit& u = r.unit[c];
            float best = -1.0f;
            for (int k = 0; k < 3; ++k) {
                u.guide[k] = std::int32_t(ch.guide[k]);
                u.weight[k] = ch.weight[k];
                if (ch.weight[k] > best) { best = ch.weight[k]; u.parent = std::int32_t(ch.guide[k]); }
            }
            u.flags = std::uint32_t(ch.flags) << 8;
        }
        out.push_back(std::move(r));
    }
}

void SubmitMotion(Set& s, bool workerBusy) {
    if (!s.binding || !s.headBone) return;
    static std::uint32_t tick = 0;
    ++tick;
    static std::vector<hs::M34> mats;
    static std::vector<float> bones;
    LayerMats(s, mats);
    bones.resize(mats.size() * 12);
    for (std::size_t b = 0; b < mats.size(); ++b)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) bones[b * 12 + r * 4 + c] = mats[b].m[r][c];
    for (auto& slp : s.shapes) {
        auto& sl = *slp;
        if (!sl.shape || sl.culled || sl.shape->GetAppCulled()) continue;
        if (!sl.mvKey) {
            if (workerBusy || tick < sl.mvRetry) continue;
            sl.mvRetry = tick + 60;
            if (!RegisterMV(s, sl)) continue;
        }
        auto& dyn = sl.shape->GetDynamicTrishapeRuntimeData();
        RE::BSSpinLockGuard guard(dyn.lock);
        if (!dyn.dynamicData || dyn.dataSize < sl.verts * 16u) continue;
        if (!hsp::render::SubmitHairFrame(sl.mvKey, static_cast<const float*>(dyn.dynamicData), sl.verts, bones.data(), mats.size())) sl.mvKey = 0;
    }
}

}
