// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "cape_link.h"

#include "dynamic_cloaks_cape_api.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace hsp::cape {
namespace {
struct Api {
    DCGetCapeFn get = nullptr;
    DCIsCapeShapeFn owns = nullptr;
    bool tried = false, served = false;
};

Api& TheApi() {
    static Api api;
    if (api.tried) return api;
    api.tried = true;
    const HMODULE h = GetModuleHandleW(L"DynamicCloaks.dll");
    if (!h) {
        spdlog::info("cape link: Dynamic Cloaks is not loaded: the added hair collides with the body shell alone (as before)");
        return api;
    }
    const auto ver = reinterpret_cast<DCCapeApiVersionFn>(GetProcAddress(h, "DynamicCloaks_CapeApiVersion"));
    const auto get = reinterpret_cast<DCGetCapeFn>(GetProcAddress(h, "DynamicCloaks_GetCape"));
    const auto owns = reinterpret_cast<DCIsCapeShapeFn>(GetProcAddress(h, "DynamicCloaks_IsCapeShape"));
    const std::uint32_t v = ver ? ver() : 0;
    if (!ver || !get || !owns || v != DC_CAPE_API_VERSION) {
        spdlog::info("cape link: this Dynamic Cloaks does not give its cape to other plugins (cape functions {}, version {}, "
                     "wanted {}): the added hair collides with the body shell alone (as before)",
                     (ver && get && owns) ? "found" : "not found", v, DC_CAPE_API_VERSION);
        return api;
    }
    api.get = get;
    api.owns = owns;
    spdlog::info("cape link: Dynamic Cloaks found (cape functions version {}): the added hair lies on its capes as they move", v);
    return api;
}

hs::M34 FromRows(const float* m) {
    hs::M34 r;
    std::memcpy(r.m, m, sizeof(r.m));
    return r;
}

}

void Finish(State& st) {
    if (!st.pending || !st.pendShell) return;
    st.pending = false;
    const auto t0 = std::chrono::steady_clock::now();
    st.pendShell->overlayEnd(st.overlay, st.pendRise);
    st.msDraw += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void None(State& st) {
    st.pending = false;
    if (st.count || st.overlay.triangles()) st.overlay.clear();
    st.count = 0;
    for (auto& c : st.cape) c.have = c.hasPrev = false;
}

const hs::TorsoShell::Overlay* Build(State& st, std::uint32_t formId, const hs::TorsoShell& shell, const hs::M34* bones,
                                     const hs::V3* hairLow, float lead) {
    Api& api = TheApi();
    if (!api.get || !shell.ok() || !bones) {
        None(st);
        return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::uint32_t n = 0;
    for (; n < kMaxCapes; ++n) {
        State::One& c = st.cape[n];
        DCCapeInfo info{};
        info.size = sizeof(info);
        if (api.get(formId, n, &info, nullptr, 0, nullptr, 0) != 1) break;
        if (!info.vertexCount || info.vertexCount > 200000u || info.indexCount < 3 || info.indexCount > 3000000u) break;
        c.next.resize(size_t(info.vertexCount) * 3);
        const std::uint32_t nvAsked = info.vertexCount;
        if (api.get(formId, n, &info, c.next.data(), nvAsked, nullptr, 0) != 1 || info.vertexCount != nvAsked) break;
        bool finite = true;
        for (float v : c.next) finite = finite && std::isfinite(v);
        for (float v : info.refToSpine2) finite = finite && std::isfinite(v);
        if (!finite) break;
        if (!c.have || info.meshSerial != c.meshSerial || c.idx.size() != info.indexCount) {
            c.idx.assign(info.indexCount, 0);
            DCCapeInfo again{};
            again.size = sizeof(again);
            if (api.get(formId, n, &again, nullptr, 0, c.idx.data(), info.indexCount) != 1 || again.meshSerial != info.meshSerial) break;
            c.meshSerial = info.meshSerial;
            c.have = false;
        }
        if (!c.have || info.frameSerial != c.frameSerial) {
            c.hasPrev = c.have && info.frameSerial == c.frameSerial + 1 && c.pos.size() == c.next.size();
            c.prev.swap(c.pos);
            c.pos.swap(c.next);
            c.frameSerial = info.frameSerial;
            c.have = true;
        } else {
            c.hasPrev = false;
        }
        std::memcpy(c.refToSpine2, info.refToSpine2, sizeof(c.refToSpine2));
        c.flags = info.flags;
    }
    for (std::uint32_t k = n; k < kMaxCapes; ++k) st.cape[k].have = st.cape[k].hasPrev = false;
    st.count = n;
    st.pending = false;
    if (!n) {
        if (st.overlay.triangles()) st.overlay.clear();
        return nullptr;
    }
    hs::TorsoShell::Pose ps;
    hs::TorsoShell::Frame fr;
    shell.pose(bones, ps);
    shell.frame(ps, fr);
    if (!fr.ok) {
        st.overlay.clear();
        return nullptr;
    }
    float hLow = -1e30f;
    if (hairLow) {
        hs::TorsoShell::Q q;
        std::uint8_t hint = 2;
        if (shell.query(fr, *hairLow, q, hint)) hLow = q.h - 10.0f;
    }

    const float gap = st.builtAt.time_since_epoch().count() ? std::chrono::duration<float>(t0 - st.builtAt).count() : 0.1f;
    const float rise = std::min(kCapeRise * std::clamp(gap, 1.0f / 240.0f, 0.1f), 0.9f * hs::TorsoShell::kCapeThin) / fr.s;
    st.builtAt = t0;
    shell.overlayBegin(st.overlay, hLow);
    std::uint32_t verts = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        const State::One& c = st.cape[k];
        const hs::M34 toWorld = bones[3] * FromRows(c.refToSpine2);
        const std::uint32_t nv = std::uint32_t(c.pos.size() / 3);
        shell.overlayAdd(st.overlay, fr, toWorld, c.pos.data(), nv, c.hasPrev ? c.prev.data() : nullptr, lead, c.idx.data(),
                         std::uint32_t(c.idx.size()), kCapePad / fr.s);
        verts += nv;
    }
    st.pendShell = &shell;
    st.pendRise = rise;
    st.pending = true;
    if (st.builds > 6000) {
        st.builds = 0;
        st.ms = st.msDraw = 0.0;
    }
    ++st.builds;
    st.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.tris = st.overlay.triangles();
    st.verts = verts;
    if (!api.served && st.tris) {
        api.served = true;

        const bool sheet = (st.cape[0].flags & DC_CAPE_SHEET) != 0;
        const bool live = (st.cape[0].flags & DC_CAPE_LIVE_SHOULDERS) != 0 || !sheet;
        spdlog::info("cape link: first cape read for actor {:08X}: {} cape(s), {} points, {} triangles for the body shell's table; "
                     "the first is {}, its shoulder part {}",
                     formId, n, verts, st.tris, sheet ? "one sheet" : "per-vertex cloth",
                     live ? "as the game draws it" : "at its bind place (Dynamic Cloaks before 1.1.1: hair can lie under the drawn shoulder part)");
    }
    return st.overlay.on(shell.id()) ? &st.overlay : nullptr;
}

bool OwnsShape(std::uint32_t formId, const void* geometry) {
    Api& api = TheApi();
    return api.owns && geometry && api.owns(formId, geometry) == 1;
}

std::uint32_t Stamp(std::uint32_t formId) {
    Api& api = TheApi();
    if (!api.get) return 0;
    std::uint32_t h = 0;
    for (std::uint32_t k = 0; k < kMaxCapes; ++k) {
        DCCapeInfo info{};
        info.size = sizeof(info);
        if (api.get(formId, k, &info, nullptr, 0, nullptr, 0) != 1) break;
        h = (h ^ info.meshSerial) * 16777619u + k + 1u;
    }
    return h;
}

std::string Line(const State& st) {
    const double b = st.builds ? double(st.builds) : 1.0;
    return std::format("{} cape(s), {} points, read {} times: {:.3f} ms each on the main thread, {:.3f} ms each on the worker (table drawn {} "
                       "times since the hair came)", st.count, st.verts, st.builds, st.ms / b, st.msDraw / b, st.overlay.draws());
}

}
