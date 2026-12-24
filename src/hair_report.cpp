// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "hair_report.h"
#include "config.h"

#include <atomic>

namespace hsp::report {
namespace {
std::atomic<bool> g_queued{false};
std::atomic<std::int64_t> g_lastMs{0};
std::atomic<std::uint32_t> g_sinkSeen{0}, g_pollSeen{0};

std::int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class KeySink final : public RE::BSTEventSink<RE::InputEvent*> {
public:
    RE::BSEventNotifyControl ProcessEvent(RE::InputEvent* const* a_event, RE::BSTEventSource<RE::InputEvent*>*) override {
        const int key = hsp::Cfg().hairReportKey;
        if (key <= 0 || !a_event) return RE::BSEventNotifyControl::kContinue;
        for (auto* e = *a_event; e; e = e->next) {
            if (e->GetEventType() != RE::INPUT_EVENT_TYPE::kButton || e->GetDevice() != RE::INPUT_DEVICE::kKeyboard) continue;
            const auto* b = e->AsButtonEvent();
            if (b && b->IsDown() && b->GetIDCode() == std::uint32_t(key)) {
                g_sinkSeen.fetch_add(1, std::memory_order_relaxed);
                Request("key");
            }
        }
        return RE::BSEventNotifyControl::kContinue;
    }
};
KeySink g_sink;
bool g_installed = false;

}

std::filesystem::path Dir() {
    wchar_t* docs = nullptr;
    std::filesystem::path dir;
    if (::SHGetKnownFolderPath(FOLDERID_Documents, KF_FLAG_DEFAULT, nullptr, &docs) == S_OK && docs)
        dir = std::filesystem::path(docs) / "My Games" / "Skyrim Special Edition" / "SKSE" / "HairStrands_reports";
    if (docs) ::CoTaskMemFree(docs);
    return dir;
}

void InstallInput() {
    if (g_installed) return;
    auto* mgr = RE::BSInputDeviceManager::GetSingleton();
    if (!mgr) {
        spdlog::warn("hair report: no input device manager: the report key is off (the F1 panel's button still works)");
        return;
    }
    mgr->AddEventSink(&g_sink);
    g_installed = true;
    const int key = hsp::Cfg().hairReportKey;
    if (key > 0) spdlog::info("hair report: key {} (0x{:02X}) saves a hair report, in game and in RaceMenu", key, key);
    else spdlog::info("hair report: key off (iHairReportKey=0); the F1 panel's button still works");
}

void Request(const char* source) {
    const std::int64_t now = NowMs();
    if (now - g_lastMs.load(std::memory_order_relaxed) < 500) return;
    if (g_queued.exchange(true, std::memory_order_acq_rel)) return;
    g_lastMs.store(now, std::memory_order_relaxed);
    const auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) {
        g_queued.store(false, std::memory_order_release);
        spdlog::warn("hair report: no SKSE task interface: not saved");
        return;
    }
    tasks->AddUITask([source] {
        g_queued.store(false, std::memory_order_release);
        try {
            SaveNow(source);
        } catch (const std::exception& ex) {
            spdlog::error("hair report: failed ({})", ex.what());
        } catch (...) {
            spdlog::error("hair report: failed (unknown error)");
        }
    });
}

void PollKey() {
    static int keySeen = -1;
    static UINT vk = 0;
    static bool wasDown = false;
    const int key = hsp::Cfg().hairReportKey;
    if (key <= 0 || key > 0xFF) { wasDown = false; return; }
    if (key != keySeen) {
        keySeen = key;
        const UINT sc = (key & 0x80) ? (0xE000u | UINT(key & 0x7F)) : UINT(key);
        vk = ::MapVirtualKeyW(sc, MAPVK_VSC_TO_VK_EX);
        wasDown = true;
    }
    if (!vk) return;
    static ULONGLONG last = 0;
    const ULONGLONG now = ::GetTickCount64();
    if (now - last < 30) return;
    last = now;
    bool down = (::GetAsyncKeyState(int(vk)) & 0x8000) != 0;
    if (down) {
        DWORD pid = 0;
        if (HWND fg = ::GetForegroundWindow()) ::GetWindowThreadProcessId(fg, &pid);
        down = pid == ::GetCurrentProcessId();
    }
    if (down && !wasDown) {
        g_pollSeen.fetch_add(1, std::memory_order_relaxed);
        Request("key");
    }
    wasDown = down;
}

std::string KeyStats() {
    return std::format("key presses seen so far: input sink {}, backup key reader {}", g_sinkSeen.load(std::memory_order_relaxed),
                       g_pollSeen.load(std::memory_order_relaxed));
}

void Chunk(std::vector<std::uint8_t>& out, const char* tag, const void* data, std::size_t bytes) {
    const std::uint32_t n = std::uint32_t(bytes);
    out.insert(out.end(), tag, tag + 4);
    out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(&n), reinterpret_cast<const std::uint8_t*>(&n) + 4);
    if (bytes) out.insert(out.end(), static_cast<const std::uint8_t*>(data), static_cast<const std::uint8_t*>(data) + bytes);
}

std::size_t PutShape(std::vector<std::uint8_t>& out, const Shape& s) {
    const std::size_t np = std::size_t(s.units) * s.points, nv = np * 2;
    if (s.world.size() != nv * 3 || s.unit.size() != s.units) return 0;

    struct Hdr {
        char name[64];
        std::uint32_t kind, part, units, points, vertices, unitBase, visible, source, hair, reserved[7];
    } h{};
    static_assert(sizeof(Hdr) == 128);
    std::memcpy(h.name, s.name.data(), std::min<std::size_t>(s.name.size(), 63));
    h.kind = s.kind; h.part = s.part; h.units = s.units; h.points = s.points; h.vertices = std::uint32_t(nv);
    h.unitBase = s.unitBase; h.visible = s.visible; h.source = s.source; h.hair = s.hair;
    Chunk(out, "SHAP", &h, sizeof(h));
    Chunk(out, "SVTX", s.world.data(), s.world.size() * 4);

    struct Map { std::uint32_t unit; std::uint16_t point; std::uint8_t side, kind; };
    static_assert(sizeof(Map) == 8);
    std::vector<Map> map(nv);
    for (std::size_t v = 0; v < nv; ++v) {
        const std::size_t p = v / 2;
        map[v] = {std::uint32_t(s.unitBase + p / s.points), std::uint16_t(p % s.points), std::uint8_t(v & 1), std::uint8_t(s.kind)};
    }
    Chunk(out, "SMAP", map.data(), map.size() * sizeof(Map));

    std::vector<float> wid(np);
    std::vector<Unit> units = s.unit;
    for (std::size_t p = 0; p < np; ++p) {
        const float* a = &s.world[p * 6];
        const float dx = a[3] - a[0], dy = a[4] - a[1], dz = a[5] - a[2];
        const float w = std::sqrt(dx * dx + dy * dy + dz * dz);
        wid[p] = std::isfinite(w) ? w : 0.0f;
        if (wid[p] > 1e-5f) units[p / s.points].flags |= kUnitDrawn;
    }
    Chunk(out, "SWID", wid.data(), wid.size() * 4);
    Chunk(out, "SUNT", units.data(), units.size() * sizeof(Unit));
    return nv;
}

}
