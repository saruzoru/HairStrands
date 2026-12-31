// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "length_ui.h"
#include "config.h"
#include "npc_style_io.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hsp::length {
namespace {
constexpr std::uint32_t FourCC(char a, char b, char c, char d) {
    return (std::uint32_t(std::uint8_t(a)) << 24) | (std::uint32_t(std::uint8_t(b)) << 16) |
           (std::uint32_t(std::uint8_t(c)) << 8) | std::uint32_t(std::uint8_t(d));
}

constexpr RE::FormID kPlayer = 0x14;
constexpr std::uint32_t kUniqueId = FourCC('H', 'S', 'T', 'R');

constexpr std::uint32_t kRecord = FourCC('H', 'L', 'E', 'N');
constexpr std::uint32_t kRecordVersion = 3;
constexpr std::uint32_t kStyleRecord = FourCC('H', 'N', 'P', 'C');
constexpr std::uint32_t kOffRecord = FourCC('H', 'N', 'O', 'F');

constexpr std::string_view kMenu = "RaceSex Menu";
constexpr const char* kAddSliders = "_root.RaceSexMenuBaseInstance.RaceSexPanelsInstance.RSM_AddSliders";
constexpr const char* kSetSliderParameters = "_root.RaceSexMenuBaseInstance.RaceSexPanelsInstance.RSM_SetSliderParameters";
constexpr const char* kCustomSliders = "_root.RaceSexMenuBaseInstance.RaceSexPanelsInstance.customSliders";

constexpr const char* kSliderName[kKinds] = {"Length", "Uneven Ends", "Thin Ends", "Curl", "Grease"};
constexpr const char* kHeaderName = "\xE2\x86\x93 Experimental \xE2\x86\x93";
constexpr const char* kHeaderCallback = "HairStrandsExperimental";
constexpr const char* kCallback[kKinds] = {"HairStrandsLength", "HairStrandsLengthVariation", "HairStrandsLengthTaper",
                                           "HairStrandsCurl", "HairStrandsGrease"};
constexpr int kCategoryHair = 256;

constexpr std::uint32_t Ix(Kind k) { return std::uint32_t(k); }

using Values = std::array<float, kKinds>;
constexpr float kNone = std::numeric_limits<float>::quiet_NaN();

struct EntryV1 {
    std::uint32_t id;
    float value;
};
static_assert(sizeof(EntryV1) == 8);
struct EntryV2 {
    std::uint32_t id;
    float value[3];
};
static_assert(sizeof(EntryV2) == 16);
struct Entry {
    std::uint32_t id;
    float value[kKinds];
};
static_assert(sizeof(Entry) == 24);

std::shared_mutex g_lock;
std::unordered_map<RE::FormID, Values> g_values;
style_io::Settings g_npc;
std::atomic<std::uint32_t> g_generation{0};
std::atomic<float> g_default[kKinds]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
std::atomic<float> g_playerValue[kKinds]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
std::atomic<bool> g_playerOwn[kKinds]{false, false, false, false, false};
std::atomic<std::uint32_t> g_others{0};
std::atomic<std::uint32_t> g_epoch{0};
std::atomic<bool> g_seen{false};
std::atomic<bool> g_syncQueued{false};
std::atomic<bool> g_serialization{false}, g_events{false};

float Clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }

bool First(std::atomic<bool>& flag) { return !flag.exchange(true, std::memory_order_relaxed); }

template <class F>
void NoThrow(const char* what, F&& f) noexcept {
    try {
        f();
    } catch (const std::exception& e) {
        spdlog::error("hair length: {} failed ({})", what, e.what());
    } catch (...) {
        spdlog::error("hair length: {} failed", what);
    }
}

void RefreshCachesLocked() {
    const auto it = g_values.find(kPlayer);
    const bool own = it != g_values.end();
    for (std::uint32_t k = 0; k < kKinds; ++k) {
        const bool has = own && std::isfinite(it->second[k]);
        if (has) g_playerValue[k].store(it->second[k], std::memory_order_relaxed);
        g_playerOwn[k].store(has, std::memory_order_release);
    }
    g_others.store(std::uint32_t(g_values.size() - (own ? 1 : 0)), std::memory_order_release);
}

bool Store(RE::FormID actor, Kind kind, float v) {
    const std::uint32_t k = Ix(kind);
    {
        std::unique_lock lk(g_lock);
        Values none;
        none.fill(kNone);
        const auto [it, added] = g_values.try_emplace(actor, none);
        if (!added && it->second[k] == v) return false;
        it->second[k] = v;
        if (actor == kPlayer) {
            g_playerValue[k].store(v, std::memory_order_relaxed);
            g_playerOwn[k].store(true, std::memory_order_release);
        } else if (added) {
            g_others.fetch_add(1, std::memory_order_release);
        }
    }
    g_epoch.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool KindOf(const char* callback, Kind& kind) {
    if (!callback) return false;
    for (std::uint32_t k = 0; k < kKinds; ++k)
        if (_stricmp(callback, kCallback[k]) == 0) { kind = Kind(k); return true; }
    return false;
}

RE::GPtr<RE::GFxMovieView> Movie() {
    auto* ui = RE::UI::GetSingleton();
    if (!ui) return {};
    const auto menu = ui->GetMenu(kMenu);
    if (!menu) return {};
    return menu->uiMovie;
}

int CustomSliders(RE::GFxMovieView& movie, bool& ours) {
    ours = false;
    RE::GFxValue list;
    if (!movie.GetVariable(&list, kCustomSliders) || !list.IsArray()) return -1;
    const std::uint32_t n = list.GetArraySize();
    for (std::uint32_t i = 0; i < n && !ours; ++i) {
        RE::GFxValue entry, name;
        if (!list.GetElement(i, &entry) || !entry.IsObject()) continue;
        if (!entry.GetMember("callbackName", &name) || !name.IsString()) continue;
        const char* s = name.GetString();
        ours = s && _stricmp(s, kCallback[0]) == 0;
    }
    return int(n);
}

bool MoveSlider(RE::GFxMovieView& movie) {
    bool all = true;
    for (std::uint32_t k = 0; k < kKinds; ++k) {
        const std::string pos = std::format("{:.4f}", For(kPlayer, Kind(k)));
        const RE::GFxValue args[5] = {RE::GFxValue(kCallback[k]), RE::GFxValue("0"), RE::GFxValue("1"), RE::GFxValue("0.01"),
                                      RE::GFxValue(pos.c_str())};
        const bool ok = movie.Invoke(kSetSliderParameters, nullptr, args, 5);
        spdlog::debug("hair length: RaceMenu slider '{}' set to {} (invoke {})", kSliderName[k], pos, ok ? "ok" : "FAILED");
        all = all && ok;
    }
    return all;
}

void AddSlider(const char* event) {
    if (!Cfg().raceMenuRows) {
        spdlog::debug("hair length: {}: RaceMenu rows switched off (bRaceMenuExperimental=0)", event);
        return;
    }
    const auto movie = Movie();
    if (!movie) {
        spdlog::info("hair length: {} came, but the RaceSex Menu has no movie now: no slider added", event);
        return;
    }
    bool ours = false;
    const int before = CustomSliders(*movie, ours);
    if (ours) {
        spdlog::debug("hair length: {}: the slider is already listed ({} plugin sliders)", event, before);
        MoveSlider(*movie);
        return;
    }
    const float pos = For(kPlayer);
    std::string def[kKinds + 1];
    RE::GFxValue args[kKinds + 1];
    def[0] = std::format("{};;{};;{};;0;;1;;1;;0", kHeaderName, kCategoryHair, kHeaderCallback);
    args[0] = RE::GFxValue(def[0].c_str());
    for (std::uint32_t k = 0; k < kKinds; ++k) {
        def[k + 1] = std::format("{};;{};;{};;0;;1;;0.01;;{:.4f}", kSliderName[k], kCategoryHair, kCallback[k], For(kPlayer, Kind(k)));
        args[k + 1] = RE::GFxValue(def[k + 1].c_str());
    }
    const bool ok = movie->Invoke(kAddSliders, nullptr, args, kKinds + 1);
    const int after = CustomSliders(*movie, ours);
    const bool added = after >= 0 ? ours : ok;
    if (!added) {
        spdlog::warn("hair length: {}: RSM_AddSliders did not list the slider (invoke {}, plugin sliders {} -> {})", event,
                     ok ? "ok" : "failed", before, after);
        return;
    }
    if (First(g_seen))
        spdlog::info("hair length: RaceMenu sliders '{}', '{}', '{}', '{}', '{}' added to the Hair tab (length {:.2f}; {}; invoke {}, plugin "
                     "sliders {} -> {})", kSliderName[0], kSliderName[1], kSliderName[2], kSliderName[3], kSliderName[4], pos, event,
                     ok ? "ok" : "returned false", before, after);
    else
        spdlog::debug("hair length: RaceMenu slider added again at {:.2f} ({}; plugin sliders {} -> {})", pos, event, before, after);
}

void QueueAddSlider(const char* event) {
    const auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) {
        spdlog::warn("hair length: no SKSE task interface: the RaceMenu slider cannot be added");
        return;
    }
    tasks->AddUITask([event] { NoThrow("adding the RaceMenu slider", [event] { AddSlider(event); }); });
}

void QueueMoveSlider() {
    auto* ui = RE::UI::GetSingleton();
    if (!ui || !ui->IsMenuOpen(kMenu)) return;
    const auto* tasks = SKSE::GetTaskInterface();
    if (!tasks) return;
    if (g_syncQueued.exchange(true, std::memory_order_acq_rel)) return;
    tasks->AddUITask([] {
        g_syncQueued.store(false, std::memory_order_release);
        NoThrow("moving the RaceMenu slider", [] {
            if (const auto movie = Movie()) MoveSlider(*movie);
        });
    });
}

void OnRaceMenuEvent(const char* what, const SKSE::ModCallbackEvent& ev) {
    static std::atomic<bool> s_init{false}, s_reinit{false}, s_change{false}, s_ours{false};
    if (_stricmp(what, "Initialized") == 0) {
        if (First(s_init)) spdlog::info("hair length: mod event RSM_Initialized received (RaceMenu's events reach the plugin)");
        else spdlog::debug("hair length: RSM_Initialized");
        QueueAddSlider("RSM_Initialized");
    } else if (_stricmp(what, "Reinitialized") == 0) {
        if (First(s_reinit)) spdlog::info("hair length: mod event RSM_Reinitialized received");
        else spdlog::debug("hair length: RSM_Reinitialized");
        QueueAddSlider("RSM_Reinitialized");
    } else if (_stricmp(what, "SliderChange") == 0) {
        const char* callback = ev.strArg.c_str();
        if (!callback) callback = "";
        if (First(s_change)) spdlog::info("hair length: mod event RSM_SliderChange received (slider '{}', {:.3f})", callback, ev.numArg);
        Kind kind{};
        if (!KindOf(callback, kind)) return;
        const float v = ev.numArg;
        if (!std::isfinite(v)) {
            spdlog::warn("hair length: RSM_SliderChange for our slider '{}' without a usable value: ignored", callback);
            return;
        }
        const bool changed = Store(kPlayer, kind, Clamp01(v));
        if (First(s_ours)) spdlog::info("hair length: the RaceMenu slider '{}' set the player's value to {:.2f}", kSliderName[Ix(kind)], Clamp01(v));
        else spdlog::debug("hair length: RaceMenu slider '{}' {:.3f}{}", kSliderName[Ix(kind)], v, changed ? "" : " (unchanged)");
    }
}

class ModEventSink final : public RE::BSTEventSink<SKSE::ModCallbackEvent> {
public:
    static ModEventSink* GetSingleton() {
        static ModEventSink instance;
        return &instance;
    }

    RE::BSEventNotifyControl ProcessEvent(const SKSE::ModCallbackEvent* ev, RE::BSTEventSource<SKSE::ModCallbackEvent>*) override {
        if (ev) {
            const char* name = ev->eventName.c_str();
            if (name && _strnicmp(name, "RSM_", 4) == 0)
                NoThrow("a RaceMenu event", [&] { OnRaceMenuEvent(name + 4, *ev); });
        }
        return RE::BSEventNotifyControl::kContinue;
    }

private:
    ModEventSink() = default;
};

void OnSave(SKSE::SerializationInterface* intfc) {
    NoThrow("writing the co-save record", [intfc] {
        if (!intfc) return;
        std::vector<Entry> rows;
        std::vector<style_io::Row> styles;
        std::vector<style_io::Off> off;
        {
            std::shared_lock lk(g_lock);
            rows.reserve(g_values.size());
            for (const auto& [id, v] : g_values) rows.push_back(Entry{id, {v[0], v[1], v[2], v[3], v[4]}});
            g_npc.records(styles, off);
        }
        if (!rows.empty()) {
            const auto count = std::uint32_t(rows.size());
            if (!intfc->OpenRecord(kRecord, kRecordVersion) || !intfc->WriteRecordData(&count, std::uint32_t(sizeof(count))) ||
                !intfc->WriteRecordData(rows.data(), std::uint32_t(count * sizeof(Entry)))) {
                spdlog::error("hair length: the co-save record could not be written ({} value(s) not saved)", count);
                return;
            }
            spdlog::debug("hair length: {} value(s) saved", count);
        }
        for (const auto& row : styles) {
            if (!intfc->WriteRecord(kStyleRecord, style_io::kVersion, &row, std::uint32_t(sizeof(row)))) {
                spdlog::error("NPC hair: could not write all {} styles", styles.size());
                return;
            }
        }
        for (const auto& row : off) {
            if (!intfc->WriteRecord(kOffRecord, style_io::kOffVersion, &row, std::uint32_t(sizeof(row)))) {
                spdlog::error("NPC hair: could not write all {} disabled entries", off.size());
                return;
            }
        }
    });
}

bool IsNPC(RE::FormID id) {
    auto* npc = RE::TESForm::LookupByID<RE::TESNPC>(id);
    return npc && !npc->IsDeleted();
}

bool ActorOrUnloaded(RE::FormID id) {
    auto* form = RE::TESForm::LookupByID(id);
    return !form || (form->As<RE::Actor>() && !form->IsDeleted());
}

bool IsHair(RE::FormID id) {
    auto* part = RE::TESForm::LookupByID<RE::BGSHeadPart>(id);
    if (!part || part->IsDeleted() || part->type != RE::BGSHeadPart::HeadPartType::kHair) return false;
    const auto* model = part->GetModel();
    return model && *model;
}

void OnLoad(SKSE::SerializationInterface* intfc) {
    NoThrow("reading the co-save record", [intfc] {
        if (!intfc) return;
        std::uint32_t type = 0, version = 0, length = 0;
        std::unordered_map<RE::FormID, Values> loaded;
        std::uint32_t lengthVersion = 0, dropped = 0;
        style_io::Settings npc;
        std::vector<style_io::Off> off;
        std::uint32_t seen = 0;
        while (intfc->GetNextRecordInfo(type, version, length)) {
            if (type == kOffRecord) {
                if (off.size() < 2u * style_io::kMaxRecords) {
                    if (auto row = style_io::ReadOff(*intfc, version, length, IsNPC, ActorOrUnloaded)) off.push_back(*row);
                }
                continue;
            }
            if (type == kStyleRecord) {
                if (++seen <= style_io::kMaxRecords) {
                    const auto row = style_io::Read(*intfc, version, length, IsNPC, IsHair);
                    if (row) npc.setBase(row->base, NpcStyle{row->hair, row->values});
                }
                continue;
            }
            if (type != kRecord) continue;
            if (version < 1 || version > kRecordVersion) {
                spdlog::warn("hair length: co-save record version {} is not known (this build reads 1 to {}): ignored", version, kRecordVersion);
                continue;
            }
            const std::uint32_t rowSize = version == 1   ? std::uint32_t(sizeof(EntryV1))
                                          : version == 2 ? std::uint32_t(sizeof(EntryV2))
                                                         : std::uint32_t(sizeof(Entry));
            std::uint32_t count = 0;
            if (length < sizeof(count) || intfc->ReadRecordData(&count, std::uint32_t(sizeof(count))) != sizeof(count)) {
                spdlog::warn("hair length: co-save record too short ({} bytes): ignored", length);
                continue;
            }
            const std::uint32_t fits = std::uint32_t((length - sizeof(count)) / rowSize);
            if (count > fits) {
                spdlog::warn("hair length: co-save record names {} value(s) but holds {}", count, fits);
                count = fits;
            }
            lengthVersion = version;
            loaded.clear();
            loaded.reserve(std::min(count, 65536u));
            dropped = 0;
            for (std::uint32_t i = 0; i < count; ++i) {
                Entry e{};
                for (float& f : e.value) f = kNone;
                bool read = false;
                if (version == 1) {
                    EntryV1 e1{};
                    read = intfc->ReadRecordData(&e1, rowSize) == rowSize;
                    e.id = e1.id;
                    e.value[0] = e1.value;
                } else if (version == 2) {
                    EntryV2 e2{};
                    read = intfc->ReadRecordData(&e2, rowSize) == rowSize;
                    e.id = e2.id;
                    for (std::uint32_t k = 0; k < 3; ++k) e.value[k] = e2.value[k];
                } else {
                    read = intfc->ReadRecordData(&e, rowSize) == rowSize;
                }
                if (!read) {
                    spdlog::warn("hair length: co-save record ends after {} of {} value(s)", i, count);
                    break;
                }
                Values v;
                bool any = false;
                for (std::uint32_t k = 0; k < kKinds; ++k) {
                    v[k] = std::isfinite(e.value[k]) ? Clamp01(e.value[k]) : kNone;
                    any = any || std::isfinite(v[k]);
                }
                RE::FormID id = 0;
                if (!any || !intfc->ResolveFormID(e.id, id) || id == 0) {
                    ++dropped;
                    continue;
                }
                loaded[id] = v;
            }
        }

        for (const auto& row : off) npc.restoreOff(row, loaded);
        const auto kept = loaded.size(), keptStyles = npc.bases.size();
        {
            std::unique_lock lk(g_lock);
            g_values.swap(loaded);
            RefreshCachesLocked();
            g_npc = std::move(npc);
            g_epoch.fetch_add(1, std::memory_order_relaxed);
            g_generation.fetch_add(1, std::memory_order_release);
        }
        if (lengthVersion) {
            spdlog::info("hair length: {} character(s) loaded from the save (record version {}), {} dropped; the player's length {:.2f}{}, "
                         "uneven ends {:.2f}, thin ends {:.2f}, curl {:.2f}, grease {:.2f}", kept, lengthVersion, dropped, For(kPlayer),
                         HasOwn(kPlayer) ? "" : " (the default)", For(kPlayer, Kind::kVariation), For(kPlayer, Kind::kTaper),
                         For(kPlayer, Kind::kCurl), For(kPlayer, Kind::kGrease));
        }
        if (seen || !off.empty()) spdlog::info("NPC hair: {} saved bases, {} exclusions read", keptStyles, off.size());
    });
}

void OnRevert(SKSE::SerializationInterface*) {
    NoThrow("clearing the values", [] {
        {
            std::unique_lock lk(g_lock);
            g_values.clear();
            g_npc = {};
            RefreshCachesLocked();
            g_epoch.fetch_add(1, std::memory_order_relaxed);
            g_generation.fetch_add(1, std::memory_order_release);
        }
    });
}

}

void InstallSerialization() {
    const auto* intfc = SKSE::GetSerializationInterface();
    if (!intfc) {
        spdlog::error("hair length: no SKSE serialization interface: hair lengths are not saved");
        return;
    }
    if (!First(g_serialization)) return;
    intfc->SetUniqueID(kUniqueId);
    intfc->SetRevertCallback(OnRevert);
    intfc->SetSaveCallback(OnSave);
    intfc->SetLoadCallback(OnLoad);
    spdlog::info("installed: co-save records 'HLEN' (per character), 'HNPC' (NPC base styles), 'HNOF' (NPC exclusions)");
}

void InstallEvents() {
    auto* source = SKSE::GetModCallbackEventSource();
    if (!source) {
        spdlog::warn("hair length: no SKSE mod event source: no RaceMenu slider");
        return;
    }
    if (!First(g_events)) return;
    source->AddEventSink(ModEventSink::GetSingleton());
    spdlog::info("installed: mod event sink (RaceMenu's RSM_Initialized / RSM_Reinitialized / RSM_SliderChange)");
}

void SetDefault(Kind kind, float v) {
    if (!std::isfinite(v)) return;
    v = Clamp01(v);
    if (g_default[Ix(kind)].exchange(v, std::memory_order_relaxed) != v) g_epoch.fetch_add(1, std::memory_order_relaxed);
}
void SetDefault(float v) { SetDefault(Kind::kLength, v); }

float For(RE::FormID actor, Kind kind) {
    const std::uint32_t k = Ix(kind);
    if (actor == kPlayer) {
        if (g_playerOwn[k].load(std::memory_order_acquire)) return g_playerValue[k].load(std::memory_order_relaxed);
        return g_default[k].load(std::memory_order_relaxed);
    }
    if (g_others.load(std::memory_order_acquire) != 0) {
        std::shared_lock lk(g_lock);
        const auto it = g_values.find(actor);
        if (it != g_values.end() && std::isfinite(it->second[k])) return it->second[k];
    }
    return g_default[k].load(std::memory_order_relaxed);
}
float For(RE::FormID actor) { return For(actor, Kind::kLength); }

float OwnOr(RE::FormID actor, Kind kind, float fallback) {
    const std::uint32_t k = Ix(kind);
    if (actor == kPlayer) {
        if (g_playerOwn[k].load(std::memory_order_acquire)) return g_playerValue[k].load(std::memory_order_relaxed);
        return fallback;
    }
    if (g_others.load(std::memory_order_acquire) == 0) return fallback;
    std::shared_lock lk(g_lock);
    const auto it = g_values.find(actor);
    return (it != g_values.end() && std::isfinite(it->second[k])) ? it->second[k] : fallback;
}

void Set(RE::FormID actor, Kind kind, float v) {
    if (actor == 0 || !std::isfinite(v)) return;
    if (!Store(actor, kind, Clamp01(v))) return;
    if (actor == kPlayer) QueueMoveSlider();
}
void Set(RE::FormID actor, float v) { Set(actor, Kind::kLength, v); }

bool HasOwn(RE::FormID actor) {
    if (actor == kPlayer) return g_playerOwn[0].load(std::memory_order_acquire);
    if (g_others.load(std::memory_order_acquire) == 0) return false;
    std::shared_lock lk(g_lock);
    const auto it = g_values.find(actor);
    return it != g_values.end() && std::isfinite(it->second[0]);
}

void AddNpc(RE::FormID actor) {
    if (!actor || actor == kPlayer) return;
    std::unique_lock lk(g_lock);
    if (!g_values.try_emplace(actor, Values{0.5f, 0.0f, 0.0f, 0.0f, 0.0f}).second) return;
    g_others.fetch_add(1, std::memory_order_release);
    g_epoch.fetch_add(1, std::memory_order_relaxed);
}

std::vector<RE::FormID> NpcIDs() {
    std::vector<RE::FormID> ids;
    if (!g_others.load(std::memory_order_acquire)) return ids;
    std::shared_lock lk(g_lock);
    ids.reserve(g_values.size());
    for (const auto& [id, v] : g_values)
        if (id && id != kPlayer && std::isfinite(v[0])) ids.push_back(id);
    return ids;
}

std::optional<NpcStyle> BaseStyle(RE::FormID base) {
    std::shared_lock lk(g_lock);
    const auto it = g_npc.bases.find(base);
    if (it == g_npc.bases.end()) return std::nullopt;
    return it->second;
}

NpcStyle ActorStyle(RE::FormID actor) {
    std::shared_lock lk(g_lock);
    NpcStyle style;
    if (const auto it = g_values.find(actor); it != g_values.end()) {
        for (std::size_t i = 0; i < kKinds; ++i)
            if (std::isfinite(it->second[i])) style.values[i] = it->second[i];
    }
    style.disabled = g_npc.offActors.contains(actor);
    return style;
}

bool SetActorOff(RE::FormID actor, RE::FormID base, bool disabled, std::uint32_t generation) {
    std::unique_lock lk(g_lock);
    if (generation != g_generation.load(std::memory_order_relaxed) || (disabled && !base) ||
        !g_npc.setActorOff(actor, base, disabled)) return false;
    g_epoch.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::vector<style_io::Off> ActorExclusions() {
    std::shared_lock lk(g_lock);
    std::vector<style_io::Off> rows;
    rows.reserve(g_npc.offActors.size());
    for (auto [id, base] : g_npc.offActors) rows.push_back({id, style_io::Scope::Actor, base});
    std::sort(rows.begin(), rows.end(), [](auto a, auto b) { return a.id < b.id; });
    return rows;
}

bool SaveNpcStyle(RE::FormID id, bool individual, NpcStyle style, std::uint32_t generation, RE::FormID owner) {
    if (!style_io::ValidBase(id) || !style_io::Normalize(style.values)) return false;
    std::unique_lock lk(g_lock);
    if (generation != g_generation.load(std::memory_order_relaxed)) return false;
    if (individual) {
        auto it = g_values.find(id);
        if (it == g_values.end() || style.hair) return false;
        if (style.disabled) {
            if (!owner && g_npc.offActors.contains(id)) owner = g_npc.offActors.at(id);
            if (!g_npc.setActorOff(id, owner, true)) return false;
        } else g_npc.offActors.erase(id);
        if (style.defaults()) {
            g_values.erase(it);
            g_others.fetch_sub(1, std::memory_order_release);
        } else it->second = style.values;
    } else if (!g_npc.setBase(id, style)) {
        return false;
    }
    g_epoch.fetch_add(1, std::memory_order_relaxed);
    return true;
}

style_io::Settings NpcSettings() {
    std::shared_lock lk(g_lock);
    return g_npc;
}

std::vector<RE::FormID> BaseIDs() {
    std::shared_lock lk(g_lock);
    std::vector<RE::FormID> ids;
    ids.reserve(g_npc.bases.size());
    for (const auto& entry : g_npc.bases) ids.push_back(entry.first);
    return ids;
}

std::uint32_t GameGeneration() { return g_generation.load(std::memory_order_acquire); }

void Clear(RE::FormID actor) {
    {
        std::unique_lock lk(g_lock);
        if (g_values.erase(actor) == 0) return;
        g_npc.offActors.erase(actor);
        if (actor == kPlayer) {
            for (auto& own : g_playerOwn) own.store(false, std::memory_order_release);
        } else {
            g_others.fetch_sub(1, std::memory_order_release);
        }
    }
    g_epoch.fetch_add(1, std::memory_order_relaxed);
    if (actor == kPlayer) QueueMoveSlider();
}

std::uint32_t Epoch() { return g_epoch.load(std::memory_order_relaxed); }

bool RaceMenuSliderSeen() { return g_seen.load(std::memory_order_relaxed); }

namespace {
std::mutex g_hairLock;
std::string g_hair;
}
void NoteHair(const std::string& name) {
    std::lock_guard lk(g_hairLock);
    if (g_hair != name) g_hair = name;
}
std::string CurrentHair() {
    std::lock_guard lk(g_hairLock);
    return g_hair;
}

}
