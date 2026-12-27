// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "npc_hair_override.h"
#include "npc_hair_lines.h"
#include "config.h"

#include <algorithm>
#include <cctype>
#include <cwctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace hsp::npchair {
namespace {
constexpr const char* kDir = "Data/SKSE/Plugins/HairStrands/NPC Hair";
constexpr const char* kBraids = "HairStrands\\Serana\\DLC1FemaleSeranaHair.nif";
constexpr const char* kOriginal = "Actors\\DLC01\\Character\\Hair\\DLC1FemaleSeranaHair.nif";
RE::FormID g_serana = 0;
RE::BGSHeadPart* g_braids = nullptr;
RE::BGSHeadPart* g_line = nullptr;
const char* g_model = nullptr;

std::unordered_map<RE::FormID, RE::BGSHeadPart*> g_table;

bool IEquals(const char* a, const std::string& b) {
    if (!a) return false;
    std::size_t i = 0;
    for (; i < b.size() && a[i]; ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return i == b.size() && a[i] == 0;
}

RE::TESForm* Lookup(RE::TESDataHandler* dh, const Ref& r, std::string& why) {
    const auto* file = dh->LookupModByName(r.plugin);
    if (!file || file->compileIndex == 0xFF) { why = "plugin '" + r.plugin + "' is not loaded"; return nullptr; }
    const RE::FormID local = r.id & (file->IsLight() ? 0x00000FFFu : 0x00FFFFFFu);
    auto* form = dh->LookupForm(local, r.plugin);
    if (!form) why = std::format("no form {:06X} in '{}'", local, r.plugin);
    return form;
}

RE::BGSHeadPart* LookupPart(RE::TESDataHandler* dh, const Ref& r, std::string& why) {
    if (!r.plugin.empty()) {
        auto* form = Lookup(dh, r, why);
        if (!form) return nullptr;
        auto* hp = form->As<RE::BGSHeadPart>();
        if (!hp) why = std::format("{}|{:06X} is not a head part", r.plugin, r.id);
        return hp;
    }

    for (auto* hp : dh->GetFormArray<RE::BGSHeadPart>())
        if (hp && IEquals(hp->formEditorID.c_str(), r.editorId)) return hp;
    why = "no head part with the editor ID '" + r.editorId + "'";
    return nullptr;
}

}

namespace {
void LoadFiles(const std::function<bool(const char* model)>& converted) {
    auto* dh = RE::TESDataHandler::GetSingleton();
    if (!dh) return;
    auto* serana = dh->LookupForm<RE::TESNPC>(0x2B6C, "Dawnguard.esm");
    if (serana) {
        g_serana = serana->GetFormID();
        g_braids = dh->LookupForm<RE::BGSHeadPart>(0xD95D, "Dawnguard.esm");
        g_line = dh->LookupForm<RE::BGSHeadPart>(0xD95C, "Dawnguard.esm");
        if (g_braids && g_line && converted) {
            if (converted(kBraids)) g_model = kBraids;
            else if (converted(kOriginal)) g_model = kOriginal;
        }
        spdlog::info("Serana hair: {:08X}, braids {}, model '{}'", g_serana, Cfg().seranaHair ? "on" : "off",
                     g_model ? g_model : "unavailable, keeping her current hair");
    }
    std::error_code ec;
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(kDir, ec)) {
        for (std::filesystem::directory_iterator it(kDir, ec), end; !ec && it != end; it.increment(ec)) {
            std::wstring ext = it->path().extension().native();
            for (wchar_t& c : ext) c = wchar_t(std::towlower(c));
            std::error_code ec2;
            if (ext == L".ini" && it->is_regular_file(ec2)) files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());
    int lines = 0, bad = 0;
    for (const auto& path : files) {
        std::string fname;
        for (const wchar_t c : path.filename().native()) fname += (c >= 0x20 && c < 0x7F) ? char(c) : '?';
        std::ifstream f(path, std::ios::binary);
        if (!f) { spdlog::warn("NPC hair override: '{}' could not be opened", fname); continue; }
        std::string text;
        int no = 0;
        while (std::getline(f, text)) {
            ++no;
            Line ln;
            std::string why;
            const Parse r = ParseLine(text, ln, why);
            if (r == Parse::Blank) continue;
            ++lines;
            if (r == Parse::Bad) {
                spdlog::warn("NPC hair override: {} line {}: {} (line ignored)", fname, no, why);
                ++bad;
                continue;
            }
            auto* nform = Lookup(dh, ln.npc, why);
            auto* npc = nform ? nform->As<RE::TESNPC>() : nullptr;
            if (!npc) {
                if (nform) why = std::format("{}|{:06X} is not an NPC", ln.npc.plugin, ln.npc.id);
                spdlog::info("NPC hair override: {} line {}: {} (line ignored)", fname, no, why);
                ++bad;
                continue;
            }
            auto* hp = LookupPart(dh, ln.part, why);
            if (!hp) {
                spdlog::info("NPC hair override: {} line {}: {} (line ignored)", fname, no, why);
                ++bad;
                continue;
            }
            const char* model = hp->GetModel();
            const char* edid = hp->formEditorID.c_str() ? hp->formEditorID.c_str() : "";
            if (hp->type != RE::BGSHeadPart::HeadPartType::kHair || !model || !*model) {
                spdlog::info("NPC hair override: {} line {}: head part '{}' is not a hair with a model (line ignored)", fname, no, edid);
                ++bad;
                continue;
            }
            if (converted && !converted(model)) {
                spdlog::info("NPC hair override: {} line {}: the hair '{}' ({}) is not a strand hair (line ignored)", fname, no, edid, model);
                ++bad;
                continue;
            }
            const bool again = g_table.contains(npc->GetFormID());
            g_table[npc->GetFormID()] = hp;
            auto* rec = npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kHair);
            spdlog::info("NPC hair override: {} ({:08X}) wears '{}' ({}) as strands{}; its record's hair: {}{}", npc->GetName() ? npc->GetName() : "",
                         npc->GetFormID(), edid, model, again ? " (replaces an earlier line)" : "",
                         rec ? (rec == hp ? "the same" : (rec->formEditorID.c_str() ? rec->formEditorID.c_str() : "?")) : "none (not loaded)",
                         std::format(" [{} line {}]", fname, no));
        }
    }
    spdlog::info("NPC hair override: {} file(s), {} line(s), {} in use, {} ignored", files.size(), lines, g_table.size(), bad);
}

}

void Load(const std::function<bool(const char* model)>& converted) {
    g_table.clear();
    g_serana = 0;
    g_braids = g_line = nullptr;
    g_model = nullptr;
    try {
        LoadFiles(converted);
    } catch (const std::exception& e) {
        spdlog::error("NPC hair override: reading the files failed ({}); {} line(s) in use", e.what(), g_table.size());
    } catch (...) {
        spdlog::error("NPC hair override: reading the files failed; {} line(s) in use", g_table.size());
    }
}

Choice For(const RE::TESNPC* npc, bool enabled) {
    if (!npc) return {};
    const auto id = npc->GetFormID();
    auto* explicitPart = [&]() -> RE::BGSHeadPart* {
        if (g_table.empty()) return nullptr;
        const auto it = g_table.find(id);
        return it != g_table.end() ? it->second : nullptr;
    }();

    switch (Choose(g_serana && id == g_serana, enabled, g_model != nullptr, explicitPart != nullptr, explicitPart == g_braids)) {
    case Selection::custom: return {explicitPart};
    case Selection::braids: return {g_braids, g_model};
    case Selection::untouched: return {nullptr, nullptr, true};
    default: return {};
    }
}

RE::BGSHeadPart* SeranaLine() { return g_line; }
bool Active(bool enabled) { return !g_table.empty() || (enabled && g_model); }

}
