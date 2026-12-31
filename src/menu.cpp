// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "menu.h"
#include "render.h"

#include "hair_report.h"
#include "length_ui.h"
#include "npc_editor_state.h"
#include "npc_portrait.h"

#include <array>
#include <atomic>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_set>

namespace hsp::menu {
namespace {
using Clock = std::chrono::steady_clock;
constexpr RE::FormID kPlayer = 0x14;

struct ImVec2 { float x = 0, y = 0; };
struct ImVec4 { float x, y, z, w; };

struct Api {
    bool (*slider)(const char*, float*, float, float, const char*, int) = nullptr;
    bool (*checkbox)(const char*, bool*) = nullptr;
    bool (*button)(const char*, ImVec2) = nullptr;
    void (*text)(const char*, const char*) = nullptr;
    void (*separatorText)(const char*) = nullptr;
    void (*sameLine)(float, float) = nullptr;
    bool (*collapsing)(const char*, int) = nullptr;

    bool (*hovered)(int) = nullptr;
    void (*setTooltip)(const char*, ...) = nullptr;
    bool (*beginTooltip)() = nullptr;
    void (*endTooltip)() = nullptr;
    void (*pushWrap)(float) = nullptr;
    void (*popWrap)() = nullptr;
    void (*wrapped)(const char*, ...) = nullptr;
    bool (*inputText)(const char*, char*, std::size_t, int, void*, void*) = nullptr;
    bool (*smallButton)(const char*) = nullptr;
    void (*line)() = nullptr;
    void (*spacing)() = nullptr;
    void (*indent)(float) = nullptr;
    void (*unindent)(float) = nullptr;
    void (*alignText)() = nullptr;
    void (*beginDisabled)(bool) = nullptr;
    void (*endDisabled)() = nullptr;
    void (*beginGroup)() = nullptr;
    void (*endGroup)() = nullptr;
    void (*pushColour)(int, ImVec4) = nullptr;
    void (*popColour)(int) = nullptr;
    const char* (*colourName)(int) = nullptr;
    void (*itemWidth)(float) = nullptr;
    void (*available)(ImVec2*) = nullptr;
    void (*textSize)(ImVec2*, const char*, const char*, bool, float) = nullptr;
    float (*fontSize)() = nullptr;
    float (*frameHeight)() = nullptr;
    float (*cursorX)() = nullptr;
    void (*setCursorX)(float) = nullptr;
} g;

constexpr int kColText = 0, kColPopup = 4, kColButton = 21, kColButtonHovered = 22, kColButtonActive = 23;
constexpr int kColSliderGrab = 19, kColSliderGrabActive = 20;
constexpr int kHoverDisabled = 1 << 10;
constexpr int kSliderClamp = 1 << 4;
constexpr int kSliderNoInput = 1 << 7;

constexpr ImVec4 kGold{0.93f, 0.79f, 0.55f, 1.0f}, kGoldBright{1.0f, 0.88f, 0.67f, 1.0f};
constexpr ImVec4 kGrab{0.93f, 0.79f, 0.55f, 0.45f}, kGrabActive{0.93f, 0.79f, 0.55f, 0.65f};
constexpr ImVec4 kDark{0.08f, 0.07f, 0.06f, 1.0f}, kQuiet{0.72f, 0.72f, 0.72f, 1.0f}, kTip{0.06f, 0.06f, 0.07f, 0.97f};
constexpr ImVec4 kChanged{0.62f, 0.82f, 1.0f, 1.0f}, kWarn{1.0f, 0.72f, 0.42f, 1.0f};

class Colour {
public:
    Colour(int index, const ImVec4& c, bool on = true) : on_(on && g.pushColour) {
        if (on_) g.pushColour(index, c);
    }
    ~Colour() {
        if (on_) g.popColour(1);
    }
    Colour(const Colour&) = delete;
    Colour& operator=(const Colour&) = delete;

private:
    bool on_;
};

float Em() { return g.fontSize ? std::max(g.fontSize(), 8.0f) : 20.0f; }
float Avail() {
    ImVec2 v;
    if (g.available) g.available(&v);
    return v.x > 1.0f ? v.x : 30.0f * Em();
}
float TextWidth(const std::string& s) {
    if (!g.textSize) return 0.5f * Em() * float(s.size());
    ImVec2 v;
    g.textSize(&v, s.c_str(), nullptr, true, -1.0f);
    return v.x;
}
float ButtonWidth(const std::string& s) { return TextWidth(s) + 0.9f * Em(); }
float CursorX() { return g.cursorX ? g.cursorX() : 0.0f; }
float CheckIndent() { return (g.frameHeight ? g.frameHeight() : 1.3f * Em()) + 0.15f * Em(); }
void SameLine(float gapEm = -1.0f) { g.sameLine(0.0f, gapEm < 0.0f ? -1.0f : gapEm * Em()); }
void SameLineAt(float x) {
    if (g.cursorX && x > 0.0f) g.sameLine(x, 0.0f);
    else SameLine();
}
void Space() {
    if (g.spacing) g.spacing();
}

void Text(const std::string& s) {
    if (g.wrapped) g.wrapped("%s", s.c_str());
    else g.text(s.c_str(), nullptr);
}
void Text(const std::string& s, const ImVec4& colour) {
    const Colour c(kColText, colour);
    Text(s);
}
void Quiet(const std::string& s) { Text(s, kQuiet); }

void Heading(const char* title) {
    Space();
    Space();
    if (!g.line || !g.pushColour) {
        g.separatorText(title);
        return;
    }
    Text(title, kGold);
    g.line();
}

std::string g_why;

void Tip(const std::string& tip) {
    if (!g.hovered || !g.hovered(kHoverDisabled)) return;
    const std::string s = g_why.empty() ? tip : tip.empty() ? g_why : tip + "\n" + g_why;
    if (s.empty()) return;
    const Colour ground(kColPopup, kTip);
    if (g.beginTooltip && g.pushWrap) {
        if (!g.beginTooltip()) return;
        g.pushWrap(24.0f * Em());
        g.text(s.c_str(), nullptr);
        g.popWrap();
        g.endTooltip();
    } else if (g.setTooltip) {
        g.setTooltip("%s", s.c_str());
    }
}

class Only {
public:
    Only(bool on, const std::string& why) : off_(!on), before_(g_why) {
        if (!off_) return;
        if (g_why.empty()) g_why = why;
        if (g.beginDisabled) g.beginDisabled(true);
    }
    ~Only() {
        if (off_ && g.beginDisabled) g.endDisabled();
        g_why = before_;
    }
    Only(const Only&) = delete;
    Only& operator=(const Only&) = delete;

private:
    bool off_;
    std::string before_;
};
bool Hidden() { return !g_why.empty() && !g.beginDisabled; }
std::string Needs(const char* box) { return std::format("Tick \"{}\" first.", box); }

float g_indent = 0.0f;

class Indent {
public:
    Indent() : w_(g.indent ? CheckIndent() : 0.0f) {
        if (g.indent) g.indent(w_);
        g_indent += w_;
    }
    ~Indent() {
        if (g.indent) g.unindent(w_);
        g_indent -= w_;
    }
    Indent(const Indent&) = delete;
    Indent& operator=(const Indent&) = delete;

private:
    float w_;
};

bool Button(const char* label, const std::string& tip) {
    if (Hidden()) return false;
    const bool hit = g.button(label, {});
    Tip(tip);
    return hit;
}

bool Same(float a, float b) { return std::abs(a - b) <= 1e-3f * std::max({std::abs(a), std::abs(b), 0.01f}); }

struct Scale {
    const char* format;
    float unit, lo, hi, step;
    const char* const* choices = nullptr;
};
constexpr Scale Percent(float whole, float lo, float hi) { return {"%.0f%%", whole / 100.0f, lo, hi, 1.0f}; }
constexpr Scale Cm(float hi) { return {"%.1f cm", 1.0f / 1.42875f, 0.0f, hi, 0.1f}; }
constexpr Scale Metres(float lo, float hi) { return {"%.0f m", 70.0f, lo, hi, 1.0f}; }
constexpr Scale NearMetres(float lo, float hi) { return {"%.1f m", 70.0f, lo, hi, 0.1f}; }
constexpr Scale Count(float lo, float hi) { return {"%.0f", 1.0f, lo, hi, 1.0f}; }
constexpr Scale Time(float lo, float hi) { return {nullptr, 1.0f, lo, hi, 5.0f}; }

std::string Shown(const Scale& s, float v) {
    if (s.choices) return s.choices[std::clamp(int(std::lround(v - s.lo)), 0, int(s.hi - s.lo))];
    if (s.format) {
        char text[32];
        std::snprintf(text, sizeof(text), s.format, v);
        return text;
    }
    const int t = std::max(0, int(std::lround(v)));
    if (t < 60) return std::format("{} s", t);
    return t % 60 ? std::format("{} min {} s", t / 60, t % 60) : std::format("{} min", t / 60);
}

bool g_vr = false;
struct Quality {
    const char* name;
    const char* strands;
    bool shine, extra;
    int slots;
    float npcs, npcsFull, npcRange, extraRange, extraPixels;
    int guideCount, physicsHz;
    float density;
    int shineInterval;
    int gpuCount;

    static auto AuthorFields(auto& c) {
        return std::tie(c.liveTangents, c.hairLayers, c.hairLengthSlots, c.npcMax, c.npcFullRate, c.npcDistance,
                        c.layerDistance, c.layerMinPixelsPlayer, c.guideCount, c.physicsHz, c.layerDensity, c.tangentInterval,
                        c.gpuHair, c.gpuFollowers, c.gpuSmooth, c.gpuTaper, c.gpuDensity, c.gpuStrandMaterial,
                        c.gpuCoarseness, c.gpuGrain, c.gpuReflections, c.gpuSheen, c.gpuHighlight, c.gpuLuster, c.gpuRimLight,
                        c.gpuNpcs, c.gpuAdaptive, c.shadeLight, c.wetShine, c.coatIntensity,
                        c.hang.waves, c.hang.lockSeparation, c.hang.layeredEnds, c.hang.flyaways);
    }

    [[nodiscard]] std::string About(const Config& c) const {
        if (c.gpuHair && !g_vr) {
            const auto detail = guideCount ? std::format("{} guides at up to {} Hz", guideCount, physicsHz) : "All strands simulated";
            return std::format("{}. Up to {} GPU strands per guide and {:.0f} NPCs.", detail, gpuCount, npcs);
        }
        return std::format("{} Up to {:.0f} NPCs have strand hair.", strands, npcs);
    }
    [[nodiscard]] bool In(const Config& c) const {
        return shine == c.liveTangents && extra == c.hairLayers && slots == c.hairLengthSlots && Same(npcs, c.npcMax) &&
               Same(npcsFull, c.npcFullRate) && Same(npcRange, c.npcDistance) && Same(extraRange, c.layerDistance) &&
               Same(extraPixels, c.layerMinPixelsPlayer) && guideCount == c.guideCount &&
               physicsHz == c.physicsHz && Same(density, c.layerDensity) && shineInterval == c.tangentInterval &&
               (!c.gpuHair || g_vr || gpuCount == c.gpuFollowers);
    }
    void Into(Config& c) const {
        c.liveTangents = shine;
        c.hairLayers = extra;
        c.hairLengthSlots = slots;
        c.npcMax = npcs;
        c.npcFullRate = npcsFull;
        c.npcDistance = npcRange;
        c.layerDistance = extraRange;
        c.layerMinPixelsPlayer = extraPixels;
        c.guideCount = guideCount;
        c.physicsHz = physicsHz;
        c.layerDensity = density;
        c.tangentInterval = shineInterval;
        c.gpuFollowers = gpuCount;
    }
};
constexpr Quality kQuality[] = {
    {"Low", "512 guides, up to 45 Hz. No extra strands. Shine every fourth pose.", true, false, 2, 3, 1, 600, 260, 1, 512, 45, 1.0f, 4, 2},
    {"Normal", "512 guides, up to 60 Hz. Half the extra strands. Shine every third pose.", true, true, 4, 6, 3, 1000, 260, 1, 512, 60, 0.5f, 3, 4},
    {"High", "All strands simulated. Full density from further away. Shine every pose.", true, true, 4, 8, 4, 1400, 400, 0.8f, 0, 0, 1.0f, 1, 8},
};

struct Swing {
    const char* name;
    const char* line;
    float tip, stiffness, damping, inertia, addedInertia, addedDamping;

    static auto AuthorFields(auto& c) {
        auto& p = c.p;
        auto& h = c.hang;
        return std::tie(p.motionPreview, p.turnSwing, p.freedomTip, p.stiffness, p.damping, p.inertia, p.freedomGamma,
                        p.fillFreedomScale, p.limitSoftness, p.bend, p.variation, p.cardFollow, p.keepWaves, p.weight,
                        p.clumping, p.lockVariation, p.lockSpeed, p.guides, p.guideBend, p.guideStiffness, p.guideDamping,
                        p.guideInertia, p.guideShape, p.guideWeight, p.impulseScale, p.messiness, p.flyaway, p.lockClumping,
                        c.hairLengthLively, h.inertia, h.damping, h.turnInertia, h.weight, h.stiffness, h.cohesion);
    }

    [[nodiscard]] std::string About(const Config&) const { return line; }
    void Into(Config& c) const {
        const auto& d = NormalConfig().p;
        const auto& h = NormalConfig().hang;
        auto& p = c.p;
        p.freedomTip = tip;
        p.stiffness = stiffness;
        p.damping = damping;
        p.inertia = inertia;
        p.freedomGamma = d.freedomGamma;
        p.fillFreedomScale = d.fillFreedomScale;
        p.limitSoftness = d.limitSoftness;
        p.bend = d.bend;
        p.variation = d.variation;
        p.cardFollow = d.cardFollow;
        p.keepWaves = d.keepWaves;
        p.weight = d.weight;
        p.clumping = d.clumping;
        p.lockVariation = d.lockVariation;
        p.lockSpeed = d.lockSpeed;
        p.guides = d.guides;
        p.guideBend = d.guideBend;
        p.guideStiffness = d.guideStiffness;
        p.guideDamping = d.guideDamping;
        p.guideInertia = d.guideInertia;
        p.guideShape = d.guideShape;
        p.guideWeight = d.guideWeight;
        c.hang.inertia = addedInertia;
        c.hang.damping = addedDamping;
        c.hang.turnInertia = h.turnInertia;
        c.hang.weight = h.weight;
        c.hang.stiffness = h.stiffness;
        c.hang.cohesion = h.cohesion;
    }
    [[nodiscard]] bool In(const Config& c) const {
        Config want = c;
        Into(want);
        const auto values = [](const Config& of) {
            const auto& p = of.p;
            const auto& h = of.hang;
            return std::to_array({p.freedomTip, p.stiffness, p.damping, p.inertia, p.freedomGamma, p.fillFreedomScale, p.limitSoftness,
                                  p.bend, p.variation, p.cardFollow, p.keepWaves, p.weight, p.clumping, p.lockVariation, p.lockSpeed,
                                  p.guideBend, p.guideStiffness, p.guideDamping, p.guideInertia, p.guideShape, p.guideWeight,
                                  h.inertia, h.damping, h.turnInertia, h.weight, h.stiffness, h.cohesion});
        };
        const auto x = values(c), y = values(want);
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!Same(x[i], y[i])) return false;
        return c.p.guides == want.p.guides;
    }
};
constexpr Swing kSwing[] = {
    {"A little", "Strands stay close to the hairstyle and stop swinging soon.", 1.2f, 45.0f, 6.5f, 0.22f, 0.45f, 4.5f},
    {"Normal", "Moderate swing and return.", 2.28f, 24.0f, 4.2f, 0.4f, 0.6f, 3.0f},
    {"A lot", "Strands swing further and for longer.", 3.6f, 18.0f, 3.4f, 0.5f, 0.7f, 2.3f},
};

const Config& Shipped() {
    static const Config d = DefaultConfig();
    return d;
}

constexpr const char* kAuthorTip = "Saruzoru's settings";

template <class T, std::size_t N>
int Chosen(const T (&sets)[N], const Config& c) {
    const auto actual = T::AuthorFields(c), author = T::AuthorFields(Shipped());
    const bool isAuthor = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return (Same(float(std::get<I>(actual)), float(std::get<I>(author))) && ...);
    }(std::make_index_sequence<std::tuple_size_v<decltype(actual)>>{});
    if (isAuthor) return int(N);
    for (std::size_t i = 0; i < N; ++i)
        if (sets[i].In(c)) return int(i);
    return -1;
}

std::mutex g_file;
std::mutex g_lock;
Config g_edit;
Config g_saved;
std::optional<Config> g_undo;
bool g_take = false;
bool g_dirty = false;
bool g_failed = false;
Clock::time_point g_saveAt{};
std::string g_answer;
LiveStats g_stats;
std::vector<NpcChoice> g_npcChoices;
std::unordered_map<RE::FormID, std::string> g_npcLabels;
std::atomic<std::int64_t> g_npcPageMs{0};

std::atomic<std::int64_t> g_seenMs{0};
std::atomic<bool> g_frozen{false};
bool g_cloaks = false, g_raceMenu = false;
std::string g_version;

std::int64_t NowMs() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }

enum class Game { kNoSave, kPaused, kFrozen, kRuns };
Game State() {
    const auto seen = g_seenMs.load(std::memory_order_relaxed);
    if (seen == 0) return Game::kNoSave;
    if (NowMs() - seen > 500) return Game::kPaused;
    return g_frozen.load(std::memory_order_relaxed) ? Game::kFrozen : Game::kRuns;
}

void Save() {
    std::lock_guard file(g_file);
    Config now, last;
    {
        std::lock_guard lock(g_lock);
        if (!g_dirty) return;
        now = g_edit;
        last = g_saved;
        g_dirty = false;
    }
    const bool ok = SaveConfig(now, last);
    std::lock_guard lock(g_lock);
    g_failed = !ok;
    if (ok) g_saved = std::move(now);
    else g_dirty = true;
}

void ReadAgain() {
    Save();
    std::lock_guard file(g_file);
    Config fresh;
    const bool ok = LoadConfig(fresh);
    std::lock_guard lock(g_lock);
    g_answer = ok ? "HairStrands.ini was read again." : "HairStrands.ini could not be read.";
    if (!ok) return;
    g_edit = fresh;
    g_saved = std::move(fresh);
    g_undo.reset();
    g_take = true;
    g_dirty = g_failed = false;
}

constexpr const char* kOff = "Hair Strands is off.";
constexpr const char* kNoLength = "Set Length above 0% first (page Hair).";

struct Page {
    Config& c;
    hs::Params& p;
    bool changed = false;
    bool keepUndo = false;
    bool save = false;
    bool readAgain = false;

    static std::string Visible(const std::string& label) { return label.substr(0, label.find("##")); }

    struct Place { float x, width; };

    static Place Label(const std::string& label, bool own) {
        const float x0 = CursorX(), avail = Avail();
        const float column = std::min(0.38f * (avail + g_indent), 14.0f * Em()) - g_indent;
        const bool beside = g.cursorX && TextWidth(label) + 0.5f * Em() <= column;
        if (beside && g.alignText) g.alignText();
        {
            const Colour colour(kColText, kChanged, own);
            g.text(Visible(label).c_str(), nullptr);
        }
        if (beside) SameLineAt(x0 + column);
        const float reset = TextWidth("Reset") + 1.1f * Em();
        return {beside ? x0 + column : x0, std::clamp(avail - (beside ? column : 0.0f) - reset, 4.0f * Em(), 16.0f * Em())};
    }
    static bool Reset(const std::string& label, const Place& control, const std::string& def) {
        SameLineAt(control.x > 0.0f ? control.x + control.width + 0.3f * Em() : 0.0f);
        const std::string id = "Reset##" + label;
        const bool hit = g.smallButton ? g.smallButton(id.c_str()) : g.button(id.c_str(), {});
        Tip("Default: " + def);
        return hit;
    }

    bool Slide(const char* label, float& value, float def, const Scale& s, const char* tip, bool alwaysReset = false) {
        if (Hidden()) return false;
        const bool own = !Same(value, def);
        const Place at = Label(label, own);
        float v = value / s.unit;
        const std::string format = s.format ? s.format : Shown(s, v);
        if (g.itemWidth) g.itemWidth(at.width);
        bool hit;
        {
            const Colour a(kColSliderGrab, kGrab), b(kColSliderGrabActive, kGrabActive);
            const std::string id = "##" + std::string(label);
            hit = g.slider(id.c_str(), &v, s.lo, s.hi, format.c_str(), kSliderClamp | (s.format ? 0 : kSliderNoInput));
        }
        if (hit) value = std::clamp(s.lo + std::round((v - s.lo) / s.step) * s.step, s.lo, s.hi) * s.unit;
        Tip(tip);
        if ((own || alwaysReset) && Reset(label, at, Shown(s, def / s.unit))) {
            value = def;
            hit = true;
        }
        changed |= hit;
        return hit;
    }

    template <std::size_t N>
    void Steps(const char* label, int& value, int def, const int (&keys)[N], const char* const (&names)[N], const char* tip) {
        const auto position = [&](int n) {
            for (std::size_t i = 0; i < N; ++i)
                if (keys[i] == n) return float(i + 1);
            return float(N);
        };
        float slot = position(value);
        if (Slide(label, slot, position(def), {nullptr, 1.0f, 1.0f, float(N), 1.0f, names}, tip))
            value = keys[int(slot) - 1];
    }

    bool Check(const char* label, bool& value, bool def, const std::string& tip) {
        if (Hidden()) return false;
        bool hit;
        {
            const Colour colour(kColText, kChanged, value != def);
            hit = g.checkbox(label, &value);
        }
        Tip(tip);
        changed |= hit;
        return hit;
    }

    static int Segments(const char* id, std::span<const char* const> names, int chosen, float width,
                        const std::string* tips = nullptr) {
        const float x0 = CursorX(), gap = 0.25f * Em();
        float used = 0.0f;
        int hit = -1, i = 0;
        for (const char* name : names) {
            const bool on = i == chosen;
            const float w = ButtonWidth(name);
            if (i > 0) {
                if (used + gap + w <= width) {
                    SameLine(0.25f);
                    used += gap;
                } else {
                    used = 0.0f;
                    if (g.cursorX && g.setCursorX) g.setCursorX(x0);
                }
            }
            used += w;
            const std::string label = std::format("{}{}##{}{}", on && !g.pushColour ? "> " : "", name, id, i);
            const Colour a(kColButton, kGold, on), b(kColButtonHovered, kGoldBright, on), d(kColButtonActive, kGoldBright, on),
                t(kColText, kDark, on);
            if (g.button(label.c_str(), {g.pushColour ? w : 0.0f, 0.0f})) hit = i;
            if (tips) Tip(tips[i]);
            ++i;
        }
        return hit;
    }
    int Choose(const char* label, std::initializer_list<const char*> names, int chosen, int def, const char* tip) {
        if (Hidden()) return -1;
        const bool own = chosen != def;
        const Place at = Label(label, own);
        if (g.beginGroup) g.beginGroup();
        int hit = Segments(label, names, chosen, at.width);
        if (g.beginGroup) g.endGroup();
        Tip(tip);
        if (own && Reset(label, at, *(names.begin() + def))) hit = def;
        changed |= hit >= 0;
        return hit;
    }

    template <class T, std::size_t N>
    void ChooseSet(const char* id, const T (&sets)[N], const char* mix) {
        int now = Chosen(sets, c);
        std::array<const char*, N + 1> names;
        std::array<std::string, N + 1> about;
        for (std::size_t i = 0; i < N; ++i) {
            names[i] = sets[i].name;
            about[i] = sets[i].About(c);
        }
        names[N] = "Author";
        about[N] = kAuthorTip;
        if (!Hidden())
            if (const int hit = Segments(id, names, now, Avail(), about.data()); hit >= 0) {
                if (hit == int(N)) T::AuthorFields(c) = T::AuthorFields(Shipped());
                else sets[hit].Into(c);
                now = hit;
                changed = true;
            }
        Quiet(now < 0 ? mix : about[now]);
    }

    static std::string Names(const std::string& list) {
        std::string s;
        for (std::size_t at = 0; at < list.size();) {
            const std::size_t end = std::min(list.find("), ", at), list.size() - 1);
            const std::size_t open = list.rfind(" (", end);
            s += (s.empty() ? "" : ", ") + list.substr(at, (open != std::string::npos && open >= at ? open : end + 1) - at);
            at = end + 3;
        }
        return s;
    }

    static bool Fold(const char* label) {
        Space();
        return g.collapsing(label, 0);
    }

    enum class Top { kFirst, kPlain, kMotion };
    void Status(Top top) {
        if (g_failed) {
            Text("HairStrands.ini could not be written. Your changes last until you close the game.", kWarn);
            save = Button("Try again", "Writes the settings file again.");
            return;
        }
        if (!c.enabled && top != Top::kFirst) {
            Text(kOff, kWarn);
            Check("Hair Strands on", c.enabled, true, "");
            return;
        }
        const Game game = State();
        if (game == Game::kNoSave) Quiet("No save is loaded. Changes show on your character once you load one.");
        else if (game == Game::kPaused) Quiet("The game is paused. Changes show when it goes on.");
        else if (game == Game::kFrozen && top == Top::kMotion)
            Quiet("Time stands still while this menu is open. To see hair move, switch off Freeze Time: top left, Options, Open Settings.");
        else if (c.enabled && g_stats.hairs == 0)
            Quiet("Your character has no strand hair now. This hairstyle may have none, or a closed helmet or a hood hides it.");
        else if (top == Top::kFirst) Quiet("Changes are saved automatically.");
    }

    [[nodiscard]] bool Longer() const { return c.hairLength && length::For(kPlayer) > 0.0f; }
    static bool HasRaceMenu() { return g_raceMenu || length::RaceMenuSliderSeen(); }

    void Character(const char* label, length::Kind kind, float def, const char* tip, RE::FormID actor = kPlayer) {
        const bool before = changed;
        float v = actor == kPlayer ? length::For(kPlayer, kind) : length::OwnOr(actor, kind, 0.0f);
        const std::string row = actor == kPlayer ? std::string(label) : std::format("{}##{:08X}", label, actor);
        if (Slide(row.c_str(), v, def, Percent(1.0f, 0, 100), tip)) length::Set(actor, kind, v);
        changed = before;
    }

    void Hair() {
        const Config& d = Shipped();
        Status(Top::kFirst);
        Space();
        Check("Hair Strands on", c.enabled, true, "Off: hair moves as it does without this mod, and added length is hidden.");
        {
            const Only on(c.enabled, kOff);

            Heading("Quality");
            ChooseSet("quality", kQuality, "Custom settings. Adjust them under Your hair and NPCs and speed.");

            Heading("Your character");
            if (!c.hairLength) {
                Text("Added length is switched off (bHairLength=0 in HairStrands.ini).", kWarn);
                if (Button("Switch it on", "")) c.hairLength = changed = true;
            }
            {
                const Only loaded(State() != Game::kNoSave, "Load a save first.");
                {
                    const Only added(c.hairLength, "Added length is switched off.");
                    Character("Length", length::Kind::kLength, c.hairLengthDefault,
                              "Loose hair gets longer. At 100% it ends just above the buttocks. Tied parts and stubble keep their length.");
                }
                {
                    const bool split = c.splitEnds;
                    const Only ends(split || (c.hairLength && Longer()), Config::kSplitEndsReady ? "Set Length above 0% or turn Split ends on first." : "Set Length above 0% first.");
                    Character("Uneven ends", length::Kind::kVariation, c.hairLengthVariationDefault,
                              split ? "Added strands and split ends end at different heights." : "Added strands end at different heights.");
                    Character("Thin ends", length::Kind::kTaper, c.hairLengthTaperDefault,
                              split ? "Added strands and split ends get thinner towards their ends."
                                    : "Added strands get thinner towards their ends.");
                }
                Character("Curl", length::Kind::kCurl, c.hairCurlDefault, "Strongest at the tips.");
                Character("Grease", length::Kind::kGrease, c.hairGreaseDefault, "Darker, shinier hair that sticks together and lies flat.");
                const std::string hair = length::CurrentHair();
                if (Longer() && g_stats.hairs > 0 && !hair.empty()) {
                    bool grows = !HairLengthOffHas(c.hairLengthOff, hair);
                    if (Check("This hairstyle gets longer", grows, true,
                              std::format("Off: this one ({}) keeps its own length. Your other hairstyles still get longer.", hair)))
                        HairLengthOffSet(c.hairLengthOff, hair, !grows);
                }
            }
            Quiet(HasRaceMenu() ? "These sliders are part of your save game. RaceMenu has them too, on its Hair tab."
                                : "These sliders are part of your save game.");

            Heading("Added length");
            Quiet("These settings apply to all characters with added length. 100% keeps the original shape.");
            {
                const Only onLength(c.hairLength, "Turn added length on first.");
                Slide("Waviness", c.hang.waves, d.hang.waves, Percent(1.f, 0, 150),
                      "Broad bends below the shoulders. Curl still controls tighter turns.");
                Slide("Lock separation", c.hang.lockSeparation, d.hang.lockSeparation, Percent(1.f, 0, 150),
                      "Leave gaps between groups of loose strands as they fall over the shoulders.");
                Slide("Layered ends", c.hang.layeredEnds, d.hang.layeredEnds, Percent(1.f, 0, 150),
                      "Stagger whole locks at the ends. Uneven ends changes individual strands.");
                Slide("Length flyaways", c.hang.flyaways, d.hang.flyaways, Percent(1.f, 0, 150),
                      "How far loose strands stray from the added length. Set Loose strands above zero under Movement.");
            }
            YourHair(d);

            if (Config::kSplitEndsReady) {
                Heading("Near the camera");
                Check("Split ends", c.splitEnds, d.splitEnds, "The lower part of a strand opens into thinner ones. Your own hair only.");
                {
                    const Indent in;
                    const Only split(c.splitEnds, "Turn Split ends on first.");
                    float n = float(c.splitParts);
                    if (Slide("Parts", n, float(d.splitParts), {"%.0f", 1.0f, 0.0f, 2.0f, 4.0f}, "Parts of a strand. More parts cost more time."))
                        c.splitParts = std::clamp(int(std::lround(n)), 2, 4);
                    Slide("Split ends distance", c.splitDistance, d.splitDistance, NearMetres(0.5f, 10),
                          "Distance from the camera. In RaceMenu strands are split at any distance.");
                    Slide("Strands that split", c.splitShare, d.splitShare, Percent(1.0f, 0, 100), "Fewer is faster.");
                    Check("Fewer when slow", c.splitAuto, d.splitAuto, "Fewer strands split while the hair's calculation does not finish in time.");
                }
            }

            if (HasRaceMenu()) {
                Heading("RaceMenu");
                Check("Show these sliders in RaceMenu", c.raceMenuRows, true, "From the next time you open RaceMenu.");
                Check("Hair moves while RaceMenu is open", c.raceMenuHair, true, "");
            }
        }

        Space();
        Space();
        if (g.line) g.line();
        Space();
        if (Button("Back to defaults", "Resets menu settings. Your character's sliders and the NPC hair list stay.")) {
            Config all = Shipped();
            all.boneMobility = c.boneMobility;
            all.boneBend = c.boneBend;
            all.hairLengthOff = c.hairLengthOff;
            all.hairLengthDefault = c.hairLengthDefault;
            all.hairLengthVariationDefault = c.hairLengthVariationDefault;
            all.hairLengthTaperDefault = c.hairLengthTaperDefault;
            all.hairCurlDefault = c.hairCurlDefault;
            all.hairGreaseDefault = c.hairGreaseDefault;
            all.debugLog = c.debugLog;
            all.logEverySeconds = c.logEverySeconds;
            all.hairReportKey = c.hairReportKey;
            all.headSdfDump = c.headSdfDump;
            all.helmetDump = c.helmetDump;
            all.p.fixedStep = c.p.fixedStep;
            g_undo = c;
            c = std::move(all);
            changed = keepUndo = true;
        }
        if (g_undo && !keepUndo) {
            SameLine();
            if (Button("Undo", "Brings back your settings from before Back to defaults.")) {
                c = std::move(*g_undo);
                g_undo.reset();
                changed = true;
            }
        }
    }

    void Movement() {
        Status(Top::kMotion);
        const Only on(c.enabled, kOff);
        const Config& d = Shipped();
        const auto& scale = NormalConfig().p;

        Heading("How much hair moves");
        Check("Motion preview", p.motionPreview, d.p.motionPreview, "Reduce ripples while keeping the return swing. Switch off for the previous movement.");
        {
            const Only preview(p.motionPreview && p.guides, "Requires Motion preview and guides.");
            Slide("Turn swing", p.turnSwing, d.p.turnSwing, Percent(1.f, 0, 125),
                  "How far loose hair can swing when you turn or change speed. At 0% it keeps the previous bend limit.");
        }
        ChooseSet("swing", kSwing, "Your own mix, from the sliders below.");
        {
            const Only longer(Longer(), kNoLength);
            Check("Livelier added length", c.hairLengthLively, d.hairLengthLively, "Swings further and longer. Costs more CPU time.");
        }

        if (Fold("Fine tuning##movement")) {
            Slide("How far strands can move", p.freedomTip, d.p.freedomTip, Cm(15),
                  "The most the tip of a strand can move away from the hairstyle.");
            Slide("Trails behind", p.inertia, d.p.inertia, Percent(scale.inertia, 0, 150), "When you start, stop or turn.");
            Slide("Springs back", p.stiffness, d.p.stiffness, Percent(scale.stiffness, 25, 300),
                  "Higher: strands go back to the hairstyle with more force.");
            Slide("Stops sooner", p.damping, d.p.damping, Percent(scale.damping, 25, 300), "Higher: less swinging back and forth.");
            Slide("Weight", p.weight, d.p.weight, Percent(scale.weight, 0, 200),
                  "Higher: hair hangs down more when you bend over or lie down.");
            Slide("Hits and shouts", p.impulseScale, d.p.impulseScale, Percent(d.p.impulseScale, 0, 300),
                  "How far hits, shouts and spells throw your hair.");
            Quiet("100% matches Normal. Reset restores Author.");
        }
        if (Fold("Messy and loose strands")) {
            Slide("Messy hair", p.messiness, d.p.messiness, Percent(1.0f, 0, 100), "How far strands lean away from their place.");
            Slide("Loose strands", p.flyaway, d.p.flyaway, Percent(1.0f, 0, 50), "How many strands stand away from the rest, including GPU flyaways.");
            Slide("Moves in locks", p.lockClumping, d.p.lockClumping, Percent(1.0f, 0, 100), "Higher: neighbouring strands move together.");
        }
        if (Fold("Added length")) {
            if (!Longer()) Quiet(kNoLength);
            const Only longer(Longer(), kNoLength);
            auto& h = c.hang;
            const auto& e = d.hang;
            const auto& added = NormalConfig().hang;
            Slide("Trails behind##added", h.inertia, e.inertia, Percent(added.inertia, 0, 150), "When you start or stop.");
            Slide("Stops sooner##added", h.damping, e.damping, Percent(added.damping, 25, 250), "Higher: less swinging back and forth.");
            Slide("Weight##added", h.weight, e.weight, Percent(e.weight, 20, 200), "Higher: hair falls back down faster.");
            Slide("Stiffness##added", h.stiffness, e.stiffness, Percent(e.stiffness, 0, 500), "Higher: hair bends less.");
            Slide("Stays together##added", h.cohesion, e.cohesion, Percent(e.cohesion, 0, 300), "Lower: strands spread out more.");
            Quiet("100% matches Normal. Reset restores Author.");
        }
    }

    void Weather() {
        Status(Top::kMotion);
        const Only on(c.enabled, kOff);
        const Config& d = Shipped();

        Heading("Wind");

        if (float wind = p.windResponse / d.p.windResponse;
            Slide("Wind strength", wind, 1.0f, Percent(1.0f, 0, 500), "All Hair Strands wind, including wind from moving. At 0% hair still swings with your head. Above 200% it is a blow dryer.")) {
            p.windResponse = wind * d.p.windResponse;
            c.hang.wind = wind * d.hang.wind;
        }
        Slide("Strands shake on their own", p.windOwn, d.p.windOwn, Percent(1.0f, 0, 100),
              "Lower: wind moves neighbouring strands together. Higher: each strand shakes by itself, and faster.");
        Slide("Wind from moving", p.moveWind, d.p.moveWind, Percent(d.p.moveWind, 0, 200), "Air from running, riding or flying. At 0% only weather and indoor wind remain.");
        Slide("Wind indoors", c.indoorBreeze, d.indoorBreeze, Percent(1.0f, 0, 100), "100% is a strong wind, as outside.");

        Heading("Wet hair");
        Check("Hair gets wet", c.wetnessOn, true, "In rain, in snow and in water.");
        {
            const Only wet(c.wetnessOn, Needs("Hair gets wet"));
            Slide("Soaked after", c.rainSoakTime, d.rainSoakTime, Time(5, 600),
                  "In steady rain. Snow takes longer, water about 2 seconds.");

            if (Slide("Dry after", c.dryTime, d.dryTime, Time(10, 900), "Faster near a fire, and when you wait, sleep or travel.") &&
                c.dryGameHours > 0.0f)
                c.dryGameHours = c.dryTime / 180.0f;
            Check("Wet hair looks wet", c.wetLook, true, "Darker and shinier.");
            {
                const Indent in;
                const Only look(c.wetLook, Needs("Wet hair looks wet"));
                if (float s = c.wetDeepen / d.wetDeepen; Slide("How dark", s, 1.0f, Percent(1.0f, 0, 150), "")) {
                    c.wetDeepen = s * d.wetDeepen;
                    c.wetDarken = s * d.wetDarken;
                    c.wetDarkenVanilla = s * d.wetDarkenVanilla;
                    c.coatSky = s * d.coatSky;
                }
                if (Slide("How shiny", c.wetShine, d.wetShine, Percent(NormalConfig().wetShine, 0, 200), "")) {
                    c.coatIntensity = c.wetShine * (NormalConfig().coatIntensity / NormalConfig().wetShine);
                }
            }
            Check("Water drips from wet hair", c.drips, true, "");
            {
                const Indent in;
                const Only drops(c.drips, Needs("Water drips from wet hair"));
                Slide("Drops per second", c.dripRate, d.dripRate, Count(1, 30), "From soaked hair. They get fewer as it dries.");
            }
        }

        if (Fold("Fine tuning##wet")) {
            {
                const Only wet(c.wetnessOn, Needs("Hair gets wet"));
                Slide("Wet hair sticks to skin", p.wetStick, d.p.wetStick, Percent(d.p.wetStick, 0, 110), "And to armour.");
                if (float s = p.wetFlatten / d.p.wetFlatten;
                    Slide("Wet hair lies flat", s, 1.0f, Percent(1.0f, 0, 130), "On the head, and straight down below it.")) {
                    p.wetFlatten = s * d.p.wetFlatten;
                    p.wetHang = s * d.p.wetHang;
                }
            }
            Slide("Hair floats under water", p.buoyancy, d.p.buoyancy, Percent(d.p.buoyancy, 0, 200), "0%: it sinks.");
            Quiet("100% is the default.");
        }
    }

    void Gear() {
        Status(Top::kPlain);
        const Only on(c.enabled, kOff);
        const Config& d = Shipped();

        Heading("Helmets and hoods");
        constexpr const char* kHelmets = "Hair shows under open helmets";
        Check(kHelmets, c.helmetHair, true, "It is fitted inside them. Closed helmets hide it.");
        {
            const Only helmets(c.helmetHair, Needs(kHelmets));
            {
                const Indent in;
                Check("On NPCs too", c.helmetHairNPCs, true, "");
            }
            if (const int hit = Choose("Under hoods", {"Hidden", "Bangs only", "All of it"}, c.helmetHoodMode, d.helmetHoodMode,
                                       "All of it: hair is fitted into the hood. Long hair and buns can stick out.");
                hit >= 0)
                c.helmetHoodMode = hit;
            if (const int hit = Choose("Strands that bend", {"Straight pieces", "Curves", "Fine curves"}, c.p.helmetSmooth, d.p.helmetSmooth,
                                       "Hair bending out from under a helmet. Fine curves: more points, on your hair only.");
                hit >= 0)
                c.p.helmetSmooth = hit;
            if (c.p.helmetSmooth == 2) {
                const Indent in;
                float n = float(c.fineStrands);
                if (Slide("Strands with fine curves", n, float(d.fineStrands), {"%.0f", 1.0f, 0.0f, 1365.0f, 5.0f}, "Fewer is faster. The most bent ones come first."))
                    c.fineStrands = int(std::lround(n));
            }
            Slide("Gap to the helmet", c.helmetMargin, d.helmetMargin, Cm(4), "Raise it if hair goes through helmets.");
        }

        Heading("Body and clothes");
        constexpr const char* kBody = "Hair rests on your body";
        constexpr const char* kClothes = "Added length rests on clothes";
        Check(kBody, c.collisionsOn, true, "Off: hair goes through your head, shoulders, back and arms.");
        {
            const Only body(c.collisionsOn, Needs(kBody));
            {
                const Indent in;
                Check("Weapons and shields push it aside", c.gearColliders, true, "The ones you carry.");
                Check("Beds, floors and walls push it aside", c.worldColliders, false,
                      "Costs speed. Hair can bend around small things near your head.");
            }
            {
                const Only longer(Longer(), kNoLength);
                Check(kClothes, c.bodyShell, true, "On armour too. Off: only on your body.");
                const Indent in;
                const Only clothes(c.bodyShell, Needs(kClothes));
                Check("Keeps out of shoulder pads", c.shoulderPads, true, "Pads with spikes or raised edges.");
                const Only cloaks(g_cloaks, "Needs Dynamic Cloaks.");
                Check("Rests on moving capes", c.capeCollision, true, "Capes that Dynamic Cloaks moves.");
            }
            if (!Longer()) Quiet("Added length: set Length above 0% on the page Hair.");
            else if (!g_cloaks) Quiet("Moving capes need Dynamic Cloaks.");
        }

        if (Fold("Fine tuning##gear")) {
            {
                const Only body(c.collisionsOn, Needs(kBody));
                Slide("Room for heavy armour", c.armourPadding, d.armourPadding, Cm(5.7f),
                      "Raise it if hair goes through armour. Light armour gets 60% of it, clothes 25%.");
                const Only longer(Longer(), kNoLength);
                const Only clothes(c.bodyShell, Needs(kClothes));
                Slide("Gap under added length", c.bodyShellMargin, d.bodyShellMargin, Cm(4),
                      "Raise it if added length goes through clothes.");
            }
            const Only head(p.headSDF, "Needs bHeadSDF=1 in HairStrands.ini.");
            Check("Hide strands that cross pointed ears", p.earRule, true, "On vanilla heads.");
        }
    }

    void Others() {
        Status(Top::kPlain);
        const Only on(c.enabled, kOff);
        const Config& d = Shipped();
        Quiet("Quality presets on the Hair page set NPC limits. Adjust them here.");

        Heading("NPCs");
        Quiet("Use NPC hair to find characters, try hairstyles and save individual settings.");
        Check("Serana's Dawnguard braids", c.seranaHair, d.seranaHair,
              "Keep her current face and give her the original braids. Works with NPC strands off. Turn off to keep her usual hair.");
        constexpr const char* kNpcs = "Strand hair on NPCs";
        Check(kNpcs, c.npcs, true, "If there is a strand version of their hairstyle.");
        Check("Followers only", c.npcFollowersOnly, d.npcFollowersOnly,
              "Only current followers can use Hair Strands. This includes saved hairstyles, Serana and NPC Hair files.");
        if (c.npcFollowersOnly) Quiet("Everyone else keeps their usual hair. Saved styles stay in your save.");
        {
            const Only npcs(c.npcs, Needs(kNpcs));
            Slide("How many at once", c.npcMax, d.npcMax, Count(1, 16), "The nearest ones. The one you talk to comes first.");
            Slide("How far away", c.npcDistance, d.npcDistance, Metres(3, 60), "The one you talk to: up to twice as far.");
            Slide("In full detail", c.npcFullRate, d.npcFullRate, Count(0, 16),
                  "On this many of them every strand moves by itself. On the others neighbouring strands move together.");
        }
        if (c.enabled && State() != Game::kNoSave)
            Quiet(g_stats.npcList.empty() ? "Nobody near you has strand hair now." : "Now: " + Names(g_stats.npcList));

    }

    void YourHair(const Config& d) {
        Heading("Your hair");
        {
            const Only asynchronous(c.async, "Turn on Use other CPU cores first.");
            Steps("Physics guides", c.guideCount, d.guideCount, {256, 512, 1024, 0}, {"256", "512", "1024", "All"},
                  "Experimental. Other strands follow nearby guides. Choose All to simulate each strand.");
            const Only adaptive(c.p.fixedStep > 0.0f, "Requires adaptive physics.");
            Steps("Physics rate", c.physicsHz, d.physicsHz, {30, 45, 60, 90, 0}, {"30 Hz", "45 Hz", "60 Hz", "90 Hz", "Auto"},
                  "Experimental. Lower rates add some delay. Game FPS is independent. Added length, headgear and shaped hair can use Auto.");
        }
        if (g_vr) {
            Quiet("Skyrim VR uses Classic. GPU hair is experimental and available on SE and AE only.");
        } else {
            if (const int hit = Choose("Hair renderer", {"Classic", "GPU"}, c.gpuHair, d.gpuHair,
                                       "GPU draws extra strands that follow the simulated hair. Switching keeps your Classic settings.");
                hit >= 0)
                c.gpuHair = hit == 1;
            Quiet("GPU hair is experimental (SE/AE only). Hair uses Classic if GPU rendering is unavailable.");
            if (c.gpuHair) {
                const Indent in;
                Quiet("Added length, fitted helmets and wet hair use the same renderer.");
                const auto index = [](int n) {
                    const auto& counts = Config::kGpuFollowerCounts;
                    return int(std::find(std::begin(counts), std::end(counts), n) - std::begin(counts));
                };
                if (const int hit = Choose("Extra strands", {"2", "4", "8", "12"}, index(c.gpuFollowers), index(d.gpuFollowers),
                                           "Per simulated strand. More strands cost more GPU time.");
                    hit >= 0)
                    c.gpuFollowers = Config::kGpuFollowerCounts[hit];
                Check("Smooth curves", c.gpuSmooth, d.gpuSmooth, "Round the bends between points on a strand.");
                Check("Thinner tips", c.gpuTaper, d.gpuTaper, "Narrow each strand towards the tip.");
                Check("Shade dense hair", c.gpuDensity, d.gpuDensity, "Darken areas where strands bunch together as the hair moves.");
                Check("Strand texture", c.gpuStrandMaterial, d.gpuStrandMaterial,
                      "Use strand lighting with grain from the original hair. Turn off to use the original material.");
                {
                    const Only maps(c.gpuStrandMaterial, "Turn Strand texture on first.");
                    Slide("Classic grain", c.gpuGrain, d.gpuGrain, Percent(1.f, 0, 150),
                          "Light and dark streaks from the hairstyle's own texture. Set to 0% to keep only its average color.");
                }
                Slide("Coarseness", c.gpuCoarseness, d.gpuCoarseness, Percent(1.f, 0, 100),
                      "Lower for smoother hair. Raise it for more texture and softer reflections within each lock.");
                Check("GPU reflections", c.gpuReflections, d.gpuReflections,
                      "Switch off the four extra reflections without changing the sliders. The original lighting and wet hair effects stay on.");
                {
                    const Only light(c.gpuReflections, "Turn GPU reflections on first.");
                    const Indent sub;
                    constexpr auto strength = Percent(1.f, 0, 200);
                    Slide("Sheen", c.gpuSheen, d.gpuSheen, strength, "Broad, soft reflection across a lock of hair.");
                    Slide("Anisotropic highlight", c.gpuHighlight, d.gpuHighlight, strength,
                          "Narrow band of light that follows the curve of the strands.");
                    Slide("Luster", c.gpuLuster, d.gpuLuster, strength, "Smooth reflection along the length of the hair.");
                    Slide("Rim light", c.gpuRimLight, d.gpuRimLight, strength,
                          "Light along the edges of hair lit from behind or the side.");
                }
                Check("Nearby NPCs too", c.gpuNpcs, d.gpuNpcs, "Use the same strand texture and lighting on up to three nearby NPCs with strand hair. NPC filters still apply.");
                Check("Fewer strands at a distance", c.gpuAdaptive, d.gpuAdaptive, "Draw fewer extra strands as the camera moves away.");
            }
        }
        const char* kExtra = c.gpuHair && !g_vr ? "Classic extra strands up close" : "Extra strands up close";
        Check(kExtra, c.hairLayers, true,
              "About three times as many strands at 100% density up close, also on longer hair. Hidden in first person or under headgear. "
              "Some hairstyles have none.");
        {
            const Indent in;
            const Only extra(c.hairLayers, Needs(kExtra));
            Slide("Extra strand density", c.layerDensity, d.layerDensity, Percent(1.0f, 0, 100),
                  "Experimental. 0% hides the extra strands. RaceMenu previews 100% while extras are on.");
            Slide("Up to", c.layerDistance, d.layerDistance, NearMetres(0.5f, 10), "Distance from the camera.");
        }
        {
            const Only vanilla(!render::CommunityShadersLoaded(), "Only without Community Shaders.");
            Slide("Lighter hair shadows", c.shadeLight, d.shadeLight, Percent(1.0f, 0, 200), "0: as dark as the game makes them.");
        }
        constexpr const char* kShine = "Shine moves with the strands";
        Check(kShine, c.liveTangents, true, "Off: it stays in place, which saves some CPU time.");
        {
            const Indent in;
            const Only shine(c.liveTangents, Needs(kShine));
            Steps("Shine updates", c.tangentInterval, d.tangentInterval, {1, 2, 3, 4},
                  {"Every pose", "Every 2nd pose", "Every 3rd pose", "Every 4th pose"},
                  "Experimental. Fast turns can update shine sooner.");
        }
        {
            const Only longer(Longer(), kNoLength);
            if (const int hit = Choose("Strands of added length", {"640", "1280", "1920", "2560"}, c.hairLengthSlots - 1,
                                       d.hairLengthSlots - 1, "At most. Some hairstyles use fewer.");
                hit >= 0)
                c.hairLengthSlots = hit + 1;
        }
        if (!Longer()) Quiet("Added length: set Length above 0% on the page Hair.");
    }

    static std::string NpcLabel(RE::FormID id) {
        if (const auto it = g_npcLabels.find(id); it != g_npcLabels.end()) return it->second;
        return std::format("NPC {:08X}", id);
    }
    static RE::FormID NearbyBase(RE::FormID ref) {
        for (const auto& n:g_npcChoices) if (n.id==ref) return n.base;
        return 0;
    }

    static void SearchBox(const char* id, SearchResults& results) {
        if (!g.inputText) { Quiet("Search requires a newer version of SKSE Menu Framework."); return; }
        if (g.itemWidth) g.itemWidth(std::max(5.f*Em(), Avail()-ButtonWidth("Clear")-Em()));
        if (g.inputText(id,results.query.data(),results.query.size(),0,nullptr,nullptr)) results.refresh=true;
        SameLine();
        if (Button(std::format("Clear{}",id).c_str(),"Clear this search.")) results.reset();
    }
    static void Pages(SearchResults& q, int limit) {
        const int count=int(q.ids.size());
        q.first=std::clamp(q.first,0,std::max(0,count-1));
        if (!count) { Quiet("No matches."); return; }
        if (count<=limit) { Quiet(std::format("{} result{}",count,count==1?"":"s")); return; }
        {
            const Only prev(q.first>0,"First page.");
            if (Button("Previous##results","")) q.first=std::max(0,q.first-limit);
        }
        SameLine();
        {
            const Only next(q.first+limit<count,"Last page.");
            if (Button("Next##results","")) q.first=std::min(count-1,q.first+limit);
        }
        SameLine();
        Quiet(std::format("{}-{} of {}",q.first+1,std::min(count,q.first+limit),count));
    }
    static std::string Identity(const catalog::Person& npc) {
        return std::format("{}   {}   {:08X}   {}",npc.name,npc.raceName,npc.id,npc.file);
    }
    static bool NpcRow(const catalog::Person& p) {
        if (Button(std::format("Edit##npc{:08X}",p.id).c_str(),"Open a draft. Nothing changes until you save.")) {
            g_editor.begin(p.id);
            return true;
        }
        SameLine();
        const auto saved=length::BaseStyle(p.id);
        Text(Identity(p)+(saved ? (saved->disabled ? "   (off)" : "   (saved)") : "")+
             (saved && !p.unique ? "   all copies" : ""));
        return false;
    }

    void StylePicker(const catalog::Index& db, const catalog::Person& p) {
        auto& e=g_editor;
        auto& q=e.styles;
        Heading("Choose a hairstyle");
        Quiet("Search by hair name, FormID or plugin.");
        SearchBox("##Find hairstyle",q);
        if (g.checkbox("Match sex and race",&e.matching)) q.refresh=true;
        if (!e.matching) Text("Other hairstyles may leave gaps or clip.",kWarn);
        q.filter(db.hair,[&](const auto& h){return !e.matching || h.matches(p);});
        Pages(q,6);
        for (int i=q.first; i<std::min(q.first+6,int(q.ids.size())); ++i) {
            const auto* h=db.style(q.ids[i]);
            if (!h) continue;
            if (Button(std::format("Try##hair{:08X}",h->id).c_str(),"Show this hairstyle in the preview.")) {
                e.draft.hair=h->id;
                e.picker=false;
                return;
            }
            SameLine();
            Text(std::format("{}   {:08X}   {}",h->name,h->id,h->file),h->matches(p) ? kGold : kWarn);
        }
    }

    void Values(length::NpcStyle& x) {
        if (Button("Reset sliders","Set all five sliders to 0% for this NPC. Keep the hairstyle.")) x.values.fill(0.f);
        Slide("Length",x.values[0],0.f,Percent(1.f,0,100),"Only loose strands grow.",true);
        {
            const Only ends(x.values[0]>0.f || x.values[1]!=0.f || x.values[2]!=0.f,"Set Length above 0% first.");
            Slide("Uneven ends",x.values[1],0.f,Percent(1.f,0,100),"Vary the length of added strands.",true);
            Slide("Thin ends",x.values[2],0.f,Percent(1.f,0,100),"Thin the added strands towards the tips.",true);
        }
        Slide("Curl",x.values[3],0.f,Percent(1.f,0,100),"Strongest at the tips.",true);
        Slide("Grease",x.values[4],0.f,Percent(1.f,0,100),"Darker hair that sticks together and lies flat.",true);
    }
    void EditNpc(const catalog::Index& db) {
        auto& e=g_editor;
        const auto* npc=e.individual ? nullptr : db.person(e.id);
        if (npc) {
            Text(Identity(*npc),kGold);
            if (!npc->unique) Text("Shared NPC record. Changes apply to everyone using it.",kWarn);
            const auto off=length::ActorExclusions();
            if (std::any_of(off.begin(),off.end(),[&](const auto& row) {
                    return (row.owner ? row.owner : NearbyBase(row.id))==npc->id;
                })) Text("An individual switch is off. Restoring this style leaves it off. See Saved.",kWarn);
        } else if (e.individual) {
            Text(NpcLabel(e.id),kGold);
            Quiet("Earlier assignment to one actor. The All NPCs tab edits the base NPC.");
        } else Text("The NPC is no longer in the load order.",kWarn);
        bool enabled=!e.draft.disabled;
        if (Check("Use Hair Strands",enabled,true,"Off restores the usual hair and stops strand physics. Your settings stay saved.")) {
            e.draft.disabled=!enabled;
            e.picker=false;
        }
        if (!enabled) Quiet("Usual hair. This NPC keeps the saved hairstyle and sliders for later.");
        else if (c.npcFollowersOnly) Quiet("Followers only is on. This style applies while the NPC follows you.");
        const auto preview=npc ? catalog::RequestPortrait(e.id,e.draft.hair,c.seranaHair,!enabled) : nullptr;
        auto actions=[&]() {
            Space();
            {
                const bool canSave=e.individual || e.draft.defaults() || (npc && (!enabled ||
                    (preview && preview->available && (!e.draft.hair || db.style(e.draft.hair)))));
                const Only active(canSave,"Choose a strand hairstyle first.");
                if (Button("Save","Apply this draft. Save your game to keep the change.") && canSave) {
                    if (!length::SaveNpcStyle(e.id,e.individual,e.draft,e.generation,e.individual ? NearbyBase(e.id) : 0u)) {
                        Text("Could not save this assignment. Your draft is still open.",kWarn); return true;
                    }
                    e.notice=std::format("{} for {}. Save your game to keep the change.",
                        !enabled ? "Hair Strands off" : e.draft.defaults() ? "Restored defaults" : "Saved hair",
                        npc?npc->name:NpcLabel(e.id));
                    e.done();
                    return true;
                }
            }
            SameLine();
            if (Button("Cancel","Discard this draft.")) { e.done(); return true; }
            if (Avail()>=15.f*Em()) SameLine();
            if (Button("Restore defaults","Reset this NPC's draft. Press Save to apply or Cancel to keep the saved settings.")) {
                e.draft={};
                e.picker=false;
                e.angle=35.f;
                return true;
            }
            return false;
        };
        if (e.individual) {
            if (actions()) return;
            if (enabled) Values(e.draft);
        } else if (npc) {
            if (enabled) {
                const auto* selected=db.style(e.draft.hair);
                const bool unavailable=e.draft.hair && !selected;
                if (unavailable) Text("This hairstyle is missing. Choose a different one or the default.",kWarn);
                else if (selected && !selected->matches(*npc)) Text("This style was made for a different sex or race.",kWarn);
                const std::string shown=selected ? selected->name : (preview ? preview->originalName : "Default");
                Text(std::format("Hair    {}{}",shown,e.draft.hair ? "" : "  (default)"));
                if (Button(e.picker ? "Hide hairstyles" : "Choose hairstyle","Browse installed strand hairstyles.")) e.picker=!e.picker;
                SameLine();
                if (Button("Default hair","Keep the sliders and use the default hairstyle.")) { e.draft.hair=0; e.picker=false; return; }
            }
            if (actions()) return;
            Space();
            const float available=Avail();
            const bool beside=available>=23.f*Em() && g.beginGroup && g.endGroup;
            const float width=beside ? std::min(available*.355f,12.f*Em()) : std::min(available,8.f*Em());
            bool shownPreview=false;
            if (preview && preview->mesh && preview->nativeOnly==!enabled && (!enabled || e.draft.hair==preview->chosen)) {
                portrait::View view{preview->mesh,preview->token,enabled ? e.draft.values : length::NpcStyle{}.values,
                                    preview->hairTint,preview->skinTint,e.angle};
                shownPreview=portrait::Draw(view,width,width*1.25f);
                if (!shownPreview) Quiet("Preview unavailable for this head or menu version.");
            } else Quiet("Loading preview...");
            if (shownPreview && beside) { SameLine(.55f); g.beginGroup(); }
            if (shownPreview) Slide("Rotate",e.angle,35.f,{"%.0f deg",1.f,-180.f,180.f,1.f},"0 faces forward. 180 shows the back.");
            if (enabled) {
                if (e.picker) StylePicker(db,*npc); else Values(e.draft);
            }
            if (shownPreview && beside) g.endGroup();
            if (shownPreview) {
                if (!enabled) Quiet("Preview of the original face and hair, where available.");
                else if (!preview->face) Quiet("Face data unavailable. Showing the hair on a substitute head.");
                else if (!preview->strands) Quiet("No strand model for this style.");
                else Quiet("Preview uses simplified lighting and a still pose.");
            }
            if (enabled && preview && !preview->available)
                Text("No strand hair for this style. Choose a converted hairstyle to use the sliders.",kWarn);
        } else if (actions()) return;
        if (!e.picker) Quiet("Press Save to apply, then save your game. A worn wig takes priority.");
    }

    void NpcLength() {
        g_npcPageMs.store(NowMs(), std::memory_order_relaxed);
        Heading("NPC hair");
        if (State()==Game::kNoSave) { Quiet("Load a save first."); return; }
        auto& e=g_editor;
        const auto generation=length::GameGeneration();
        if (e.generation!=generation) {
            e.done();
            e=NpcEditor{};
            e.generation=generation;
        }
        if (!c.enabled) Text(kOff,kWarn);
        else if (!c.hairLength) Text("Added length is off. Turn it on under Hair.",kWarn);
        const auto db=catalog::RequestIndex();
        if (!db) { Quiet("Reading NPCs and hairstyles from installed plugins..."); return; }
        if (e.id) {
            const bool before=changed;
            EditNpc(*db);
            changed=before;
            return;
        }
        if (!e.notice.empty()) Text(e.notice,kGold);
        static constexpr const char* scopes[] = {"All NPCs", "Nearby", "Saved"};
        if (const int hit=Segments("npcScope",scopes,e.list,Avail());hit>=0) {
            e.list=hit;
            e.notice.clear();
        }
        Space();
        if (e.list==0) {
            Quiet("Search by name, base FormID or plugin.");
            auto& q=e.people;
            SearchBox("##Find NPC",q);
            q.filter(db->people,[](const auto&){return true;});
            Pages(q,9);
            for (int i=q.first;i<std::min(q.first+9,int(q.ids.size()));++i) {
                const auto id=q.ids[i];
                if (const auto* p=db->person(id); p && NpcRow(*p)) break;
            }
        } else if (e.list==1) {
            Quiet("Off affects one NPC immediately. Styles apply to all copies. Save your game to keep changes.");
            const auto off=length::ActorExclusions();
            std::unordered_set<RE::FormID> seen;
            for (const auto& n:g_npcChoices) {
                const auto* p=db->person(n.base);
                if (!p || !n.id || n.id==kPlayer || !seen.insert(n.id).second) continue;
                const auto it=std::lower_bound(off.begin(),off.end(),n.id,[](const auto& row, auto id){return row.id<id;});
                bool disabled=it!=off.end() && it->id==n.id && (!it->owner || it->owner==n.base);
                if (g.checkbox(std::format("Off##ref{:08X}",n.id).c_str(),&disabled)) {
                    if (!length::SetActorOff(n.id,n.base,disabled,e.generation)) e.notice="Could not update this NPC.";
                    else e.notice.clear();
                }
                Tip("Use the original hair and stop strand physics for this NPC only.");
                SameLine();
                if (Button(std::format("Style##ref{:08X}",n.id).c_str(),"Edit the shared hairstyle for this NPC record.")) {
                    e.begin(n.base);
                    break;
                }
                SameLine();
                const auto style=length::BaseStyle(n.base);
                Text(std::format("{}   {:.1f} m{}",NpcLabel(n.id),n.distance/70.f,
                     style && style->disabled ? "   (all off)" : style ? "   (shared style)" : ""));
            }
            if (seen.empty()) Quiet("No nearby NPCs. Search All NPCs to find someone elsewhere.");
        } else {
            const auto bases=length::BaseIDs();
            auto refs=length::NpcIDs();
            const auto off=length::ActorExclusions();
            if (bases.empty() && refs.empty() && off.empty()) Quiet("No saved NPCs.");
            if (!bases.empty()) {
                auto& q=e.saved;
                const auto epoch=length::Epoch();
                if (epoch!=e.savedEpoch) { e.savedEpoch=epoch; q.refresh=true; }
                SearchBox("##Find saved NPC",q);
                std::unordered_set<RE::FormID> ids(bases.begin(),bases.end());
                q.filter(db->people,[&](const auto& p){return ids.contains(p.id);});
                Pages(q,8);
                for (int i=q.first;i<std::min(q.first+8,int(q.ids.size()));++i)
                    if (const auto* p=db->person(q.ids[i]);p && NpcRow(*p)) break;
            }
            if (!off.empty()) {
                Heading("Off for one NPC");
                Quiet("Restore removes only this switch. Shared styles and Followers only still apply.");
                std::unordered_set<RE::FormID> disabled;
                for (const auto& row:off) {
                    disabled.insert(row.id);
                    const auto* p=db->person(row.owner);
                    const auto label=p && !g_npcLabels.contains(row.id) ? std::format("{} ({:08X})",p->name,row.id) : NpcLabel(row.id);
                    if (Button(std::format("Restore##ref{:08X}",row.id).c_str(),"Keep any saved sliders for this NPC.")) {
                        if (!length::SetActorOff(row.id,row.owner,false,e.generation)) e.notice="Could not restore this NPC.";
                        else e.notice=std::format("Restored {}. Save your game to keep the change.",label);
                    }
                    SameLine();
                    Text(label);
                }
                std::erase_if(refs,[&](auto ref){return disabled.contains(ref);});
            }
            if (!refs.empty()) {
                Heading("Earlier assignments");
                for (auto ref:refs) {
                    if (!ref || ref==kPlayer) continue;
                    if (Button(std::format("Edit##old{:08X}",ref).c_str(),"Edit the earlier assignment to this actor."))
                        e.old(ref);
                    SameLine();
                    Text(NpcLabel(ref)+(length::ActorStyle(ref).disabled?"   (off)":""));
                }
            }
        }
        Space();
        Quiet("Up to 16 NPCs can have added length at once. Those in view come first.");
    }

    void Help() {
        Status(Top::kPlain);
        Heading("If something looks wrong");
        Quiet("First try Back to defaults, at the bottom of the page Hair.");
        {
            const Game game = State();
            const Only runs(game != Game::kNoSave && game != Game::kPaused,
                            game == Game::kNoSave ? "Load a save first." : "The game is paused.");
            if (Button("Save a hair report", "The game shows a message when the file is saved.")) {
                report::Request("menu");
                g_answer = "The hair report is being saved.";
            }
        }
        Quiet("A file for a bug report, 3 to 6 MB: your hair, your head and the camera. It goes to "
              "Documents\\My Games\\Skyrim Special Edition\\SKSE\\HairStrands_reports. Send HairStrands.log with it, one folder up.");
        if (!g_answer.empty()) Text(g_answer);

        if (Fold("For troubleshooting")) {
            Quiet("Not needed for playing.");
            {
                const Only on(c.enabled, kOff);
                constexpr const char* kSmp = "SMP moves your hair too";
                bool smp = !c.playerRigidBones, helmet = !c.helmetIgnoreFsmp, scene = !c.sceneIgnoreFsmp;
                if (Check(kSmp, smp, true, "Off: only this mod moves it.")) c.playerRigidBones = !smp;
                {
                    const Indent in;
                    const Only bones(smp, Needs(kSmp));
                    if (Check("Under helmets", helmet, false, "Off, because SMP pushes hair against the helmet."))
                        c.helmetIgnoreFsmp = !helmet;
                    if (Check("In OStim scenes", scene, false, "Off, because SMP pulls hair apart there.")) c.sceneIgnoreFsmp = !scene;
                }
                Check("Use other CPU cores", c.async, true, "Off: the game waits for the hair in every frame.");
                Check("Even movement at low frame rates", c.evenFrames, true, "When the hair takes longer than a frame, it is drawn one frame later instead of stopping.");
                Check("Hair casts shadows", c.castShadows, true, "");
                Check("Shadows fall on hair", c.receiveShadows, true, "");
                if (!g_vr) {
                    Check("No smearing with DLSS or FSR", c.hairMotionVectors, true,
                          "Nor with frame generation. Tells them how each strand moves. Third person only.");
                    Check("Draw strands as lines", c.testLines, false, "Red lines move, blue lines do not.");
                }
            }
            if (g_stats.hairs > 0)
                Quiet(std::format("Your hair takes {:.2f} ms per frame, NPC hair {:.2f} ms.", g_stats.msPerFrame, g_stats.npcMs));
            readAgain = Button("Read the settings file again", "After you have edited HairStrands.ini while the game runs.");
            Quiet("Hair Strands " + g_version);
        }
    }
};

template <void (Page::*Draw)()>
void Frame() {
    bool save = false, readAgain = false;
    {
        std::lock_guard lock(g_lock);
        Page page{g_edit, g_edit.p};
        (page.*Draw)();
        const auto now = Clock::now();
        if (page.changed) {
            if (!page.keepUndo) g_undo.reset();
            g_take = g_dirty = true;
            g_failed = false;
            g_saveAt = now + std::chrono::milliseconds(700);
        }
        save = page.save || (g_dirty && !g_failed && now >= g_saveAt);
        readAgain = page.readAgain;
    }
    if (readAgain) ReadAgain();
    else if (save) Save();
}

void OnWindow(int what) {
    if (what != 2) return;
    {
        std::lock_guard lock(g_lock);
        g_answer.clear();
        g_editor.done();
        g_editor=NpcEditor{};
        g_npcChoices.clear();
        g_npcLabels.clear();
        g_npcPageMs.store(0, std::memory_order_relaxed);
    }
    Save();
}

template <class T>
bool Find(HMODULE m, const char* name, T& out, bool needed = false) {
    out = reinterpret_cast<T>(GetProcAddress(m, name));
    if (!out && needed) spdlog::warn("menu: SKSEMenuFramework.dll has no export '{}'; no settings pages in the game", name);
    return out != nullptr;
}
template <class A, class B>
void Pair(A& a, B& b) {
    if (a && b) return;
    a = nullptr;
    b = nullptr;
}

}

void Register(const Config& initial) {
    {
        std::lock_guard lock(g_lock);
        g_edit = g_saved = initial;
    }
    HMODULE m = GetModuleHandleW(L"SKSEMenuFramework.dll");
    if (!m) {
        spdlog::info("menu: SKSE Menu Framework is not installed; the settings are in HairStrands.ini");
        return;
    }
    void (*add)(const char*, void (*)()) = nullptr;
    const bool ok = Find(m, "AddSectionItem", add, true) && Find(m, "igSliderFloat", g.slider, true) &&
                    Find(m, "igCheckbox", g.checkbox, true) && Find(m, "igButton", g.button, true) &&
                    Find(m, "igTextUnformatted", g.text, true) && Find(m, "igSeparatorText", g.separatorText, true) &&
                    Find(m, "igSameLine", g.sameLine, true) && Find(m, "igCollapsingHeader_TreeNodeFlags", g.collapsing, true);
    if (!ok) return;
    Find(m, "igIsItemHovered", g.hovered);
    Find(m, "igSetTooltip", g.setTooltip);
    Find(m, "igBeginTooltip", g.beginTooltip);
    Find(m, "igEndTooltip", g.endTooltip);
    Pair(g.beginTooltip, g.endTooltip);
    Find(m, "igPushTextWrapPos", g.pushWrap);
    Find(m, "igPopTextWrapPos", g.popWrap);
    Pair(g.pushWrap, g.popWrap);
    Find(m, "igTextWrapped", g.wrapped);
    Find(m, "igSmallButton", g.smallButton);
    Find(m, "igSeparator", g.line);
    Find(m, "igSpacing", g.spacing);
    Find(m, "igIndent", g.indent);
    Find(m, "igUnindent", g.unindent);
    Pair(g.indent, g.unindent);
    Find(m, "igAlignTextToFramePadding", g.alignText);
    Find(m, "igBeginDisabled", g.beginDisabled);
    Find(m, "igEndDisabled", g.endDisabled);
    Pair(g.beginDisabled, g.endDisabled);
    Find(m, "igBeginGroup", g.beginGroup);
    Find(m, "igEndGroup", g.endGroup);
    Pair(g.beginGroup, g.endGroup);
    Find(m, "igPushStyleColor_Vec4", g.pushColour);
    Find(m, "igPopStyleColor", g.popColour);
    Pair(g.pushColour, g.popColour);
    Find(m, "igGetStyleColorName", g.colourName);
    Find(m, "igSetNextItemWidth", g.itemWidth);
    Find(m, "igGetContentRegionAvail", g.available);
    Find(m, "igCalcTextSize", g.textSize);
    Find(m, "igGetFontSize", g.fontSize);
    Find(m, "igInputText", g.inputText);
    Find(m, "igGetFrameHeight", g.frameHeight);
    Find(m, "igGetCursorPosX", g.cursorX);
    Find(m, "igSetCursorPosX", g.setCursorX);
    if (g.pushColour && g.colourName) {
        const auto is = [](int index, std::string_view name) {
            const char* s = g.colourName(index);
            return s && name == s;
        };
        if (!is(kColText, "Text") || !is(kColPopup, "PopupBg") || !is(kColSliderGrab, "SliderGrab") ||
            !is(kColSliderGrabActive, "SliderGrabActive") || !is(kColButton, "Button") || !is(kColButtonHovered, "ButtonHovered") ||
            !is(kColButtonActive, "ButtonActive")) {
            g.pushColour = nullptr;
            g.popColour = nullptr;
        }
    }

    g_cloaks = GetModuleHandleW(L"DynamicCloaks.dll") != nullptr;
    g_raceMenu = GetModuleHandleW(L"skee64.dll") || GetModuleHandleW(L"skeevr.dll");
    g_vr = REL::Module::IsVR();
    const auto version = SKSE::PluginDeclaration::GetSingleton()->GetVersion();
    g_version = std::format("{}.{}.{}", version.major(), version.minor(), version.patch());

    std::int64_t (*onEvent)(void (*)(int)) = nullptr;
    if (Find(m, "RegisterEvent", onEvent)) onEvent(&OnWindow);
    add("Hair Strands/Hair", &Frame<&Page::Hair>);
    add("Hair Strands/Movement", &Frame<&Page::Movement>);
    add("Hair Strands/Wind and water", &Frame<&Page::Weather>);
    add("Hair Strands/Helmets and clothes", &Frame<&Page::Gear>);
    add("Hair Strands/NPCs and speed", &Frame<&Page::Others>);
    add("Hair Strands/NPC hair", &Frame<&Page::NpcLength>);
    add("Hair Strands/Help", &Frame<&Page::Help>);
    std::uint32_t (*api)() = nullptr;
    Find(m, "GetMenuFrameworkAPIVersion", api);
    spdlog::info("menu: 7 pages added (SKSE Menu Framework API {}): Mod Control Panel > Hair Strands", api ? api() : 0u);
}

bool WantsNpcChoices() {
    const auto seen = g_npcPageMs.load(std::memory_order_relaxed);
    return seen != 0 && NowMs() - seen < 500;
}

void PublishNpcChoices(std::vector<NpcChoice> choices) {
    std::unordered_map<RE::FormID, std::string> labels;
    for (const auto& npc : choices)
        if (!npc.name.empty()) labels.emplace(npc.id, std::format("{} ({:08X})", npc.name, npc.id));
    std::erase_if(choices, [](const NpcChoice& npc) { return !npc.nearby || !std::isfinite(npc.distance); });
    std::sort(choices.begin(), choices.end(), [](const NpcChoice& a, const NpcChoice& b) {
        return a.distance == b.distance ? a.id < b.id : a.distance < b.distance;
    });
    std::lock_guard lock(g_lock);
    g_npcChoices = std::move(choices);
    g_npcLabels = std::move(labels);
}

bool Consume(Pending& out) {
    auto* game = RE::Main::GetSingleton();
    g_frozen.store(game && game->GetRuntimeData().freezeTime, std::memory_order_relaxed);
    g_seenMs.store(NowMs(), std::memory_order_relaxed);
    bool taken = false, late = false;
    {
        std::lock_guard lock(g_lock);
        if (g_take) {
            out.cfg = g_edit;
            g_take = false;
            taken = true;
        }
        late = g_dirty && !g_failed && Clock::now() >= g_saveAt + std::chrono::seconds(2);
    }
    if (late) Save();
    return taken;
}

void Publish(const LiveStats& s) {
    std::lock_guard lock(g_lock);
    g_stats = s;
}

}
