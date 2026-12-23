// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "menu.h"
#include "length_ui.h"
#include "hair_report.h"

#include <mutex>

namespace hsp::menu {
namespace {
struct ImVec2 { float x = 0, y = 0; };
using FnAddSectionItem = void (*)(const char*, void (*)());
using FnApiVersion = std::uint32_t (*)();
struct Api {
    bool (*slider)(const char*, float*, float, float, const char*, int) = nullptr;
    bool (*checkbox)(const char*, bool*) = nullptr;
    bool (*button)(const char*, ImVec2) = nullptr;
    void (*text)(const char*, const char*) = nullptr;
    void (*separator)(const char*) = nullptr;
    void (*sameLine)(float, float) = nullptr;
    bool (*collapsing)(const char*, int) = nullptr;
    bool (*hovered)(int) = nullptr;
    void (*tooltip)(const char*, ...) = nullptr;
    bool (*radio)(const char*, bool) = nullptr;
    bool (*beginTabs)(const char*, int) = nullptr;
    void (*endTabs)() = nullptr;
    bool (*beginTab)(const char*, bool*, int) = nullptr;
    void (*endTab)() = nullptr;
    void (*width)(float) = nullptr;
    float (*fontSize)() = nullptr;
    void (*wrapped)(const char*, ...) = nullptr;
} g;

std::mutex g_mutex;
Config g_edit;
bool g_changed = false;
bool g_unsaved = false;
std::string g_status;
LiveStats g_stats;

void Text(const std::string& s) {
    if (g.wrapped) g.wrapped("%s", s.c_str());
    else g.text(s.c_str(), nullptr);
}
void Tip(const char* s) {
    if (g.hovered && g.tooltip && g.hovered(0)) g.tooltip("%s", s);
}
bool Button(const char* label, const char* tip) {
    const bool clicked = g.button(label, {});
    Tip(tip);
    return clicked;
}
bool Choice(const char* label, bool selected, const char* tip) {
    const bool clicked = g.radio ? g.radio(label, selected) :
        g.button(selected ? std::format("[{}]", label).c_str() : label, {});
    Tip(tip);
    return clicked && !selected;
}
bool Slider(const char* label, float& value, float lo, float hi, const char* fmt, const char* tip) {
    if (g.width && g.fontSize) g.width(11.0f * g.fontSize());
    const bool moved = g.slider(label, &value, lo, hi, fmt, 0);
    Tip(tip);
    if (moved) value = std::clamp(value, lo, hi);
    return moved;
}

struct Detail {
    bool highlights, layers;
    int slots;
    float maxNPCs, fullNPCs, range, layerRange, minPixels;
    bool operator==(const Detail&) const = default;

    static Detail Read(const Config& c) {
        return {c.liveTangents, c.hairLayers, c.hairLengthSlots, c.npcMax,
                c.npcFullRate, c.npcDistance, c.layerDistance, c.layerMinPixelsPlayer};
    }
    void Apply(Config& c) const {
        c.liveTangents = highlights;
        c.hairLayers = layers;
        c.hairLengthSlots = slots;
        c.npcMax = maxNPCs;
        c.npcFullRate = fullNPCs;
        c.npcDistance = range;
        c.layerDistance = layerRange;
        c.layerMinPixelsPlayer = minPixels;
    }
};
struct Profile {
    const char* name;
    Detail settings;
    const char* tip;
};
constexpr Profile profiles[] = {
    {"Performance", {false, false, 2, 3, 1, 600, 160, 1},
     "Fixed highlights, no extra layers. Up to 1,280 long strands and 3 NPCs."},
    {"Default", {true, true, 4, 6, 3, 1000, 160, 1},
     "Moving highlights and close-up layers. Up to 2,560 long strands and 6 NPCs."},
    {"Quality", {true, true, 4, 8, 4, 1400, 240, 0.8f},
     "Keeps extra layers visible farther away. Up to 8 NPCs, 4 at full detail."},
};

struct Panel {
    Config& c;
    hs::Params& p;
    bool changed = false;

    void Check(const char* label, bool& v, const char* tip) {
        changed |= g.checkbox(label, &v);
        Tip(tip);
    }
    void Range(const char* label, float& v, float lo, float hi, const char* fmt, const char* tip) {
        changed |= Slider(label, v, lo, hi, fmt, tip);
    }

    void Style(const char* label, length::Kind kind, const char* tip) {
        float value = length::For(0x14, kind) * 100.0f;
        if (Slider(label, value, 0, 100, "%.0f%%", tip))
            length::Set(0x14, kind, value / 100.0f);
    }

    void Presets() {
        const Detail current = Detail::Read(c);
        const Profile* active = nullptr;
        for (const auto& profile : profiles)
            if (profile.settings == current) active = &profile;
        g.separator(active ? "Detail preset" : "Detail preset (Custom)");
        for (const auto& profile : profiles) {
            if (&profile != profiles) g.sameLine(0, -1);
            if (Choice(profile.name, active == &profile, profile.tip)) {
                profile.settings.Apply(c);
                changed = true;
            }
        }
    }

    void Hair() {
        g.separator("Your character");
        Text("These five sliders stay with your save.");
        Style("Length", length::Kind::kLength, "Adds length to loose hair. Zero keeps the original cut.");
        Style("Length variation", length::Kind::kVariation, "Shortens some of the added strands for uneven ends.");
        Style("Taper", length::Kind::kTaper, "Higher values thin the strands farther up from the tips.");
        Style("Curl", length::Kind::kCurl, "Adds curl to dry hair.");
        Style("Grease", length::Kind::kGrease, "Darkens the hair and draws strands together.");

        g.separator("Settings");
        Check("Allow longer hair", c.hairLength, "Switch off to hide added length. Your saved length stays the same.");
        const std::string hair = length::CurrentHair();
        if (!hair.empty()) {
            bool on = !HairLengthOffHas(c.hairLengthOff, hair);
            if (g.checkbox("Extend this style", &on)) {
                HairLengthOffSet(c.hairLengthOff, hair, !on);
                changed = true;
            }
            Tip(("Applies to everyone wearing " + hair + ".").c_str());
        }
        Check("Show sliders in RaceMenu", c.raceMenuRows, "Applies the next time you open RaceMenu.");
        Check("Animate in RaceMenu", c.raceMenuHair, "Hair keeps moving while you turn your character.");
        if (g.collapsing("Length and thickness", 0)) {
            float drop = -c.hang.endZ;
            if (Slider("Maximum length", drop, 10, 55, "%.0f units", "Distance below the head at 100% length. About 29 units reaches mid-back.")) {
                c.hang.endZ = -drop;
                changed = true;
            }
            Range("Uneven ends", c.hang.ragged, 0, 5, "%.1f units", "Zero gives a straight cut.");
            Range("Strand width", c.hang.width, 0.08f, 0.6f, "%.2f", "Width of each added strand.");
        }
    }

    void Display() {
        g.separator("Strand detail");
        Check("Moving highlights", c.liveTangents, "Highlights follow each strand. Switching this off saves CPU time.");
        Check("Extra layers up close", c.hairLayers, "Adds fine strands to supported styles. Hidden under headgear and normally off for extended hair.");
        Text("Long strand limit");
        static constexpr const char* limits[] = {"640", "1280", "1920", "2560"};
        const int selected = c.hairLengthSlots;
        for (int i = 0; i < 4; ++i) {
            if (i) g.sameLine(0, -1);
            if (Choice(limits[i], selected == i + 1, "Caps the number of strands that grow longer. Some styles use fewer.")) {
                c.hairLengthSlots = i + 1;
                changed = true;
            }
        }
        g.separator("Lighting");
        Check("Cast shadows", c.castShadows, "Hair casts shadows on the face and body.");
        Check("Receive shadows", c.receiveShadows, "Hair receives shadows from the scene and other strands.");
        Check("Hair motion vectors", c.hairMotionVectors, "Reduces smearing with TAA, upscaling or frame generation.");
        if (g.collapsing("Extra layers", 0)) {
            Range("Draw distance", c.layerDistance, 40, 600, "%.0f units", "The farthest distance at which extra layers can appear.");
            Range("Minimum width", c.layerMinPixelsPlayer, 0, 6, "%.1f px", "Lower values show extra layers farther away. Thin strands may shimmer.");
            Range("Layer thickness", c.layerWidth, 0.1f, 1, "%.2f", "Width of the extra strands relative to their original width.");
            Check("Extra layers on NPCs", c.hairLayersNPCs, "Experimental. Matching hairstyles can share highlights.");
            Range("NPC minimum width", c.layerMinPixels, 0, 6, "%.1f px", "Minimum width for extra strands on NPCs.");
        }
        if (g.collapsing("Fine strands", 0)) {
            Range("Face the camera", c.faceCamera, 0, 1, "%.2f", "Turn strands toward the camera to reduce gaps at sharp angles.");
            Range("Minimum strand width", c.minPixelWidth, 0, 3, "%.2f px", "Widens thin strands at a distance. Zero disables widening.");
            Range("Opacity cutoff", c.strandAlphaCutoff, 0, 0.5f, "%.2f", "Lower values fill gaps. Zero uses the original texture cutoff.");
            Range("Fade starts", p.fadeStart, 0, 2000, "%.0f units", "Where distant strands begin to move less.");
            Range("Fade ends", p.fadeEnd, 50, 4000, "%.0f units", "Distance at which the full reduction applies.");
            Range("Motion reduction", p.fadeAmount, 0, 1, "%.2f", "How much movement to remove at a distance.");
        }
    }

    void Motion() {
        g.separator("Movement styles");
        if (Button("Subtle", "Small movements that settle quickly.")) { ApplyPreset(Preset::Subtle, p); changed = true; }
        g.sameLine(0, -1);
        if (Button("Natural", "The original strand motion.")) { ApplyPreset(Preset::Natural, p); changed = true; }
        g.sameLine(0, -1);
        if (Button("Lively", "More bounce and a stronger response to wind.")) { ApplyPreset(Preset::Lively, p); changed = true; }
        g.sameLine(0, -1);
        if (Button("Free", "Strands swing from the roots and keep their waves.")) { ApplyPreset(Preset::Free, p); changed = true; }

        g.separator("Strands");
        Range("Gravity", p.weight, 0, 2, "%.2f", "How strongly hair hangs down as you tilt your head.");
        Range("Inertia", p.inertia, 0, 0.6f, "%.3f", "Higher values let hair trail behind when you move.");
        Range("Stiffness", p.stiffness, 0, 600, "%.0f", "How strongly strands spring back into place.");
        Range("Damping", p.damping, 0, 30, "%.1f", "Raise this to stop the swing sooner.");
        Range("Strand variation", p.variation, 0, 1, "%.2f", "Higher values give each strand a different response.");
        Range("Hit reaction", p.impulseScale, 0, 4, "%.2f", "How far hits, spells and shouts toss the hair.");
        if (g.collapsing("Long hair", 0)) {
            Range("Gravity##long", c.hang.weight, 0.2f, 2.5f, "%.2f", "How strongly added length falls back down.");
            Range("Movement lag", c.hang.inertia, 0, 1, "%.2f", "How far the ends trail behind as you start or stop.");
            Range("Turn lag", c.hang.turnInertia, 0, 1, "%.2f", "How far the ends trail behind during a turn.");
            Range("Damping##long", c.hang.damping, 0.2f, 8, "%.1f", "Raise this to settle long hair sooner.");
            Range("Stiffness##long", c.hang.stiffness, 0, 0.6f, "%.2f", "How much the added length resists bending.");
            Range("Hold together", c.hang.cohesion, 0, 1, "%.2f", "Lower values let neighboring locks separate more.");
            Range("Wind response##long", c.hang.wind, 0, 6, "%.1f", "How strongly wind and movement push the ends.");
        }
        if (g.collapsing("Locks and flyaways", 0)) {
            Range("Small clumps", p.clumping, 0, 1, "%.2f", "How closely neighboring strands move together.");
            Range("Large locks", p.lockClumping, 0, 1, "%.2f", "How closely larger sections move together.");
            Range("Lock separation", p.lockVariation, 0, 1, "%.2f", "How far locks come apart over time.");
            Range("Separation rate", p.lockSpeed, 0.02f, 1, "%.2f Hz", "How often locks separate and rejoin.");
            Range("Flyaways", p.flyaway, 0, 0.5f, "%.2f", "How many strands come loose at the edges of a lock.");
            Range("Flyaway movement", p.flyawayFreedom, 0, 6, "%.1f", "Extra room for loose strands to move.");
            Range("Keep waves", p.keepWaves, 0, 1, "%.2f", "Preserve the shape of curls as strands swing.");
        }
        if (g.collapsing("Wind", 0)) {
            Range("Wind response", p.windResponse, 0, 5, "%.2f", "How strongly outdoor wind pushes the hair.");
            Range("Turbulence", p.windTurbulence, 0, 1, "%.2f", "Sideways flutter in gusts.");
            Range("Gust rate", p.gustSpeed, 0.05f, 3, "%.2f Hz", "How often gusts pass.");
            Range("Indoor breeze", c.indoorBreeze, 0, 1, "%.2f", "Zero keeps indoor air still.");
            Range("Wind from movement", p.moveWind, 0, 1.5f, "%.2f", "Airflow from running, riding and flying.");
            Range("Max air speed", p.maxAirSpeed, 50, 1500, "%.0f", "Limits the combined speed of wind and movement.");
            Range("Tousled hair", p.messiness, 0, 1, "%.2f", "How far strands lean in different directions at rest.");
            Range("Drift speed", p.messSpeed, 0, 1, "%.2f Hz", "How quickly that lean changes.");
            Range("Still air drift", p.messStillAir, 0, 1, "%.2f", "How much drift remains when the air is still.");
        }
        if (g.collapsing("Strand limits", 0)) {
            Range("Follow hair shape", p.cardFollow, 0, 1, "%.2f", "At zero, strands hang from their roots. At one, they follow the base hairstyle.");
            Range("Tip movement", p.freedomTip, 0, 16, "%.2f units", "Maximum distance a tip can move away from the base hair.");
            Range("Movement curve", p.freedomGamma, 0.3f, 4, "%.2f", "Higher values concentrate movement near the ends.");
            Range("Soft limit", p.limitSoftness, 0, 12, "%.1f", "Higher values slow the strands before they reach the limit.");
            Range("Inner strands", p.fillFreedomScale, 0, 1, "%.2f", "Movement allowed beneath the outer layer.");
            Range("Bend smoothing", p.bend, 0, 1, "%.2f", "Higher values smooth out sharp bends.");
        }
        if (g.collapsing("Hair guides", 0)) {
            Check("Bend whole sections", p.guides, "Bends groups of strands along the hairstyle's bones.");
            Range("Bend limit", p.guideBend, 0, 80, "%.0f deg", "Maximum turn per segment.");
            Range("Stiffness##guides", p.guideStiffness, 0, 200, "%.0f", "How strongly a section springs back into place.");
            Range("Damping##guides", p.guideDamping, 0, 20, "%.1f", "How quickly a section settles.");
            Range("Inertia##guides", p.guideInertia, 0, 1, "%.2f", "How far a section lags behind the head.");
            Range("Keep shape", p.guideShape, 0, 1, "%.2f", "At one, each section swings as a rigid piece.");
            Range("Gravity##guides", p.guideWeight, 0, 2, "%.2f", "Downward pull on each section when you tilt your head.");
            Range("Wind response##guides", p.guideWind, 0, 3, "%.2f", "Wind strength on entire sections of hair.");
        }
    }

    void Gear() {
        g.separator("Collisions");
        Check("Body", c.collisionsOn, "Keep strands outside the head, body and limbs.");
        Check("Armor and clothing", c.bodyShell, "Rest added length on the worn outfit and equipment.");
        Check("Shoulder pad shapes", c.shoulderPads, "Keep added length off spiked and raised shoulder pads. Costs some CPU time.");
        Check("Moving capes", c.capeCollision, "Follow the cape as it moves. Requires Dynamic Cloaks.");
        Check("Weapons and shields", c.gearColliders, "Check for contact with weapons, shields and quivers.");
        Check("Floors and furniture", c.worldColliders, "Also checks walls. Can cost CPU time and catch hair on nearby objects.");
        if (g.collapsing("Fit and clearance", 0)) {
            Range("Body size", c.colliderScale, 0.3f, 2, "%.2f", "Raise if hair sinks into bulky outfits.");
            Range("Armor padding", c.armourPadding, 0, 4, "%.2f units", "Light armor uses 60% of this padding. Clothing uses 25%.");
            Range("Outfit clearance", c.bodyShellMargin, 0, 3, "%.2f units", "Gap between long hair and worn equipment.");
            Range("Collision margin", p.colliderMargin, 0, 1.5f, "%.2f units", "Extra space around the body and equipment.");
            Range("Weapon clearance", c.gearColliderSize, 0, 15, "%.1f units", "Maximum collision radius for carried gear.");
            Check("Follow head shape", p.headSDF, "Fits the head and ears to your character's face mesh.");
            Check("Tuck behind elf ears", p.earRule, "Hide strands that cross pointed ears. Requires head shape fitting.");
            Range("Ear clearance", p.earOverHide, 0, 3, "%.2f units", "How far above an ear to hide stray strands.");
            Range("Head margin", p.headMargin, 0, 1, "%.2f units", "How far strands can move inward from their starting position.");
        }
        g.separator("Helmets and hoods");
        Check("Show hair under open helmets", c.helmetHair, "Closed helmets still hide hair.");
        Check("Fit NPC helmets", c.helmetHairNPCs, "Also fit hair under open helmets and hoods on NPCs.");
        Text("Under hoods");
        if (Choice("Hide hair", c.helmetHoodMode == 0, "Hide all hair under a hood.")) { c.helmetHoodMode = 0; changed = true; }
        g.sameLine(0, -1);
        if (Choice("Bangs only", c.helmetHoodMode == 1, "Keep the fringe and hide the back.")) { c.helmetHoodMode = 1; changed = true; }
        g.sameLine(0, -1);
        if (Choice("Fit hair", c.helmetHoodMode == 2, "Fit hair under the hood like an open helmet.")) { c.helmetHoodMode = 2; changed = true; }
        if (g.collapsing("Helmet fit", 0)) {
            Range("Inner clearance", c.helmetMargin, 0, 3, "%.2f units", "Space between hair and the inside of a helmet.");
            Range("Rim blend", c.helmetRimFeather, 0.5f, 6, "%.2f units", "Distance below the rim where hair starts to move freely.");
            Range("Rim slope", c.helmetRimSlope, 0, 5, "%.2f", "Extend the blend where hair tucks farther under the rim.");
            Check("Pause FSMP under helmets", c.helmetIgnoreFsmp, "Keeps the hair bones still under a helmet. Strands can still move.");
        }
    }

    void Water() {
        g.separator("Rain and swimming");
        Check("Wet hair", c.wetnessOn, "Rain, snow and swimming make hair wet.");
        Check("Change color and shine", c.wetLook, "Hair darkens and reflects more light as it gets wet.");
        Check("Water drops", c.drips, "Water drips from the ends until the hair dries.");
        Range("Time to soak", c.rainSoakTime, 5, 600, "%.0f s", "Time in steady rain. Snow takes longer.");
        Range("Rain limit", c.rainMaxWet, 0, 1, "%.2f", "Maximum wetness from rain. Swimming can still soak the hair.");
        Range("Drying time", c.dryTime, 5, 900, "%.0f s", "Seconds to dry after a swim.");
        Range("In-game drying time", c.dryGameHours, 0, 24, "%.2f h", "Also counts sleep, waiting and travel. The shorter time wins. Zero turns this off.");
        if (g.collapsing("Heat and drops", 0)) {
            Range("Drying near fires", c.fireDryBoost, 0, 50, "%.0f", "Extra drying speed next to a fire.");
            Range("Heat range", c.fireRadius, 50, 3000, "%.0f units", "How far heat reaches.");
            Range("Drops per second", c.dripRate, 0, 40, "%.1f", "Rate when fully soaked.");
            Range("Drop size", c.dripScale, 0.05f, 3, "%.2f", "Size of the water drops.");
        }
        if (g.collapsing("Underwater", 0)) {
            Range("Buoyancy", p.buoyancy, 0, 2, "%.2f", "How strongly strands float upward.");
            Range("Range of motion", p.waterFreedom, 1, 10, "%.1fx", "How much farther strands can drift in water.");
            Range("Water drag", p.waterDrag, 0, 20, "%.1f", "Higher values pull hair back as you swim.");
        }
        if (g.collapsing("Color and shine", 0)) {
            Range("Color depth", c.wetDeepen, 0, 4, "%.2f", "Darkens deep tones most. Requires Community Shaders.");
            Range("Darkening", c.wetDarken, 0, 0.9f, "%.2f", "Overall darkening with Community Shaders.");
            Range("Vanilla darkening", c.wetDarkenVanilla, 0, 0.9f, "%.2f", "Darkening without Community Shaders.");
            Range("Gloss", c.wetGloss, 0, 10, "%.1f", "Higher values sharpen highlights.");
            Range("Sheen", c.wetShine, -0.95f, 10, "%.2f", "Brightness of broad reflections.");
            Range("White highlights", c.wetCoat, 0, 1, "%.2f", "Shift highlights from the hair color toward white.");
            Check("Water reflections", c.coatPass, "Adds streaks of reflected light to your wet hair.");
            Range("Reflection strength", c.coatIntensity, 0, 10, "%.2f", "Brightness of reflected light.");
            Range("Reflection sharpness", c.coatGloss, 10, 4000, "%.0f", "Higher values give narrower reflections.");
            Range("Extra darkening", c.coatSky, 0, 0.9f, "%.2f", "Darkening from the layer of water.");
        }
        if (g.collapsing("Wet hair movement", 0)) {
            Range("Added weight", p.wetHeavier, 0, 3, "%.2f", "Extra gravity on wet strands.");
            Range("Less movement", p.wetCalmer, 0, 1, "%.2f", "Reduces wind response and variation between strands.");
            Range("Downward pull", p.wetSag, 0, 2, "%.2f", "Pulls wet hair down even when standing upright.");
            Range("Straighten ends", p.wetHang, 0, 1, "%.2f", "How closely wet ends hang straight down.");
            Range("Flatten roots", p.wetFlatten, 0, 1, "%.2f", "How closely wet hair lies against the head.");
            Range("Scalp clearance", p.wetScalpGap, 0, 3, "%.2f units", "Space left above the scalp as wet strands flatten.");
            Range("Stick to surfaces", p.wetStick, 0, 1, "%.2f", "How strongly wet hair sticks to skin and armor.");
            Range("Contact distance", p.wetStickRange, 0, 10, "%.1f units", "How close a strand must be to stick.");
        }
        if (g.collapsing("Wet locks", 0)) {
            Range("Thin strands", p.wetThin, 0, 0.8f, "%.2f", "How much thinner soaked strands become.");
            Range("Clumping", p.wetClump, 0, 1, "%.2f", "How tightly wet strands gather into locks.");
            Range("Merge locks", p.wetLockClump, 0, 1, "%.2f", "Join smaller locks near the ends.");
            Range("Twist", p.wetTwist, 0, 3, "%.2f turns", "Turns per lock toward the tips.");
            Range("Pointed ends", p.wetCollapse, 0, 1, "%.2f", "Gather wet tips into points.");
            Range("Curl##wet", p.wetCurl, 0, 3, "%.2f", "Extra curl when soaked.");
            Range("Uneven locks", p.wetMess, 0, 3, "%.2f", "How far wet locks lean in different directions.");
            Range("Tame flyaways", p.wetTighten, 0, 1, "%.2f", "How much loose strands draw back into wet locks.");
        }
    }

    void NPCs() {
        Check("NPC hair", c.npcs, "Give nearby NPCs strand hair if their hairstyle supports it.");
        Range("NPC limit", c.npcMax, 0, 16, "%.0f", "Maximum number of NPCs with strand hair. Hair overrides are counted separately.");
        Range("Full detail", c.npcFullRate, 0, 16, "%.0f", "How many nearby NPCs simulate every strand. The rest move strands in groups of three.");
        Range("View distance", c.npcDistance, 200, 4000, "%.0f units", "Distance from the camera. About 70 units per meter.");
        Check("Prioritize dialogue and scenes", c.npcScenes, "Give priority to the person you talk to and other scene participants.");
        Check("Wet hair on NPCs", c.npcWetLook, "Darken wet NPC hair.");
        Check("NPC collisions", c.npcCollisions, "Keep hair outside the NPC's body.");
        if (g.collapsing("Priority and transitions", 0)) {
            Range("Scene range", c.npcSceneRange, 50, 1000, "%.0f units", "Give nearby NPCs priority during your scenes.");
            Range("Nearby priority", c.npcCloseFirst, 0, 1000, "%.0f units", "Give visible NPCs inside this range priority. Zero turns this off.");
            Range("Transition time", c.npcFade, 0, 1, "%.2f s", "Time to switch between strand hair and the original style.");
        }
        if (g.collapsing("Active NPCs", 0)) {
            Text(std::format("{} active, {} overrides", g_stats.npcs, g_stats.npcPinned));
            if (!g_stats.npcList.empty()) Text(g_stats.npcList);
        }
    }

    void Tools() {
        g.separator("Performance");
        Check("Background simulation", c.async, "Runs hair physics on a separate thread. Leave on for lower frame times.");
        if (g_stats.hairs)
            Text(std::format("Player hair   {:.2f} ms per step", g_stats.msPerFrame));
        else Text("No active player hair");
        Text(std::format("NPC hair   {:.2f} ms per step", g_stats.npcMs));
        if (g.collapsing("Advanced physics", 0)) {
            Check("Pause FSMP for player hair", c.playerRigidBones, "Keep the hair bones still and let Hair Strands handle movement.");
            Check("Pause FSMP in scenes", c.sceneIgnoreFsmp, "Keep the hair bones still during scenes.");
            Range("Teleport distance", p.teleportDistance, 10, 500, "%.0f units", "Reset hair if the head moves this far in one frame.");
            if (Button("Reset strand physics", "Restores strand motion, wind, guides, wet physics and collision margins.\nKeeps detail settings and character sliders.")) {
                p = DefaultMotion();
                changed = true;
            }
        }
        if (g.collapsing("Diagnostics", 0)) {
            Text(std::format("{} guides, {} pinned strands, {} colliders", g_stats.guides, g_stats.pinned, g_stats.colliders));
            Text(std::format("Peak drift {:.2f}   At limit {:.0f}%   Bend {:.1f}", g_stats.peakTip, g_stats.atLimit * 100.0f, g_stats.guidePeak));
            Text(std::format("Wind {:.0f}   Air speed {:.0f}   Wet {:.0f}%   Submerged {:.0f}%",
                             g_stats.wind, g_stats.air, g_stats.wetness * 100.0f, g_stats.underwater * 100.0f));
            Check("Show strand guides", c.testLines, "Draws blue lines on fixed strands and red lines on moving strands.");
            Check("Test motion vectors", c.hairMVDebug, "Forces visible smearing with temporal upscaling. Turn off after testing.");
            if (!g_stats.renderer.empty()) Text(g_stats.renderer);
        }
        if (Button("Save hair report", "Capture the current hair, head and camera. HairStrands.log lists the file.")) {
            report::Request("panel");
            g_status = "Hair report requested";
        }
    }

    void Pages() {
        struct Page { const char* label; void (Panel::*draw)(); };
        static constexpr Page pages[] = {
            {"Hair", &Panel::Hair}, {"Detail", &Panel::Display}, {"Motion", &Panel::Motion},
            {"Gear", &Panel::Gear}, {"Water", &Panel::Water}, {"NPCs", &Panel::NPCs}, {"Tools", &Panel::Tools}
        };
        if (g.beginTabs && g.endTabs && g.beginTab && g.endTab) {
            if (!g.beginTabs("##HairStrandsPages", 0)) return;
            for (auto& page : pages) {
                if (!g.beginTab(page.label, nullptr, 0)) continue;
                (this->*page.draw)();
                g.endTab();
            }
            g.endTabs();
        } else {
            for (auto& page : pages)
                if (g.collapsing(page.label, 0)) (this->*page.draw)();
        }
    }
};

void Render() {
    std::lock_guard lock(g_mutex);
    Panel panel{g_edit, g_edit.p};
    panel.Check("Enabled", g_edit.enabled, "Switch off strand movement. The base hairstyle keeps its own physics.");
    g.sameLine(0, -1);
    if (Button("Save settings", "Write settings to HairStrands.ini. Character sliders stay in your game save.")) {
        std::string path;
        if (SaveConfig(g_edit, path)) {
            g_unsaved = false;
            g_status = "Settings saved";
        } else {
            g_status = "Could not save HairStrands.ini";
        }
        spdlog::info("menu: {}", g_status);
    }
    g.sameLine(0, -1);
    if (Button("Reload", "Discard unsaved settings and read HairStrands.ini. Character sliders stay as they are.")) {
        Config fresh;
        if (LoadConfig(fresh)) {
            g_edit = std::move(fresh);
            g_changed = true;
            g_unsaved = false;
            g_status = "Settings reloaded";
        } else {
            g_status = "Could not read HairStrands.ini";
        }
    }
    if (!g_status.empty()) Text(g_status);
    else if (g_unsaved) Text("Unsaved settings");
    else Text("Changes apply live. Save to keep them.");
    panel.Presets();
    panel.Pages();
    if (panel.changed) {
        g_changed = true;
        g_unsaved = true;
        g_status.clear();
    }
}

template <class T>
bool Resolve(HMODULE m, const char* name, T& out, bool required = true) {
    out = reinterpret_cast<T>(GetProcAddress(m, name));
    if (!out && required) spdlog::warn("menu: SKSEMenuFramework.dll has no export '{}'; no in-game panel", name);
    return out != nullptr || !required;
}

}

void Register(const Config& initial) {
    {
        std::lock_guard lock(g_mutex);
        g_edit = initial;
    }
    HMODULE m = GetModuleHandleW(L"SKSEMenuFramework.dll");
    if (!m) { spdlog::info("menu: SKSE Menu Framework not loaded; settings via HairStrands.ini only"); return; }
    FnAddSectionItem add = nullptr;
    const bool ok = Resolve(m, "AddSectionItem", add) && Resolve(m, "igSliderFloat", g.slider) &&
                    Resolve(m, "igCheckbox", g.checkbox) && Resolve(m, "igButton", g.button) &&
                    Resolve(m, "igTextUnformatted", g.text) && Resolve(m, "igSeparatorText", g.separator) &&
                    Resolve(m, "igSameLine", g.sameLine) && Resolve(m, "igCollapsingHeader_TreeNodeFlags", g.collapsing) &&
                    Resolve(m, "igIsItemHovered", g.hovered, false) && Resolve(m, "igSetTooltip", g.tooltip, false);
    if (!ok) return;
    Resolve(m, "igRadioButton_Bool", g.radio, false);
    Resolve(m, "igBeginTabBar", g.beginTabs, false);
    Resolve(m, "igEndTabBar", g.endTabs, false);
    Resolve(m, "igBeginTabItem", g.beginTab, false);
    Resolve(m, "igEndTabItem", g.endTab, false);
    Resolve(m, "igSetNextItemWidth", g.width, false);
    Resolve(m, "igGetFontSize", g.fontSize, false);
    Resolve(m, "igTextWrapped", g.wrapped, false);
    auto ver = reinterpret_cast<FnApiVersion>(GetProcAddress(m, "GetMenuFrameworkAPIVersion"));
    add("Hair Strands/Settings", &Render);
    spdlog::info("menu: panel registered (SKSE Menu Framework API {}): Mod Control Panel > Hair Strands", ver ? ver() : 0u);
}

bool Consume(Pending& out) {
    std::lock_guard lock(g_mutex);
    if (!g_changed) return false;
    out.cfg = g_edit;
    g_changed = false;
    return true;
}

void Publish(const LiveStats& s) {
    std::lock_guard lock(g_mutex);
    g_stats = s;
}

}
