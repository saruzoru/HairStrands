// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "strand_hang.h"
#include "strand_sim.h"

#include <cstdint>
#include <vector>

namespace hs::split {
inline constexpr uint32_t kMaxParts = 4;
inline constexpr uint8_t  kWhole = 255;

inline bool second(uint32_t parts, uint32_t k) { return parts > 2 && (k & 1) != 0; }
inline uint32_t leader(uint32_t parts, uint32_t k) { return second(parts, k) ? k - 1 : k; }

struct Settings {
    int parts = 1;
    float distance = 260.0f;
    bool npc = false;
    static Settings fromEnvironment();
};

struct Look {
    int forkRibbon = 4;
    float cardNear = 1.5f;
    float waveSide = 0.05f, waveDepth = 0.05f, leanDepth = 0.08f, wavePow = 0.7f;
    float turnsMin = 0.35f, turnsSpan = 0.5f;
    float strengthMin = 0.7f, strengthSpan = 0.8f;
    float lengthOne = 7.0f;
    float spreadLeast = 0.5f, spreadMost = 1.8f, turnsMost = 2.0f;
    float fan = 0.055f, fanPow = 2.0f, fanLong = 18.0f;

    float fanSide = 0.6f, fanStray = 0.4f, fanDepth = 0.6f;

    float fanMost = 0.9f;
    float forkShort = 2.0f;

    float tip = 0.5f;
    float lossBase = 0.16f, lossVar = 0.39f, lossLeast = 0.1f;
    float shortest = 3.2f;
    float ramp = 0.3f, wider = 0.4f;
    float fill = 1.0f;

    float fillEnd = 0.65f, fillFrom = 0.4f;

    float endLong = 0.18f, endPow = 0.6f;
    float curlPhase = 0.04f, curlRadius = 0.12f;
    float apart = 0.5f;
    float minPixels = 0.75f;

    float allMost = 1.4f;

    float widthAt = 0.85f;
    float pxNone = 0.02f, pxAll = 0.12f;
    float openSeconds = 1.0f, quickSeconds = 0.3f;
    static Look quiet();
};

enum class Why : uint8_t { splits, off, notDrawn, reversed, noFreedom, braid, shell, tooShort, endNotFree, noFork, count };
const char* text(Why why);

struct Carriers {
    uint32_t n = 0, rows = 0, parts = 0;
    std::vector<uint32_t> strand;
    std::vector<uint8_t> nth;
    std::vector<uint8_t> fork;
    std::vector<uint8_t> end;
    std::vector<uint8_t> held;

    std::vector<Why> why;
    std::vector<float> rank;
    std::vector<uint8_t> longest;
    std::vector<float> below;

    std::vector<float> t;
    std::vector<float> rise;
    std::vector<float> along;

    std::vector<float> left;
    std::vector<float> of;

    std::vector<float> share;

    std::vector<float> side, depth;

    std::vector<V3> spread;

    std::vector<float> ownEnd;
    std::vector<uint8_t> lastTouch;
    float width = 0.0f;

    uint32_t planned = 0, revision = 0;
};

struct PartNumbers {
    std::vector<float> kScale, iScale;

    std::vector<uint32_t> freq;
    std::vector<float> phase;
    std::vector<float> curlPhase, curlRadius;
};

float hash01(uint64_t x);
float unit(uint32_t strand, uint32_t nth, uint32_t part, uint32_t what);

struct Sliders { float uneven = 0.0f, thin = 0.0f; };

void planMain(const StrandSim& sim, const HangEval& evaluated, const std::vector<V3>& keptCards, int parts, const Look& look,
              Carriers& out, PartNumbers& numbers);

void planRibbons(const StrandSim& sim, const Hang& hang, uint32_t addedPart, int parts, const Look& look, Carriers& out,
                 PartNumbers& numbers);

void tablesMain(const StrandSim& sim, const Sliders& sliders, const Look& look, Carriers& io);
void tablesRibbons(const Hang& hang, uint32_t addedPart, const Sliders& sliders, const Look& look, Carriers& io);

struct Sight {
    float distance = 0.0f;
    float focal = 0.0f;
    float zoom = 1.0f;
    float width = 0.0f;
    float limit = 260.0f;
    float time = 1.0f;
    bool raceMenu = false;
};

struct Opening {
    std::vector<float> clockF, clockM;
    std::vector<float> f, m;
    uint32_t open = 0;
    float used = 0.0f;
    void reset(size_t strands);

    void step(float realSeconds, const std::vector<float>& rank, int parts, const Sight& sight, const Look& look,
              const uint8_t* may = nullptr, const uint8_t* seen = nullptr);

    bool runs(size_t strand) const { return strand < f.size() && (f[strand] > 0.0f || (state_[strand] & 8)); }
    bool runsSecond(size_t strand) const { return strand < m.size() && (m[strand] > 0.0f || (state_[strand] & 16)); }

private:
    std::vector<uint8_t> state_;
    float seen_ = 0.0f;
};

void drawsNow(const StrandSim& sim, const std::vector<uint8_t>* cuts, std::vector<uint8_t>& out);
void drawsNow(const Hang& hang, std::vector<uint8_t>& out);

struct OpenParts {
    std::vector<uint32_t> list;
    void reserve(const Carriers& c) { list.reserve(size_t(c.n) * c.parts); }
    void fill(const Carriers& c, const Opening& opening, const uint8_t* draws = nullptr);
};

uint32_t moveOver(Carriers& now, PartNumbers& nowNumbers, const Carriers& next, const PartNumbers& nextNumbers,
                  const Opening& opening, const uint8_t* draws, const uint8_t* seen, uint8_t* may);

struct WidthsInUse {
    std::vector<float> of;
    uint32_t revision = 0;
    void reset() { of.clear(); }

    void step(float realSeconds, const Carriers& now, const Look& look, const uint8_t* draws = nullptr,
              const uint8_t* seen = nullptr);

private:
    std::vector<float> from_;
    std::vector<float> clock_;
    std::vector<uint32_t> has_;
    uint32_t tables_ = 0;
};

}
