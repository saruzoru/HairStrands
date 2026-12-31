// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <cmath>

namespace hs::wet {
inline float DryRate(float dryTime, float dryGameHours, float timescale) {
    const float real = 1.0f / std::max(dryTime, 1.0f);
    if (!(dryGameHours > 0.0f) || !(timescale > 0.0f) || !std::isfinite(timescale)) return real;
    return std::max(real, timescale / 3600.0f / std::max(dryGameHours, 0.01f));
}

struct Clock {
    double ref = 0.0;
    double flow = 0.0;
    bool valid = false;
};
inline constexpr double kJumpHours = 0.05;
inline constexpr double kWindowHours = 0.25;
inline constexpr double kBackHours = 0.01;

inline double Feed(Clock& c, double hoursNow, double dt, double timescale) {
    if (!std::isfinite(hoursNow)) return 0.0;
    if (!c.valid) {
        c = {hoursNow, 0.0, true};
        return 0.0;
    }
    const double passed = hoursNow - c.ref;
    if (passed < -kBackHours) {
        c = {hoursNow, 0.0, true};
        return 0.0;
    }
    const double ts = (std::isfinite(timescale) && timescale > 0.0) ? timescale : 20.0;
    c.flow += std::clamp(std::isfinite(dt) ? dt : 0.0, 0.0, 5.0) * ts / 3600.0;
    const double skipped = passed - c.flow;
    if (skipped > kJumpHours) {
        c = {hoursNow, 0.0, true};
        return skipped;
    }

    if (skipped < 0.0) c.flow = passed;
    if (passed > kWindowHours) c = {hoursNow, 0.0, true};
    return 0.0;
}

inline float AfterSkip(float wet, double hours, float dryGameHours, float heatBoost, float rain, float rainCap,
                       float dryTime, float rainSoakTime) {
    if (!(hours > 0.0) || !(dryGameHours > 0.0f) || !std::isfinite(wet)) return wet;
    const double perHour = 1.0 / std::max(double(dryGameHours), 0.01);
    const double dry = hours * perHour * std::max(double(heatBoost), 1.0);
    double w = wet;
    if (rain > 0.02f) {
        const double cap = std::clamp(double(rainCap), 0.0, 1.0);
        if (w > cap) w = std::max(cap, w - dry * 0.65);
        else w = std::min(cap, w + hours * perHour * (std::max(double(dryTime), 1.0) / std::max(double(rainSoakTime), 1.0)) * rain);
    } else {
        w -= dry;
    }
    return float(std::clamp(w, 0.0, 1.0));
}

inline float TintPower(float c, float wet, float deepen, float darken) {
    const float e = 1.0f + std::max(deepen, 0.0f) * wet, k = 1.0f - darken * wet;
    c = std::max(c, 0.0f);
    return std::pow(std::min(c, 1.0f), e) * std::max(c, 1.0f) * k;
}
inline float TintScaleVanilla(float wet, float darkenVanilla) {
    return 1.0f - std::clamp(darkenVanilla, 0.0f, 0.9f) * std::clamp(wet, 0.0f, 1.0f);
}

inline constexpr float kDarkFade = 0.05f;

inline float WetShadowThreshold(float extraAmbient) {
    return kDarkFade + .12f * (1.f - std::clamp(extraAmbient, 0.f, 1.f));
}
inline float WetFade(float tint, float pass, float l, float extraAmbient = 1.f) {
    tint = std::clamp(tint, 0.05f, 1.0f);
    const float u = std::max(l, 0.0f) / WetShadowThreshold(extraAmbient), s = u * u / (1.0f + u * u);
    const float full = std::max(tint * pass, 1.0f / 9.0f);
    return (1.0f + (std::min(full, 1.0f) - 1.0f) * s) / tint;
}

inline float PartLight(float r, float g, float b, float light) {
    return 0.43f * (0.2126f * r + 0.7152f * g + 0.0722f * b) * std::max(light, 0.0f);
}

inline constexpr float kDryCurl = 1.2f;
inline float CurlAmount(float wetCurl, float wet, float curl) {
    const float w = std::isfinite(wet) ? std::clamp(wet, 0.0f, 1.0f) : 0.0f;
    const float k = std::isfinite(curl) ? std::clamp(curl, 0.0f, 1.0f) : 0.0f;
    return std::min(std::clamp(wetCurl, 0.0f, 3.0f) * w + kDryCurl * k, 3.0f);
}

inline constexpr float kCurlPtsPerTurn = 7.5f;
inline constexpr float kCurlTurnMax = 26.0f;
inline float CurlRadiusMax(float ds, float lam) {
    if (!(ds > 1e-4f) || !(lam > 1e-4f)) return 0.0f;
    const float h = std::sin(3.14159265f * std::min(ds / lam, 0.5f));
    const float s = std::sin(kCurlTurnMax * 0.5f * 3.14159265f / 180.0f);

    const float d = std::sqrt(std::max(h * h - s * s, 0.25f * h * h));
    return ds * s / (2.0f * h * d);
}

inline constexpr float kGreaseLook = 0.6f;
inline float LookWet(float wet, float grease) {
    const float w = std::isfinite(wet) ? std::clamp(wet, 0.0f, 1.0f) : 0.0f;
    const float g = std::isfinite(grease) ? kGreaseLook * std::clamp(grease, 0.0f, 1.0f) : 0.0f;
    if (!(g > 0.0f)) return w;
    return 1.0f - (1.0f - w) * (1.0f - g);
}

struct Lock {
    float gather = .5f, winding = .5f, escape = 0.f;

    static float ease(float x) {
        x = std::clamp(x, 0.f, 1.f);
        return x * x * (3.f - 2.f * x);
    }
    static float cap(float u) { return 1.f - ease((u - .24f) / .34f); }
    float closure(float u, float original, float grip) const {
        const float end = .92f + .075f * gather - .32f * escape;
        const float bundle = end * ease((u - .18f) / (.62f - .16f * gather));
        return original + (bundle - original) * grip;
    }
    float wave(float u) const {
        return .27f + (.64f + .55f * winding) * ease((u - .42f) / .55f);
    }
    float width(float u, float thin) const {
        const float loss = (.57f + .57f * gather + .65f * escape) * ease((u - .28f) / .40f)
                         + (.49f + .43f * winding) * ease((u - .63f) / .36f);
        return std::max(.16f, 1.f - thin * loss);
    }
};

struct CurlLoad {
    float size = 0.f, load = 0.f, release = 0.f, wave = 1.f;
    static CurlLoad forStyle(float style, float water, float wetCurl) {
        const float k = std::isfinite(style) ? std::clamp(style, 0.f, 1.f) : 0.f;
        const float damp = std::isfinite(water) ? Lock::ease(water) : 0.f;
        const float spring = std::isfinite(wetCurl) ? std::clamp(wetCurl, 0.f, 3.f) : 0.f;
        return {k * (.74f + .26f * k), damp, .40f + .30f * spring / (.8f + spring),
                1.f - Lock::ease(k / .82f)};
    }
    float radius(float along) const {
        return size * (1.f - load * (.80f - release * Lock::ease((along - .18f) / .76f)));
    }
    float unwind() const { return .105f * load; }
    float gather() const { return size * (1.f - .81f * load); }
};

}
