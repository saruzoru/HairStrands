// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <array>
#include <cstdint>
#include <memory>

namespace hsp::portrait {
struct Mesh;

struct View {
    std::shared_ptr<const Mesh> mesh;
    std::uint64_t token{};
    std::array<float, 5> style{};
    std::array<float, 3> hairTint{0.38f, 0.25f, 0.16f};
    std::array<float, 3> skinTint{0.73f, 0.54f, 0.42f};
    float yaw = 135.f;
};

[[nodiscard]] bool Draw(const View&, float width, float height) noexcept;
}
