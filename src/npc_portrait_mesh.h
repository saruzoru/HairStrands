// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <array>
#include <memory>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace hsp::portrait {
struct Point {
    float x{}, y{}, z{};
};
struct Texture {
    int width{}, height{};
    std::vector<std::uint32_t> rgba;
};
struct Surface {
    std::string name;
    enum Kind { Skin, Eye, Brow, Mouth, Beard, Hair, Other } kind = Other;
    std::vector<Point> vertices;
    std::vector<Point> normals;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    std::vector<std::uint32_t> colors;
    std::vector<std::array<float,2>> uv;
    std::array<std::string,9> paths;
    std::shared_ptr<const Texture> diffuse, normal, detail, tint;
};
struct Guide {
    std::vector<Point> points;
};
struct Mesh {
    std::vector<Surface> surfaces;
    std::vector<Guide> guides;
};
bool LoadFace(std::span<const std::uint8_t> data, Mesh& out);
bool LoadHair(std::span<const std::uint8_t> data, Mesh& out);
}
