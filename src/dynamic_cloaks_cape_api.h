// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <stdint.h>

#define DC_CAPE_API_VERSION 1u

#define DC_CAPE_SHEET 1u
#define DC_CAPE_CLOTH 2u

#define DC_CAPE_LIVE_SHOULDERS 4u

typedef struct DCCapeInfo {
    uint32_t size;
    uint32_t apiVersion;
    uint32_t capeCount;
    uint32_t vertexCount;
    uint32_t indexCount;
    uint32_t meshSerial;
    uint32_t frameSerial;
    uint32_t flags;
    float ageSeconds;
    float stepSeconds;
    float wetness;
    float refToSpine2[12];

    float refToWorld[12];
} DCCapeInfo;

typedef uint32_t(__cdecl* DCCapeApiVersionFn)(void);

typedef int32_t(__cdecl* DCGetCapeFn)(uint32_t formId, uint32_t index, DCCapeInfo* info, float* positions, uint32_t maxVertices,
                                      uint32_t* indices, uint32_t maxIndices);

typedef int32_t(__cdecl* DCIsCapeShapeFn)(uint32_t formId, const void* geometry);
