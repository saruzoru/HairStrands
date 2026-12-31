// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
namespace hsp::gpu {
inline constexpr char kMotionShader[] = R"(
cbuffer MVCB : register(b0) {
    row_major float4x4 VP;
    row_major float4x4 VPCur;
    row_major float4x4 VPPrev;
    float4 camPos;
    float4 prm;
    float4 depthLin;
    float4 dbg;
};
Buffer<float4> VertsCur : register(t0);
Buffer<float4> VertsPrev : register(t1);
Buffer<float2> UVs : register(t2);
Buffer<uint4> SkinIdx : register(t3);
Buffer<float4> SkinW : register(t4);
Buffer<float4> Bones : register(t5);
Texture2D Diffuse : register(t6);
Texture2D<float> SceneDepth : register(t7);
SamplerState Samp : register(s0);
float3 SkinP(float3 p, uint pt, uint rowBase) {
    const float4 q = float4(p, 1);
    if (dbg.w > 0) {
        const uint b = rowBase + ((uint)dbg.w - 1) * 3;
        return float3(dot(Bones[b], q), dot(Bones[b + 1], q), dot(Bones[b + 2], q));
    }
    const uint4 bi = SkinIdx[pt];
    const float4 w = SkinW[pt];
    float3 r = 0;
    [unroll] for (int k = 0; k < 4; ++k) {
        const uint b = rowBase + bi[k] * 3;
        r += w[k] * float3(dot(Bones[b], q), dot(Bones[b + 1], q), dot(Bones[b + 2], q));
    }
    return r;
}
struct VSOut {
    float4 pos : SV_Position;
    float4 cur : TEXCOORD0;
    float4 prev : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float vw : TEXCOORD3;
    float alpha : TEXCOORD4;
};
VSOut VS_MV(uint vid : SV_VertexID) {
    const uint pt = vid >> 1;
    const float3 wc = SkinP(VertsCur[vid].xyz, pt, 0);
    float3 previous = VertsPrev[vid].xyz;
    if (dbg.w > 0 && all(previous == VertsPrev[vid ^ 1].xyz)) previous = VertsCur[vid].xyz;
    const float3 wp = SkinP(previous, pt, (uint)dbg.z * 3);


    const float4 c0 = mul(float4(wc, 1), VP);
    const float pull = prm.z + 0.5 * depthLin.z * c0.w * c0.w;
    VSOut o;
    o.pos = mul(float4(wc + normalize(camPos.xyz - wc) * pull, 1), VP);
    o.cur = mul(float4(wc, 1), VPCur);
    o.prev = mul(float4(wp, 1), VPPrev);
    if (dbg.w > 0) {
        const uint packed = SkinIdx[vid * 7].x;
        o.uv = f16tof32(uint2(packed & 65535u, packed >> 16));
        o.alpha = (SkinIdx[vid * 7 + 3].x >> 24) / 255.0;
    } else {
        o.uv = UVs[vid];
        o.alpha = 1;
    }
    o.vw = o.pos.w;
    return o;
}
float2 PS_MV(VSOut i) : SV_Target {
    if (Diffuse.SampleBias(Samp, i.uv, prm.y).a * i.alpha <= prm.x) discard;

    const float d = SceneDepth.Load(int3(int2(i.pos.xy), 0));
    const float sceneW = depthLin.y / (d - depthLin.x);
    const float pull = prm.z + 0.5 * depthLin.z * i.vw * i.vw;
    if (!(abs(sceneW - (i.vw + pull)) <= prm.w + depthLin.z * i.vw * i.vw)) discard;
    if (depthLin.w > 0.5) return dbg.xy;
    return float2(-0.5, 0.5) * (i.cur.xy / i.cur.w - i.prev.xy / i.prev.w);
}
)";

inline constexpr char kCoatShader[] = R"(
cbuffer CB : register(b0) {
    row_major float4x4 VP;
    float4 camPos;
    float4 sunDir;
    float4 sunCol;
    float4 skyCol;
    float4 prm;
    float4 head;
    float4 film;
    float4 skyHue;
    float4 tintNow;
    float4 fade;
};
Buffer<float4> Verts : register(t0);
Buffer<float2> UVs : register(t1);
Buffer<uint4> SkinIdx : register(t2);
Buffer<float4> SkinW : register(t3);
Buffer<float4> Bones : register(t4);
Buffer<float> Coat : register(t5);
Texture2D Diffuse : register(t6);
Texture2D<float4> Scene : register(t7);
SamplerState Samp : register(s0);
float3 SkinP(float3 p, uint pt) {
    const uint4 bi = SkinIdx[pt];
    const float4 w = SkinW[pt];
    float3 r = 0;
    [unroll] for (int k = 0; k < 4; ++k) {
        const float4 q = float4(p, 1);
        r += w[k] * float3(dot(Bones[bi[k] * 3], q), dot(Bones[bi[k] * 3 + 1], q), dot(Bones[bi[k] * 3 + 2], q));
    }
    return r;
}
float3 Carrier(float4 v, uint b) {
    return float3(dot(Bones[b], v), dot(Bones[b+1], v), dot(Bones[b+2], v));
}
float3 AttrDirection(uint x, uint b) {
    float3 v = float3(x & 255, (x >> 8) & 255, (x >> 16) & 255) / 127.5 - 1.0;
    return normalize(Carrier(float4(v, 0), b) + float3(1e-6, 0, 0));
}
struct VSOut { float4 pos : SV_Position; float3 wp : TEXCOORD0; float3 T : TEXCOORD1; float2 uv : TEXCOORD2; float coat : TEXCOORD3; nointerpolation float seed : TEXCOORD4; float3 Nr : TEXCOORD5; float alpha : TEXCOORD6; float arc : TEXCOORD7; nointerpolation float fiber : TEXCOORD8; };
VSOut VS(uint vid : SV_VertexID) {
    const uint P = (uint)camPos.w;
    const uint pt = vid >> 1, j = pt % P;
    uint s = pt / P;
    VSOut o;
    float3 wp;
    if (fade.w > 0) {
        const uint b = (((uint)fade.w >> 8) - 1) * 3;
        s /= max(1u, (uint)fade.w & 255u);
        const uint packed = SkinIdx[vid * 7].x;
        o.uv = f16tof32(uint2(packed & 65535u, packed >> 16));
        o.Nr = AttrDirection(SkinIdx[vid * 7 + 1].x, b);
        o.T = AttrDirection(SkinIdx[vid * 7 + 2].x, b);
        o.alpha = (SkinIdx[vid * 7 + 3].x >> 24) / 255.0;
        wp = Carrier(float4(Verts[vid].xyz, 1), b);
    } else {
        wp = SkinP(Verts[vid].xyz, pt);
        const uint pn = (j + 1 < P) ? pt + 1 : pt - 1;
        const float3 c0 = SkinP(0.5 * (Verts[pt * 2].xyz + Verts[pt * 2 + 1].xyz), pt);
        const float3 c1 = SkinP(0.5 * (Verts[pn * 2].xyz + Verts[pn * 2 + 1].xyz), pn);
        o.T = normalize(((j + 1 < P) ? c1 - c0 : c0 - c1) + float3(1e-6, 0, 0));
        const float3 other = SkinP(Verts[vid ^ 1].xyz, pt);
        o.Nr = normalize(cross(o.T, other - wp) + float3(0, 0, 1e-6));
        o.uv = UVs[vid];
        o.alpha = 1;
    }
    const float3 V = normalize(camPos.xyz - wp);
    wp += V * prm.w;
    o.pos = mul(float4(wp, 1), VP);
    o.wp = wp; o.coat = Coat[s];

    const float sid = prm.z > 0.5 ? Coat[(uint)prm.z + s] : float(s);
    o.seed = frac(sin(sid * 12.9898) * 43758.5453);
    o.arc = float(j) / float(max(2u,P)-1u);
    uint member = (pt / P) % max(1u, (uint)fade.w & 255u);
    o.fiber = frac(o.seed * 7.417 + .61803399 * member);
    return o;
}


float wetReflection(VSOut i) {
    if (fade.w <= 0) return 0.35 + 0.65 * i.seed;
    float patch = sin(6.2831853 * (i.seed + .27*i.fiber + i.arc * (1.44 + 1.81*i.seed)));
    float glint = smoothstep(.42,.86,i.seed);
    float fiberMask = smoothstep(.39,.94,i.fiber);
    return .034 + .10*glint + (.21+.79*glint)*fiberMask*(.23+1.17*smoothstep(-.44,.80,patch));
}





float4 PS(VSOut i) : SV_Target {
    if (i.coat <= 0.002) discard;
    if (Diffuse.Sample(Samp, i.uv).a * i.alpha < prm.y) discard;
    const float3 V = normalize(camPos.xyz - i.wp);
    if (dot(i.wp - head.xyz, normalize(camPos.xyz - head.xyz)) < -head.w) discard;
    const float3 T = normalize(i.T);
    float3 Nh = i.wp - head.xyz;
    Nh = normalize(Nh - T * dot(Nh, T) + float3(0, 0, 1e-5));
    float3 Nr = normalize(i.Nr);
    Nr = dot(Nr, V) < 0 ? -Nr : Nr;
    const float3 N = normalize(lerp(Nh, Nr, 0.35));
    const float3 L = sunDir.xyz;
    const float3 H = normalize(L + V);
    const float NoH = saturate(dot(N, H)), NoL = saturate(dot(N, L)), VoH = saturate(dot(V, H));
    const float F = saturate((0.04 + 0.96 * pow(1 - VoH, 5)) / 0.04) * 0.25;
    const float band = pow(NoH, prm.x * (fade.w>0 ? 1.65 : 1.0)) * NoL * sunDir.w;
    const float glint = wetReflection(i);
    const float3 tint = sunCol.rgb / max(max(sunCol.r, sunCol.g), max(sunCol.b, 1e-3));


    const float3 darken = (1.0 - skyCol.w * i.coat) * pow(max(skyCol.rgb, 0.05), 0.6 * i.coat);
    const float3 lift = 1.0 + tint * (sunCol.w * i.coat * band * F * glint * 24.0);
    return float4(darken * lift, 1);
}






float4 PSFilm(VSOut i) : SV_Target {
    if (i.coat <= 0.002) discard;
    const float4 tex = Diffuse.Sample(Samp, i.uv);
    if (tex.a * i.alpha < prm.y) discard;
    if (dot(i.wp - head.xyz, normalize(camPos.xyz - head.xyz)) < -head.w) discard;
    const float4 sc = Scene.Load(int3(int2(i.pos.xy) - int2(film.xy), 0));
    const float3 V = normalize(camPos.xyz - i.wp);
    const float3 T = normalize(i.T);
    float3 Nh = i.wp - head.xyz;
    Nh = normalize(Nh - T * dot(Nh, T) + float3(0, 0, 1e-5));

    const float3 lw = float3(0.2126, 0.7152, 0.0722);
    const float lumS = max(dot(sc.rgb, lw), 0.0);
    const float lumA = max(dot(pow(max(tex.rgb * tintNow.rgb, 1e-4), skyHue.w), lw), 0.003);
    const float light = min(lumS / lumA, lumS * 60.0);

    const float3 L = sunDir.xyz;
    const float3 Hs = normalize(L + V);
    const float tilt = fade.w>0 ? (i.seed-.5)*.155 + (i.fiber-.5)*.09 : 0;
    const float th = dot(T, Hs) + tilt;
    const float sinS = sqrt(saturate(1.0 - th * th));
    const float F0 = tintNow.w;
    const float Fs = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, Hs)), 5.0);
    const float wrapL = saturate(dot(Nh, L) * 0.7 + 0.3);
    const float sharp = prm.x * (fade.w>0 ? 1.96 : 1.0);
    const float sunSpec = (sharp + 2.0) / 6.2831853 * pow(sinS, sharp) * wrapL * Fs * sunDir.w;

    const float3 Hk = normalize(float3(0, 0, 1) + V);
    const float tk = dot(T, Hk);
    const float sinK = sqrt(saturate(1.0 - tk * tk));
    const float Fk = F0 + (1.0 - F0) * pow(1.0 - saturate(dot(V, Hk)), 5.0);
    const float skyVis = saturate(Nh.z * 0.6 + 0.4);
    const float skySpec = (prm.x * 0.25 + 2.0) / 6.2831853 * pow(sinK, sharp * 0.25) * skyVis * Fk * film.w;
    const float glint = wetReflection(i);
    const float3 sunTint = sunCol.rgb / max(max(sunCol.r, sunCol.g), max(sunCol.b, 1e-3));


    float horizon = 0;
    if (fade.w>0) {
        float tv = dot(V,T);
        float broadside = saturate(1-tv*tv);
        float exposure = saturate(.40+.40*dot(Nh,V)+.20*dot(Nh,L));
        float drop = smoothstep(.22,.86,abs(T.z));
        float filament = smoothstep(.60,.94,i.fiber) * smoothstep(.26,.84,i.seed);
        horizon = F0 * (1.20+(4.4+9*filament)*drop) * exposure * broadside * broadside * (.16+.84*sunDir.w);
    }
    float3 add = light * i.coat * film.z * glint * (sunTint * sunSpec + skyHue.rgb * skySpec + lerp(1,skyHue.rgb,.42)*horizon);
    add = min(add, light * 1.5);
    float3 darken = (1.0 - skyCol.w * i.coat) * pow(max(skyCol.rgb, 0.05), 0.6 * i.coat);
    if (fade.y > 0) {
        const float u = lumS / (fade.x * fade.y);
        darken = lerp(1.0, min(max(darken * fade.x, fade.z), 1.0), u * u / (1.0 + u * u)) / fade.x;
    }
    return float4(sc.rgb * darken + add, sc.a);
}
)";
}
