// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "gpu_fibers.h"
#include "strand_sim.h"
#include <span>

namespace hsp::gpu {
inline hs::V3 TransformPoint(const Joint& a, const hs::V3& p) {
    const auto row = [&](unsigned i){return a.m[i][0]*p.x+a.m[i][1]*p.y+a.m[i][2]*p.z+a.m[i][3];};
    return {row(0),row(1),row(2)};
}

inline unsigned ScalpGroups(std::span<Seed> seeds, unsigned samples, const Joint& head,
                            std::span<const hs::V3> rest) {
    if (samples < 2 || seeds.size() != rest.size() || seeds.size() % samples) return 0;
    const auto count=unsigned(seeds.size()/samples);
    unsigned free=0, scalp=0;
    for (unsigned s=0;s<count;++s) {
        const auto root=s*samples;
        float radius=0, low=1000, high=-1000;
        for (unsigned j=0;j<samples;++j) {
            const auto p=TransformPoint(head,rest[root+j]);
            const float x=p.x/7.f,y=p.y/8.f,z=(p.z-3.f)/8.f;
            const float r=x*x+y*y+z*z;
            if (!std::isfinite(r)) { radius=1000; break; }
            radius=std::max(radius,r);
            low=std::min(low,p.z);
            high=std::max(high,p.z);
        }

        const bool close=radius<1.37f*1.37f && low>-4.2f && high>1.f;
        auto& bits=seeds[root].normal[3];
        bits=float((uint32_t(bits)&7u) | (close?8u:0u) | ((close?scalp++:free++)<<4));
    }
    return scalp;
}

inline Joint FollowSolvedPose(const Joint& live,const Joint& solved,const hs::V3& pivot,float hold) {
    if (!(hold>0.f)) return live;
    if (hold>=1.f) return solved;
    const auto mix=[&](hs::V3 a,hs::V3 b){return a+(b-a)*hold;};
    const auto col=[](const Joint& v,int i)->hs::V3{return {v.m[0][i],v.m[1][i],v.m[2][i]};};
    const auto cross=[](hs::V3 a,hs::V3 b)->hs::V3{return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};};
    const hs::V3 start=col(live,0),end=col(solved,0);
    const float scale=hs::len(start)*(1.f-hold)+hs::len(end)*hold;
    hs::V3 x=mix(start,end),y=mix(col(live,1),col(solved,1));
    const auto safe=hold>.5f?solved:live;
    const float lx=hs::len(x);
    if (!(lx>.00001f && scale>.00001f && scale<100.f))return safe;
    x*=1.f/lx;
    y-=x*hs::dot(x,y);
    const float ly=hs::len(y);
    if (!(ly>.00001f))return safe;
    y*=1.f/ly;
    const auto z=cross(x,y);
    const hs::V3 ax=x*scale,ay=y*scale,az=z*scale;
    const hs::V3 t=mix(TransformPoint(live,pivot),TransformPoint(solved,pivot))
        -ax*pivot.x-ay*pivot.y-az*pivot.z;
    if (!hs::finite(t))return safe;
    return {{{ax.x,ay.x,az.x,t.x},{ax.y,ay.y,az.y,t.y},{ax.z,ay.z,az.z,t.z}}};
}
}
