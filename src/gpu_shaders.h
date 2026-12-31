// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
namespace hsp::gpu {
inline constexpr char kFibers[]=R"HAIR(
struct Joint { float4 x; float4 y; float4 z; };
struct Seed { uint4 joint; float4 weights; float4 uv; float4 normal; uint2 colors; float clearance; float soak; float4 wisp; };
struct Anchor { float3 pos; float clearance; float3 edge; uint color0; float4 uv; float3 norm; uint color1; float4 wisp; };
struct Hair { float3 pos; float halfwidth; float3 tan; float turn; float3 side; float along; float4 uv; };
cbuffer Frame : register(b0) {
    uint4 counts;
    uint4 flags;
    float4 eye;
    float4 lamp;
    Joint toSkin;
    float wet;
    uint extension;
    uint helmet;
    uint joined;
    uint strandMaterial;
    float flyaway;
    float messiness;
    float coarseness;
    float classicGrain;
    float atlasMean;
    float lengthWaves;
    uint scalpGuides;
    float3 keyLight;
    float sheenStrength;
    float highlightStrength;
    float lusterStrength;
    float rimStrength;
    uint sunChroma;
}
float4 gridBox() { return extension==1 ? float4(-36,-36,-60,80.0/72.0) : float4(-16,-16,-16,2.5); }
StructuredBuffer<float4> verts:register(t0);
StructuredBuffer<Seed> seeds:register(t1);
StructuredBuffer<Joint> bones:register(t2);
StructuredBuffer<Anchor> src:register(t3);
StructuredBuffer<Hair> cache:register(t4);
Texture3D<uint> mass:register(t5);
Texture3D<float> atten:register(t6);
StructuredBuffer<uint> liveAttr:register(t7);
Texture2D<float4> sourceMap:register(t8);
SamplerState field:register(s0);
RWStructuredBuffer<Anchor> posed:register(u0);
RWStructuredBuffer<Hair> dst:register(u1);
RWTexture3D<uint> volume:register(u2);
RWTexture3D<float> attenOut:register(u3);
RWByteAddressBuffer posStream:register(u4);
RWByteAddressBuffer attrStream:register(u5);
RWByteAddressBuffer triStream:register(u6);
float3 apply(Joint a,float3 p,float w) {
    float4 q=float4(p,w);
    return float3(dot(a.x,q),dot(a.y,q),dot(a.z,q));
}
float4 unpack4(uint x) { return float4(x&255u,(x>>8)&255u,(x>>16)&255u,x>>24)/255.0; }
float2 unpackUv(uint x) { return f16tof32(uint2(x&65535u,x>>16)); }
[numthreads(64,1,1)]
void Skin(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;
    if(i>=counts.x*counts.y)return;
    Seed s=seeds[i];
    if(extension!=0) {
        uint a=i*14;
        s.uv=float4(unpackUv(liveAttr[a]),unpackUv(liveAttr[a+7]));
        s.normal.xyz=unpack4(liveAttr[a+1]).xyz*2-1;
        s.colors=uint2(liveAttr[a+3],liveAttr[a+10]);
    }
    float3 x=verts[2*i].xyz,y=verts[2*i+1].xyz;
    float3 mid=.5*(x+y),e=.5*(y-x);
    float3 p=0,d=0,n=0,wisp=0;
    [unroll] for(uint a=0;a<4;a++) if(s.weights[a]>0) {
        Joint bone=bones[s.joint[a]];
        p+=s.weights[a]*apply(bone,mid,1);
        d+=s.weights[a]*apply(bone,e,0);
        n+=s.weights[a]*apply(bone,s.normal.xyz,0);
        wisp+=s.weights[a]*apply(bone,s.wisp.xyz,0);
    }
    Anchor o=(Anchor)0;
    o.pos=p;o.edge=d;o.uv=s.uv;o.norm=n;
    o.clearance=s.clearance;
    o.color0=s.colors.x;o.color1=s.colors.y;
    o.wisp=extension==1?s.wisp:float4(wisp,s.wisp.w);
    posed[i]=o;
}
float3 unit(float3 a,float3 b) { return dot(a,a)>1e-12 ? a*rsqrt(dot(a,a)) : b; }
float hash(uint a) {
    a ^= a>>16; a *= 0x7feb352d; a ^= a>>15; a *= 0x846ca68b; a ^= a>>16;
    return (a&0xffffffu)*(1.0/16777216.0);
}
float3 at(uint s,int i) { return src[s*counts.y + clamp(i,0,(int)counts.y-1)].pos; }
bool visible(uint k){float3 e=src[k].edge;return dot(e,e)>1e-12;}


float3 roundKnot(float3 a,float3 b,float3 c,float row,float visibleRoom) {
    float3 u=b-a,v=c-b;
    float m2=min(dot(u,u),dot(v,v));
    float corner=1-dot(u,v)*rsqrt(max(dot(u,u)*dot(v,v),1e-10));
    float gate=smoothstep(.035,.36,corner)*(1-smoothstep(.94,1.5,corner));
    float start=extension?.15:.10;
    float weight=visibleRoom*gate*smoothstep(start,start+.23,row)*(1-saturate(wet));
    if(joined && !extension)weight*=1-smoothstep(.64,.94,row);
    float3 offset=(v-u)*.124;
    float limit=min(extension?.046:.011,.031*m2);
    return b+offset*(weight*sqrt(saturate(limit/max(dot(offset,offset),1e-10))));
}
void curve(uint s, float t, out float3 p, out float3 tangent, out float4 uv, out float allow, out float width, out float room) {
    float q=t*(counts.y-1);
    int i=min((int)q,(int)counts.y-2);
    float f=q-i;
    float3 a=at(s,i-1), b=at(s,i), c=at(s,i+1), d=at(s,i+2);
    float3 m=0.5*(c-a), n=0.5*(d-b);
    uint k=s*counts.y+i;
    bool cutA=i>0 && !visible(k-min(k,1u));
    bool cutD=i<int(counts.y)-2 && !visible(min(k+2,counts.x*counts.y-1));
    bool span=visible(k)&&visible(k+1);
    if(i==0 || cutA) m=c-b;
    if(i==int(counts.y)-2 || cutD) n=c-b;
    if(!span)m=n=c-b;
    room=span?(cutA?smoothstep(0,1,f):1)*(cutD?1-smoothstep(0,1,f):1):0;
    float maxSlope2=4*dot(c-b,c-b);
    m*=sqrt(saturate(maxSlope2/max(dot(m,m),1e-12)));
    n*=sqrt(saturate(maxSlope2/max(dot(n,n),1e-12)));
    allow=lerp(src[k].clearance,src[k+1].clearance,f);
    if(helmet!=0 && allow<.98) {
        m=lerp(c-b,m,allow);n=lerp(c-b,n,allow);
    }

    width=visible(k+uint(f>=.5)) ? lerp(length(src[k].edge),length(src[k+1].edge),f) : 0;


    if(counts.y>=5 && counts.w>counts.y && !helmet && extension<2 && span) {
        float3 orig=b;
        float step=1.0/(counts.y-1);
        if(i>0 && !cutA)b=roundKnot(a,b,c,i*step,saturate(src[k].clearance));
        if(i<int(counts.y)-2 && !cutD)c=roundKnot(orig,c,d,(i+1)*step,saturate(src[k+1].clearance));
    }
    float3 A=2*(b-c)+m+n, B=3*(c-b)-2*m-n;
    p=counts.w>counts.y ? b+f*(m+f*(B+f*A)) : lerp(b,c,f);
    tangent=unit(counts.w>counts.y ? m+f*(2*B+3*f*A) : lerp(m,n,f),unit(c-b,float3(0,0,-1)));
    uv=lerp(src[k].uv,src[k+1].uv,f);
}
)HAIR"
R"HAIR(


bool stray(uint j,uint seed) {
    if(helmet||extension>=2||j==0)return false;
    float chance=extension==1?(j==1?.039:.014):j==2?.083:j>2?.011:0;
    float fraction=clamp(flyaway,0,.5);
    return hash(seed+313)<chance*min(10.0*fraction,.50+5.0*fraction);
}
[numthreads(64,1,1)]
void Build(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x;
    if(id>=counts.z) return;
    uint s=flags.x ? id/(flags.x+1) : id;
    uint j=flags.x ? id%(flags.x+1) : 0;
    float4 parent=src[s*counts.y].wisp;
    bool attached=extension==1 && parent.x>=1;
    uint identity=attached?(uint)parent.x-1u:s;
    uint seed=5393*(identity*13+j)+163;
    float r0=hash(seed), r1=hash(seed+37), r2=hash(seed+113), r3=hash(seed+179);
    bool page=extension==3;
    bool outer=j>2 && r3>.76;
    bool freeHair=stray(j,seed);
    float grit=saturate(coarseness);
    float dry=(!helmet && extension<2)?1-saturate(wet):0;
    float shorten=lerp((outer?.125:.064)*r0*r0,(outer?.14:.095)*r0*(.31+.69*r0),dry);
    float lengthScale=j && joined==0 && !page ? 1-shorten : 1;
    float angle=(j*2.39996323+hash(identity*509+7307)*6.2831853+0.35*(r1-0.5));
    float patchWet=saturate(seeds[s*counts.y].soak);
    float damp=saturate(wet)*(.76+.24*patchWet);
    float group=extension&&!attached?hash(s*113u+7u)*2-1:parent.w;
    float breadth=hash(asuint(group)+458u);
    float lean=hash(asuint(group)+71109u)*2-1;
    float cling=damp*(.86+.14*breadth);
    float radius=extension>=2 ? .060 : extension==1 ? .143 : outer ? .295 : .225;
    float spread=j ? radius*sqrt(0.035+0.95*frac((j-1)*.61803399+.14*r3))*(1-.81*cling) : 0;
    float3 lastE=0, lastT=float3(0,0,1), lastB=float3(0,1,0);
    float floorW=lerp(extension>=2?.20:outer?.215:.33,freeHair?.435:outer?.315:j?.31:.36,dry);
    float wetFloor=extension>=2?.17:j?.205+.053*breadth:.295;
    floorW=lerp(floorW,wetFloor,damp)*eye.w;
    float lodWidth=extension ? 1 : clamp(sqrt(8.0/(1+flags.x)),.78,1.55);
    float maxw=lamp.w*lodWidth*(extension!=0?1:j==0?1.52:j<3?1.26:outer?.92:1.09);
    maxw*=lerp(1,freeHair?.54:j?.90+(.075+.36*grit)*(r1-.5):1,dry);
    float u=frac(hash(identity*887+9)+j*.61803399);
    float twist=j ? (r3-.5)*.23*(1-.38*damp) : 0;
    float3 authored=src[s*counts.y].norm;
    float3 root=src[s*counts.y].pos;
    float3 mid=src[s*counts.y+counts.y/2].pos;
    float run=length(mid-root)+length(src[(s+1)*counts.y-1].pos-mid);


    float shaft=extension==1 && flags.y && dry>0 ? length(src[s*counts.y+counts.y/2].edge) : 0;
    float scale=saturate(run*.085)*saturate((counts.w-1)*.14);
    float style=dry*saturate(messiness/.71);
    float phase=group*3.14159;
    float turns=min(.20*(counts.w-1),extension?1.32+.42*group:.84+.22*group+.14*lean);
    float bias=group*(.31+.33*grit)*lean;
    float3 rootNormal=unit(root,authored);
    float rootRadius=max(1,length(root));
    float frameWeight=1;
    uint start=0, endRow=0;
    [loop] for(uint k=0;k<counts.w;k++) {
        float f=float(k)/(counts.w-1);
        float t=f*lengthScale;
        float3 p,T;float4 uv;float allow,width,room=0;
        if(page) {
            uint base=s*counts.y, row=base+k;
            if(!visible(row)) {
                Hair gap=(Hair)0;
                gap.pos=src[row].pos;gap.uv=src[row].uv;gap.along=t;
                gap.tan=float3(0,0,-1);gap.side=float3(1,0,0);
                dst[id*counts.w+k]=gap;
                continue;
            }
            if(k==0 || k>endRow) {
                start=k;endRow=k;
                [loop] while(endRow+1<counts.y) {
                    if(!visible(base+endRow+1))break;
                    ++endRow;
                }
                authored=src[row].norm;lastE=0;
                rootNormal=unit(src[row].pos,authored);
                rootRadius=max(1,length(src[row].pos));
            }
            f=float(k-start)/max(1u,endRow-start);
            p=src[row].pos;uv=src[row].uv;allow=src[row].clearance;
            width=length(src[row].edge);
            T=unit(src[row+uint(k<endRow)].pos-src[row-uint(k>start)].pos,float3(0,0,-1));
        } else {
            curve(s,t,p,T,uv,allow,width,room);
        }
        float tipShare=shaft>1e-5 ? dry*smoothstep(.48,.78,f) : 0;
        float tipWidth=saturate(width/max(shaft,1e-5));


        float wetFree=0,wetRoot=0;
        if(!helmet && extension<2){
            float base=attached?parent.y:0;
            float crown=smoothstep(-4.0,1.75,p.z);
            float scalp=crown*(1-smoothstep(.14,.54,lerp(base,1,f)));
            wetRoot=cling*scalp;
            wetFree=cling*(1-scalp)*smoothstep(extension?.12:.34,extension?.74:.83,f);
        }
        float3 B;
        if(k==start){
            float3 ortho=abs(T.z)<.85?float3(0,0,1):float3(0,1,0);
            float3 axis=cross(T,authored);
            frameWeight=smoothstep(.0001,.033,dot(axis,axis));
            B=unit(axis,unit(cross(T,ortho),float3(1,0,0)));
        } else {
            float3 h=lastT+T;
            frameWeight=min(frameWeight,smoothstep(.0001,.035,dot(h,h)));
            B=unit(lastB-h*(2*dot(h,lastB)/max(1e-6,dot(h,h))),lastB);
        }
        lastB=B; lastT=T;
        float curlTurn=0;
        if(j) {
            float a=angle+(r2-.5)*1.4*f;
            float3 off=cos(a)*B+sin(a)*cross(B,T);
            float fan=.49+.61*smoothstep(0,.56,f);
            if(!outer)fan*=1-.47*smoothstep(.61,1,f);
            if(joined!=0)fan*=extension==1||page?smoothstep(0,.18,f):1-.90*smoothstep(.82,1,f);


            float3 rad=unit(p,rootNormal);
            float3 projection=rad-T*dot(rad,T);
            float confidence=smoothstep(.009,.17,dot(projection,projection));
            float3 normal=unit(projection,cross(B,T));
            float3 curlN=lerp(cross(B,T)*frameWeight,normal,confidence);
            float3 across=cross(T,curlN);
            float reachRatio=length(p)/rootRadius;
            float protect=confidence*(1-smoothstep(.90,1.38,reachRatio));


            float face=smoothstep(0,.47,rad.y)*(1-smoothstep(.22,.76,rad.z))*
                       (1-smoothstep(1.06,1.58,reachRatio));
            off-=normal*min(0,dot(off,normal))*protect;
            float excursion=spread*fan*allow*frameWeight*(1-.56*face*dry);
            excursion*=1-.52*tipShare*(1-tipWidth);
            excursion*=(1+1.25*wetRoot)*(1-wetFree*(.32+.33*breadth));
            if(!helmet && extension<2) {


                float tail=room*(1-face)*smoothstep(.54,.96,f);
                if(joined&&!extension)tail*=1-smoothstep(.68,.96,f);
                excursion*=1+cling*tail*(freeHair?.27:outer?.13:0);
            }
            if(helmet!=0||page)excursion=min(excursion,width*(extension>=2?.48:1.35));
            else excursion=lerp(min(excursion,width*.65),excursion,room);
            float loose=dry*room*allow*scale*smoothstep(.015,.20,f)*(1-face);
            if(joined&&!extension)loose*=1-smoothstep(.67,.96,f);
            float gather=freeHair?0:outer?.24:1;


            float ribbon=style*room*smoothstep(.09,.54,f)*(1-face);
            float fanWidth=lerp(1,.81+.48*breadth+.11*smoothstep(.64,.94,f),ribbon);
            if(extension==1&&!freeHair)
                fanWidth*=1-ribbon*(.16+.22*grit)*(.62+.38*breadth);
            p+=off*excursion*(1-.30*loose*gather)*fanWidth;
            if(!extension && !helmet && !outer && width>0) {
                float pointAt=t*(counts.y-1);
                uint r=s*counts.y+min((uint)pointAt,counts.y-2);
                float3 pull=lerp(src[r].wisp.xyz,src[r+1].wisp.xyz,pointAt-min((uint)pointAt,counts.y-2));
                pull-=T*dot(pull,T);
                pull-=normal*min(0,dot(pull,normal))*protect;
                float lock=smoothstep(.09,.78,f)*allow*(1-.97*damp)*room*(1-face);
                if(joined)lock*=1-smoothstep(.76,1,f);
                float limit=.15+.105*smoothstep(.22,.85,f);
                float inv=rsqrt(max(dot(pull,pull),1e-8));
                float original=min(.48,limit*inv)*lock;
                float pullShare=lerp(.61,.70-.20*breadth,style);
                float bundle=min(pullShare,(.30+.23*f)*inv)*loose*(.68+.32*smoothstep(.16,.69,f));
                p+=pull*lerp(original,bundle*gather,dry);
            }
            if(loose>0) {


                float bend,roll,wiggle,spin;
                float crossFade=4*f*(1-f);
                sincos(phase+6.2831853*turns*f+bias*crossFade,bend,roll);
                float cycles=min(.21*(counts.w-1),1.48+1.36*r1);
                sincos(6.2831853*(r2+cycles*f),wiggle,spin);
                float rough=saturate(messiness)/.71;
                float arc=(extension?(.138+.208*f)*(.74+.62*breadth)*lengthWaves:
                           (.14+.275*f)*(.75+.61*breadth))*rough;
                float fine=(outer?.105:.050)*(.45+.80*f)*rough*(.35+1.22*grit);
                float sweep=extension?0:lean*(.10+.12*smoothstep(.25,.90,f))*rough;


                float freeEnd=extension?0:smoothstep(1.06,1.64,reachRatio)*smoothstep(.14,.68,f);
                float bow=freeEnd*rough*(.11+.33*breadth)*(freeHair?1:outer?.74:.28);
                float slide=(arc+bow)*bend+sweep+fine*wiggle+.16*bias*crossFade*rough;
                float lift=(arc*(extension?.53:.32)+.62*bow)*roll+fine*.57*spin;
                if(freeHair) {
                    float crest=.35+.46*r1;
                    float peak=smoothstep(max(.065,crest-.41),crest,f)*
                               (1-smoothstep(crest,min(1,crest+.36+.24*r0),f));
                    float escape=peak+(.19+.65*r3)*smoothstep(.63,1,f);
                    float crown=smoothstep(.36,.79,rad.z)*(1-smoothstep(.98,1.42,reachRatio));
                    float reach=min(1.53,run*.095)*(.61+.47*r0)*escape*(1-.54*crown);
                    float flight=reach*(1+freeEnd*(.28+.41*r1));
                    slide+=flight*((2*r2-1)*1.15+.46*bend);
                    lift+=flight*(.35+.31*r3+.12*wiggle);
                }


                float weight=loose*(extension?(freeHair?1.10:.72):lerp(.40+.60*confidence,1,(freeHair?.55:.20)*freeEnd));
                float3 delta=across*slide+curlN*lift;
                delta-=normal*min(0,dot(delta,normal))*protect;
                p+=delta*weight;
                curlTurn=(.095*roll+(.026+.093*grit)*spin)*weight*rough;
            }
        }
        float3 e=unit(cross(T,eye.xyz-p),B);
        if(k && dot(e,lastE)<0) e=-e;
        lastE=e;
        float taper=flags.y ? (.94+.12*r1)*(1-.16*f*f-.65*pow(f,8)) : .82;
        taper=lerp(taper,(.94+.12*r1)*tipWidth*(1-.18*f*f),.57*tipShare);
        if(flags.y&&j)taper*=1-dry*(.17+.27*r3)*smoothstep(.63+.17*r2,1,f);
        if(joined!=0 && extension!=1 && !page)taper=lerp(taper,.78,smoothstep(.78,1,f));
        float coverage=floorW*(flags.y?1-.57*smoothstep(.91,1,f):1);
        coverage*=1-.34*tipShare*(1-tipWidth);


        float breakUp=0;
        if(extension==1 && !helmet) {
            float fall=smoothstep(.12+.13*breadth,.66+.16*breadth,f);
            breakUp=dry*fall*(.61+.39*grit)*(.76+.24*scale);
            float thin=freeHair?.28:j?.46:.26;
            coverage*=1-breakUp*thin;
            taper*=1-breakUp*thin*.79;
        }
        float w=width>1e-6 ? max(.5*maxw*taper*(1-(j?.20:.11)*cling),coverage) : 0;
        w*=(1+.23*wetRoot)*(1-wetFree*(j?.53+.18*breadth:.22+.24*breadth));
        if(extension!=0||helmet!=0)w=min(w,width);
        else w=lerp(w,min(w,width),saturate(wet));
        if(extension==1&&flags.y)
            w*=1-.28*breakUp*smoothstep(.58+.18*breadth,.985,f);
        if(j && extension<2) {
            float span=clamp(.5*maxw/max(width,.0001),.22,1);
            float2 band=uv.zw-uv.xy;
            uv.xy+=band*((1-span)*u);
            uv.zw=uv.xy+band*span;
        }
        Hair o;
        o.pos=p; o.halfwidth=w; o.tan=T; o.turn=twist*allow+curlTurn;
        o.side=e; o.along=page?f:t; o.uv=uv;
        dst[id*counts.w+k]=o;
    }
}

)HAIR"
R"HAIR(
#define N 80
#define FIX 8192.0
[numthreads(64,1,1)]
void Accumulate(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x;
    if(id>=counts.z*counts.w || (id+1)%counts.w==0) return;
    Hair a=cache[id], b=cache[id+1];
    if(a.halfwidth<=0||b.halfwidth<=0)return;
    float4 grid=gridBox();
    float3 d=(b.pos-a.pos)*grid.w;
    float l=length(d);
    int n=clamp(int(ceil(l)),1,12);
    float value=(a.halfwidth+b.halfwidth)*grid.w*l*FIX/n;
    value*=1+.15*saturate(wet);
    float3 q=(a.pos-grid.xyz)*grid.w-.5;
    [loop] for(int k=0;k<n;k++) {
        float3 c=q+d*((k+.5)/n);
        int3 base=int3(floor(c));
        float3 f=frac(c);
        [unroll] for(int i=0;i<8;i++) {
            int3 b0=int3(i&1,(i>>1)&1,(i>>2)&1);
            int3 u=base+b0;
            float3 frac3=lerp(1-f,f,float3(b0));
            uint v=(uint)(value*frac3.x*frac3.y*frac3.z+.5);
            if(v && all(u>=0) && all(u<N)) InterlockedAdd(volume[u],v);
        }
    }
}
float voxel(int3 x) { return mass.Load(int4(x,0))/FIX; }
float blurAt(int3 c) {
    int3 a=int3(1,0,0), b=a.zxy, d=a.yzx;
    return .4*voxel(c)+.1*(voxel(c+a)+voxel(c-a)+voxel(c+b)+voxel(c-b)+voxel(c+d)+voxel(c-d));
}
[numthreads(4,4,4)]
void Resolve(uint3 k:SV_DispatchThreadID) {
    attenOut[k]=blurAt(int3(k));
}
float absorb(float3 uvw, float3 ray) {
    float3 d=ray/N;
    return .86*atten.SampleLevel(field,uvw+.75*d,0) +
           1.1*atten.SampleLevel(field,uvw+1.9*d,0) +
           1.45*atten.SampleLevel(field,uvw+3.45*d,0) +
           1.55*atten.SampleLevel(field,uvw+5.75*d,0);
}
float transmission(float3 uvw, float3 outward, float3 along, out float3 slope, bool material, out float clearPath) {
    slope=0;
    clearPath=1;
    float sun=saturate(length(lamp.xyz));
    float3 towards=unit(lamp.xyz+outward*(1-sun),outward);
    float beam=absorb(uvw,towards);
    float ambient=2.3*atten.SampleLevel(field,uvw+outward*(1.2/N),0)
                +2.6*atten.SampleLevel(field,uvw+outward*(3.9/N),0);
    if(material) {



        float3 side=cross(along,outward);
        side*=rsqrt(.035+dot(side,side));
        float3 edge=uvw+outward*(1.6/N);
        float l=atten.SampleLevel(field,edge-side*(1.45/N),0);
        float r=atten.SampleLevel(field,edge+side*(1.45/N),0);
        float around=1.35*min(l,r)+.35*(l+r);
        slope=side*((l-r)/(.48+l+r));
        float sky=min(ambient,.28*ambient+1.8*around);
        float localDensity=.40*atten.SampleLevel(field,uvw,0);
        clearPath=1/(1+.32*(localDensity+beam));
        float tau=localDensity+lerp(sky,beam,.36*sun);
        return .285+.715/(1+.32*tau);
    }
    float tau=.32*atten.SampleLevel(field,uvw,0)+lerp(ambient,beam,.74*sun);
    return .34+.66/(1+.24*tau);
}

uint pack4(float4 v){
    uint4 a=(uint4)round(saturate(v)*255.0);
    return a.x|(a.y<<8)|(a.z<<16)|(a.w<<24);
}
uint half2bits(float2 uv) { return f32tof16(uv.x)|(f32tof16(uv.y)<<16); }
)HAIR"
R"HAIR(
[numthreads(64,1,1)]
void Pack(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x;
    if(id>=counts.z*counts.w)return;
    Hair h=cache[id];
    uint q=id%counts.w, strand=id/counts.w;
    uint s=strand/(flags.x+1);
    bool material=strandMaterial!=0;
    uint drawStrand=strand;



    if(material && scalpGuides!=0) {
        uint bits=uint(seeds[s*counts.y].normal.w);
        uint groupSize=flags.x+1, rank=bits>>4, lane=strand%groupSize;
        drawStrand=rank*groupSize+lane;
        if(bits&8u) {
            uint nativeCount=1u+flags.x/3u;
            uint split=counts.z-scalpGuides*nativeCount;
            material=lane%3u!=0;
            drawStrand=material ? (counts.x-scalpGuides)*groupSize+rank*(groupSize-nativeCount)+lane-1u-lane/3u :
                                  split+rank*nativeCount+lane/3u;
        }
    }
    uint vid=2*id;
    float3 view=unit(eye.xyz-h.pos,float3(0,1,0));
    float t=extension==3?float(q):h.along*(counts.y-1);
    uint j=min((uint)t,counts.y-2);
    uint k=s*counts.y+j;
    float3 base=lerp(src[k].norm,src[k+1].norm,t-j);
    float3 radial=unit(h.pos,unit(base,float3(0,0,1)));
    float3 shell=radial;
    shell.z*=.08+.74*smoothstep(.02,.84,radial.z);
    shell=unit(shell,radial);
    float4 grid=gridBox();
    float shade=1, clearPath=1;
    float3 slope=0;
    float3 where=(h.pos-grid.xyz)*grid.w/N;
    if(flags.z && h.halfwidth>0 && all(where>=0) && all(where<=1)) {
        shade=transmission(where,material?shell:radial,h.tan,slope,material,clearPath);
    }
    float3 T=h.tan;
    if(strand%(flags.x+1)!=0 && h.halfwidth>0) {
        uint prev=id-uint(q!=0),next=id+uint(q+1<counts.w);
        float3 a=cache[prev].halfwidth>0 ? cache[prev].pos : h.pos;
        float3 b=cache[next].halfwidth>0 ? cache[next].pos : h.pos;
        float3 actual=unit(b-a,T);
        T=unit(T+actual*max(0,dot(actual,T)),T);
    }
    float3 n=unit(base-T*dot(base,T),unit(cross(h.side,T),radial));
    float lockLight=0,edge=0;
    float soaked=saturate(wet);
    float dry=1-soaked;
    uint follower=strand%(flags.x+1);
    float4 parent=src[k].wisp;
    bool attached=extension==1 && parent.x>=1;
    uint identity=attached?(uint)parent.x-1u:s;
    uint fiber=identity*13u+follower;
    float individual=hash(fiber*493u+91u);
    float lock=hash(identity*53u+17u);
    float finish=saturate(coarseness);
    float grain=finish*(1-.48*smoothstep(.068,.21,eye.w));
    float micro=0,glint=0;
    bool loose=stray(follower,5393*fiber+163);
    if(extension==0) {
        float4 center=lerp(src[k].wisp,src[k+1].wisp,t-j);
        float3 delta=center.xyz-n*dot(center.xyz,n)-T*dot(center.xyz,T);
        n=unit(n-delta*min(.36,.20*rsqrt(max(dot(delta,delta),1e-8))),n);
        n+=cross(T,n)*(.058*center.w);


        float fade=joined?1-smoothstep(.76,1,h.along):1;
        lockLight=fade*center.w;
        float3 localSide=cross(T,shell);
        localSide*=rsqrt(.035+dot(localSide,localSide));
        edge=-dot(center.xyz,localSide)*fade*rsqrt(.16+dot(center.xyz,center.xyz));
    } else if(extension==1) {


        float family=attached?parent.w:hash(s*113u+7u)*2-1;
        float start=attached?1-smoothstep(.76,1,parent.y):0;
        lockLight=family*lerp(start,.70,smoothstep(.015,.23,h.along));
    }
    if(material) {


        float rate=1.75+1.9*hash(fiber*47u+81u);
        float cycles=min(.235*(counts.y-1),rate);
        float origin=attached?min(.235*parent.z,rate)*parent.y:0;
        micro=sin(6.2831853*(hash(fiber*137u+39u)+origin+cycles*h.along));
        glint=smoothstep(.845,.988,hash(fiber*359u+27u))*smoothstep(-.45,.70,micro);
        float3 faceCamera=view-T*dot(view,T);
        float3 acrossLock=shell-T*dot(shell,T);
        float3 envelope=unit(acrossLock,shell);
        float stable=saturate(dot(acrossLock,acrossLock)*2.5);
        float3 original=n*lerp(.15,.28,stable);
        float3 overall=lerp(shell,envelope,stable);
        n=unit(overall*.70 + faceCamera*(.30-.105*finish*dry) + original,shell);
        float ridge=(.11+.085*dry)*lockLight+(.25+.14*dry)*edge+.13*(lock-.5);
        ridge+=(.04+.19*grain)*(individual-.5)+grain*(.042+.048*dry)*micro;
        if(extension==1)ridge+=dry*smoothstep(.10,.42,h.along)*(.19*lockLight+.10*(lock-.5));
        n+=cross(T,n)*ridge+(.26+dry*(extension==1?.23:.09))*slope;
    }
    n+=cross(T,n)*h.turn*(material?.62+.27*dry:1);
    n-=lamp.xyz*((material?.11:.32)*(1-shade)*saturate(dot(n,lamp.xyz)));
    float sun=saturate(length(lamp.xyz));
    float3 L=unit(lamp.xyz,shell);
    float through=1-smoothstep(-.62,.48,dot(L,view));
    float thin=flags.z?smoothstep(.39,.82,shade):.45;
    if(material && !helmet && extension<2) {


        float3 crossLight=L-T*dot(T,L);
        float reveal=dry*through*sun*lerp(thin,1,loose?.42:.07)*(1-smoothstep(.03,.46,dot(n,L)));
        float accent=.084+.14*max(0,lockLight)+(.31-.18*finish)*glint+(loose?.37:0);
        n+=crossLight*(reveal*accent);
    }
)HAIR"
R"HAIR(

    float crest=0;
    float solar=0;
    float2 colorRatio=1;
    [branch] if(dot(keyLight,keyLight)>1e-8 && h.halfwidth>0) {
        float3 key=unit(keyLight,shell);
        float3 bisector=key+view;
        float3 H=unit(bisector,view);
        float3 outer=unit(shell+.62*n,shell);
        float incidence=dot(outer,key), alignment=saturate(dot(outer,H));
        solar=(material && sunChroma!=0u)?saturate(sun*2.4)*saturate(dot(key,L)):0;
        float mask=flags.z?smoothstep(.43,.89,shade):1;
        float exposed=smoothstep(.12,.70,clearPath)*smoothstep(.36,.68,shade);
        mask=lerp(mask,max(mask,exposed),.76*solar);
        float direct=saturate(length(keyLight));
        float strength=direct*(1+.42*solar*(1-direct))*mask;
        float facing=strength*smoothstep(.015,.20,dot(bisector,bisector))*
                     smoothstep(-.05,.71,incidence)*smoothstep(.23,.91,alignment);
        float trans=saturate(1-dot(T,key)*dot(T,key));
        float fleck=clamp(.88+.34*lockLight+.66*(individual-.5)+.21*grain*micro+.46*glint,.09,1.85);

        float surface=alignment*alignment;
        float soft=sheenStrength*facing*surface*surface*surface*(.073+.099*trans)*(.48+.52*fleck)*(1-.67*soaked);

        float th=dot(T,H)+.055*lockLight+.071*(lock-.5)+.038*grain*micro;
        float lobe=saturate(1-th*th);
        lobe*=lobe;lobe*=lobe;lobe*=lobe;
        float ribbon=lobe*lobe;
        float sharp=ribbon*ribbon;
        float tight=sharp*sharp;
        float dryBand=lerp(tight*tight,tight,.20+.54*finish)*(1.07-.13*finish);
        float wetBand=tight*tight*(.29+.65*glint);
        float highlight=highlightStrength*facing*fleck*lerp(dryBand,wetBand,soaked);


        float3 side=cross(T,shell);
        float stability=dot(side,side);
        float tilt=dot(side,H)*rsqrt(.035+stability)+.075*lockLight+.10*(individual-.5);
        float lineUp=saturate(1-tilt*tilt);
        lineUp*=lineUp;lineUp*=lineUp;lineUp*=lineUp;lineUp*=lineUp;
        float streak=lusterStrength*facing*trans*lineUp*smoothstep(.015,.30,stability)*
                     (.035+.16*individual+.17*glint)*fleck*(1-.40*soaked);

        float outside=1-smoothstep(.035,.51,abs(dot(shell,view)));

        float lip=smoothstep(.27,.84,abs(edge))*smoothstep(.22,.75,clearPath);
        outside=max(outside,solar*(loose?.73:.49*lip)*smoothstep(.05,.63,incidence));
        float back=1-smoothstep(-.10,.65,dot(key,view));
        float rim=rimStrength*strength*outside*back*smoothstep(-.37,.43,incidence)*trans*
                  (.63+.41*glint+(loose?.28:0))*(1-.52*soaked);
        crest=soft+highlight+streak+rim+solar*(.28*highlight+.56*rim+.12*streak);
        n+=(key-T*dot(T,key))*(.76*rim);
        if(material) n+=H*(.08*soft+.37*highlight+.12*streak);
        if(!material) {


            float3 specNormal=unit(H-T*dot(T,H),shell);
            n+=specNormal*(.63*(soft+highlight+streak)*smoothstep(-.08,.45,dot(n,specNormal)));
            shade+=(1-shade)*min(.92,.74*crest);
        }
    }
    float3 tangent=unit(apply(toSkin,T,0),float3(0,1,0));
    float3 across=unit(cross(tangent,apply(toSkin,n,0)),float3(1,0,0));
    float3 normal=material?unit(apply(toSkin,n,0),float3(0,0,1)):unit(cross(across,tangent),float3(0,0,1));
    uint orientation=uint(seeds[k+uint(t-j>=.5)].normal.w);
    float roll=(material?.036+.018*dry+.041*grain:.072)*saturate(h.halfwidth/max(eye.w,.001));
    if(material) {


        float3 H=L+view;
        float broad=smoothstep(.001,.054,dot(H,H));
        H=unit(H,view);
        float th=dot(T,H)+.061*lockLight+.073*(lock-.5)+grain*.035*micro;
        float band=saturate(1-th*th);
        band*=band;band*=band;band*=band;
        float rim=saturate(.54+.46*dot(shell,L));
        float acrossSun=saturate(1-dot(T,L)*dot(T,L));
        float scatter=through*((.064+.10*glint)*thin+(loose?.16:0))*acrossSun;
        float band2=band*band;
        float reflectance=1-.80*finish;
        float drySheen=scatter*(1-.31*finish)+broad*lerp(band2,band,finish)*(.47+.53*rim)*
                       reflectance*(.012+.174*glint+(loose?.037:0));


        float wetSheen=broad*band2*band2*glint*(.12+.47*thin)*(.54+.46*rim);
        float sheen=sun*lerp(drySheen,wetSheen,soaked);
        float depth=flags.z ? 1+(.82+.24*dry)*(shade-(extension?.805:.525)) : 1;
        float dryTone=1.087+(.143+.136*grain)*lockLight+(.136+.16*grain)*(lock-.5);
        dryTone+=(.079+.174*grain)*(individual-.5)+.064*grain*micro+.036*glint*reflectance;


        dryTone+=.087*sun*(sqrt(acrossSun)-.66);
        if(extension==1) {
            float fringe=smoothstep(.10,.49,h.along);
            float sweep=sin(6.2831853*((.82+.26*lockLight)*h.along+.42*lockLight));
            float wisp=(1-smoothstep(-.90,-.46,parent.w))*saturate(10*flyaway);


            float shoulder=dot(slope,cross(T,shell));
            float low=.5-.5*sweep;
            float hollow=low*low*(.56+.44*grain)*(.44+.56*saturate(1-lockLight));
            dryTone+=fringe*(.046*sweep+.082*lockLight+.022*grain*micro+
                wisp*(.087+.045*sweep)+.09*shoulder-.187*hollow);
        }
        float wetTone=1.02+.163*lockLight+.134*(lock-.5)+.079*(individual-.5)+.062*grain*micro;
        float tip=smoothstep(.55,.94,h.along);
        float lift=(extension?0:.018)+.025*tip+(loose?.135:0);
        float distanceAlong=attached?lerp(parent.y,1,h.along):extension!=0 && joined!=0 ? .18+.82*h.along : h.along;
        float along=saturate(distanceAlong);
        float profile=1-.12*exp(-11*along)+along*along*(.03-.02*along);
        float gain=depth*profile*(lerp(dryTone+lift,wetTone,soaked)+sheen);



        [branch] if(classicGrain>0 && atlasMean>.002 && h.halfwidth>0) {
            float4 ribbon=lerp(src[k].uv,src[k+1].uv,t-j);
            float lane=follower?.12+.76*frac(hash(identity*887u+9u)+follower*.61803399):.5;
            float2 st=lerp(ribbon.xy,ribbon.zw,lane);
            if(all(st>=-.002) && all(st<=1.002)) {
                uint tw,tht,levels;
                sourceMap.GetDimensions(0,tw,tht,levels);
                float4 texel=sourceMap.SampleLevel(field,st,0);
                float4 local;
                [branch] if(levels>1) {
                    local=sourceMap.SampleLevel(field,st,4);
                } else {
                    float2 stepUV=float2(8.0/max(tw,1u),0);
                    local=.5*(sourceMap.SampleLevel(field,st-stepUV,0)+sourceMap.SampleLevel(field,st+stepUV,0));
                }
                float3 luma=float3(.2126,.7152,.0722);
                float ratio=dot(texel.rgb,luma)/max(dot(local.rgb,luma),.66*atlasMean);
                float mask=smoothstep(.10,.72,texel.a)*smoothstep(.10,.72,local.a);
                gain*=clamp(1+classicGrain*mask*(clamp(ratio,.48,1.68)-1)*(1-.4*soaked),.38,1.87);
            }
        }


        float v=clamp(.055+.89*finish+.064*micro+.076*(individual-.5)-.36*soaked,.012,.987);
        float reflected=crest/(.69+crest);
        [branch] if(solar>0 && crest>0) {
            float3 hue=unpack4(sunChroma).rgb;
            float shine=reflected*(.16+.84*clamp(gain,.3,1.42))*(105./255.);
            float portion=shine/max(.09,shine+max(.15,atlasMean)*clamp(gain,.3,1.62));


            colorRatio=1-.50*solar*portion*(1-hue.rb);
            reflected*=1-.19*solar*(1-hue.g);
        }
        v=.5*(lerp(v,1,smoothstep(0,.125,crest))+reflected);
        float delta=(.006+.022*grain+.007*glint)*(.64+.36*dry);
        float2 u=clamp((gain-.30+float2(-delta,delta))/1.50,.012,.986);
        h.uv=float4(u.x,v,u.y,v);
    }
    [unroll] for(uint v=0;v<2;v++) {
        float4 tint=lerp(unpack4(v?src[k].color1:src[k].color0),unpack4(v?src[k+1].color1:src[k+1].color0),t-j);
        if(!material) {
            tint.rb*=shade;
            if(flags.z==2)tint.g*=shade;
        } else if(max(tint.r,max(tint.g,tint.b))>.05) {
            tint.rb*=colorRatio;
        }
        uint color=pack4(tint);
        uint a=vid+v;
        float x=v?roll:-roll;
        float3 nv=unit(normal+across*x,normal);
        if(!material && v && (orientation&4u))nv=-nv;
        float3 bv=cross(tangent,nv)*((orientation&(1u<<v))?-1:1);
        uint Npack=pack4(.5*float4(nv,bv.y)+.5);
        uint Tpack=pack4(.5*float4(tangent,bv.z)+.5);
        float3 pt=apply(toSkin,h.pos+(v?1.0:-1.0)*h.side*h.halfwidth,1);
        posStream.Store4(a*16,asuint(float4(pt,bv.x)));
        uint uv=half2bits(v?h.uv.zw:h.uv.xy);
        attrStream.Store4(a*28,uint4(uv,Npack,Tpack,color));
        attrStream.Store3(a*28+16,uint3(0x00003c00u,0,flags.w));
    }
    if(q+1<counts.w){
        uint off=(drawStrand*(counts.w-1)+q)*24;
        bool show=h.halfwidth>0 && cache[id+1].halfwidth>0;
        triStream.Store3(off,show?uint3(vid,vid+1,vid+2):uint3(vid,vid,vid));
        triStream.Store3(off+12,show?uint3(vid+1,vid+3,vid+2):uint3(vid,vid,vid));
    }
}
)HAIR";
}
