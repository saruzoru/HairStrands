// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "npc_catalog.h"
#include "length_ui.h"
#include "npc_hair_override.h"
#include "npc_portrait_mesh.h"
#include "npc_portrait_dds.h"
#include "RE/B/BSResourceNiBinaryStream.h"
#include <atomic>
#include <chrono>
#include <algorithm>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <string_view>

namespace hsp::catalog {
namespace {
using Clock = std::chrono::steady_clock;
constexpr ID kPlayerBase = 0x7;
using Hair = RE::BGSHeadPart;
struct State {
    std::mutex lock;
    std::atomic<bool> indexing{false};
    std::shared_ptr<Index> building;
    size_t npcIndex = 0, headIndex = 0;
    std::shared_ptr<const Index> index;
    std::shared_ptr<const Profile> profile;
    std::uint64_t serial = 0;
    ID npc{}, hair{};
    std::uint32_t generation{};
    bool serana{}, nativeOnly{};
};
State& state() { static auto* s = new State; return *s; }

std::string str(const char* s) { return s && *s ? std::string(s) : std::string{}; }
std::string File(const RE::TESForm* f) {
    auto* plugin = f ? f->GetFile(0) : nullptr;
    return plugin ? std::string(plugin->GetFilename()) : std::string{};
}
ID localID(const RE::TESForm* f) {
    const auto* file=f->GetFile(0);
    return f->GetFormID() & ((file && file->IsLight()) ? 0xFFFu : 0xFFFFFFu);
}
std::string pathFor(const char* path) {
    auto m = str(path);
    std::replace(m.begin(),m.end(),'/','\\');
    if (m.empty() || m.front()=='\\' || m.find(':')!=std::string::npos || m.find("..")!=std::string::npos ||
        m.size()>480 || m.size()<5 || _stricmp(m.c_str()+m.size()-4,".nif")) return {};
    if (m.size()>7 && !_strnicmp(m.c_str(),"meshes\\",7)) m.erase(0,7);
    return "meshes\\"+m;
}
std::string partLabel(Hair* hp) {
    if (!hp) return "None";
    auto label = str(hp->formEditorID.c_str());
    if (label.empty()) label = str(hp->GetName());
    if (label.empty()) label = std::format("Hair {:08X}",hp->GetFormID());
    return label;
}
std::string keyFor(RE::TESForm* f, const std::string& name, const std::string& file, const std::string& detail) {
    const auto local = localID(f);
    return Lower(std::format("{} {} {} {:08X} {:08X} 0x{:X} 0x{:08X} {}|{:06X} {}|{:X}",name,detail,file,f->GetFormID(),local,f->GetFormID(),f->GetFormID(),file,local,file,local));
}
void add(Index& out, RE::TESNPC* npc) {
    if (!npc || !npc->GetFormID() || npc->GetFormID()==kPlayerBase || npc->IsDynamicForm() || npc->IsDeleted()) return;
    Person p;
    p.id=npc->GetFormID();
    p.file=File(npc);
    p.name=str(npc->GetName());
    const auto edid=str(npc->GetFormEditorID());
    if (p.name.empty()) p.name=edid.empty() ? std::format("NPC {:08X}",p.id) : edid;
    if (auto* race=npc->GetRace()) {
        p.race=race->GetFormID();
        p.raceName=str(race->GetName());
        if (p.raceName.empty()) p.raceName=str(race->GetFormEditorID());
    }
    p.unique=npc->IsUnique();
    p.female=npc->GetSex()==RE::SEX::kFemale;
    p.key=keyFor(npc,p.name,p.file,p.raceName+" "+edid);
    out.people.push_back(std::move(p));
}
void add(Index& out, Hair* hp) {
    if (!hp || !hp->GetFormID() || hp->IsDynamicForm() || hp->IsDeleted() ||
        hp->type!=Hair::HeadPartType::kHair || hp->flags.any(Hair::Flag::kIsExtraPart) || !Converted(hp->GetModel())) return;
    Style h;
    h.id=hp->GetFormID();
    h.file=File(hp);
    h.name=partLabel(hp);
    h.key=keyFor(hp,h.name,h.file,str(hp->GetName())+" "+str(hp->GetModel()));
    h.male=hp->flags.any(Hair::Flag::kMale);
    h.female=hp->flags.any(Hair::Flag::kFemale);
    if (hp->validRaces) {
        hp->validRaces->ForEachForm([&](RE::TESForm* f) {
            if (f && f->Is(RE::FormType::Race)) h.races.push_back(f->GetFormID());
            return RE::BSContainer::ForEachResult::kContinue;
        });
    }
    out.hair.push_back(std::move(h));
}
void scan() {
    auto& s=state();
    try {
        auto* dh=RE::TESDataHandler::GetSingleton();
        if (!dh) {s.indexing=false; return;}
        auto& records=dh->GetFormArray<RE::TESNPC>();
        auto& styles=dh->GetFormArray<Hair>();
        if (!s.building) {
            s.building=std::make_shared<Index>();
            s.building->people.reserve(records.size());
            s.building->hair.reserve(std::min<size_t>(2048,styles.size()));
        }
        const auto until=Clock::now()+std::chrono::milliseconds(3);
        while (s.npcIndex<records.size() && Clock::now()<until) add(*s.building,records[std::uint32_t(s.npcIndex++)]);
        while (s.headIndex<styles.size() && Clock::now()<until) add(*s.building,styles[std::uint32_t(s.headIndex++)]);
        if (s.npcIndex>=records.size() && s.headIndex>=styles.size()) {
            auto finish=[](auto& list, auto& lookup) {
                std::sort(list.begin(),list.end(),[](const auto& a,const auto& b){
                    return a.key==b.key ? a.id<b.id : a.key<b.key;
                });
                lookup.reserve(list.size());
                for (size_t i=0;i<list.size();++i) lookup.emplace(list[i].id,i);
            };
            finish(s.building->people,s.building->peopleByID);
            finish(s.building->hair,s.building->hairByID);
            spdlog::info("NPC hair: indexed {} NPC records and {} strand hairstyles",s.building->people.size(),s.building->hair.size());
            std::lock_guard lk(s.lock);
            s.index=std::move(s.building);
        }
    } catch(const std::exception& e) { spdlog::warn("NPC hair: index could not be completed ({})",e.what()); }
    s.indexing=false;
}
std::vector<std::uint8_t> bytes(const std::string& path) {
    if (path.empty() || path.size()>511 || path.find("..")!=std::string::npos || path.find(':')!=std::string::npos) return {};
    RE::BSResourceNiBinaryStream in(path.c_str());
    if (!in.good() || !in.stream) return {};
    const auto size=in.stream->totalSize;
    if (size<64 || size>32u*1024u*1024u) return {};
    std::vector<std::uint8_t> data(size);
    if (!in.read(data.data(),size)) return {};
    return data;
}
std::array<float,3> color(const RE::Color& x) { return {x.red/255.f,x.green/255.f,x.blue/255.f}; }

portrait::TextureData readTexture(const std::string& path) {
    if (!path.starts_with("textures\\") || path.size()>511 || path.find("..")!=path.npos || path.find(':')!=path.npos) return {};
    RE::BSResourceNiBinaryStream in(path.c_str());
    if (!in.good() || !in.stream) return {};
    const auto size=in.stream->totalSize;
    if (size<128 || size>512u*1024*1024) return {};
    if (size<=2u*1024*1024) {
        std::vector<std::uint8_t> data(size);
        if (!in.read(data.data(),size)) return {};
        return portrait::FromDDS(data);
    }
    auto result=portrait::ReadDDS(size,[&](std::size_t off,std::span<std::uint8_t> dest){
        std::uint64_t pos{},count{};
        if (off && (in.stream->DoSeek(off,RE::BSResource::SeekMode::kSet,pos)!=RE::BSResource::ErrorCode::kNone || pos!=off))
            return false;
        return in.stream->DoRead(dest.data(),dest.size(),count)==RE::BSResource::ErrorCode::kNone && count==dest.size();
    });
    if (result || size>32u*1024u*1024u) return result;
    return portrait::FromDDS(bytes(path));
}

portrait::TextureData previewTexture(const std::string& path) {
    struct Entry { std::string path; portrait::TextureData image; std::uint64_t last{}; };
    static std::array<Entry,20> cache;
    static std::uint64_t tick{};
    const auto lookup=Lower(path);
    auto* oldest=&cache.front();
    for (auto& item:cache) {
        if (item.path==lookup) {item.last=++tick;return item.image;}
        if (item.last<oldest->last) oldest=&item;
    }
    auto result=readTexture(path);
    if (result) *oldest={lookup,result,++tick};
    return result;
}

void capture(Profile& p) {
    auto* npc=RE::TESForm::LookupByID<RE::TESNPC>(p.id);
    if (!npc || npc->IsDeleted()) return;
    auto* source=npc;
    for (int j=0;j<6 && source->faceNPC && source->faceNPC!=source;++j) source=source->faceNPC;
    const bool female=npc->GetSex()==RE::SEX::kFemale;
    if (auto* ref=source->headRelatedData; ref && ref->hairColor) p.hairTint=color(ref->hairColor->color);
    const auto& skin=source->bodyTintColor;
    if (skin.red || skin.green || skin.blue) p.skinTint=color(skin);
    auto* natural=npc->GetCurrentHeadPartByType(Hair::HeadPartType::kHair);
    if (!natural && source!=npc) natural=source->GetCurrentHeadPartByType(Hair::HeadPartType::kHair);
    const auto configured=p.nativeOnly ? hsp::npchair::Choice{} : hsp::npchair::For(npc,p.serana);
    auto* native=configured.part ? configured.part : natural;
    p.original=native ? native->GetFormID() : 0;
    p.originalName=partLabel(native);
    auto* selected=p.chosen ? RE::TESForm::LookupByID<Hair>(p.chosen) : native;
    auto* model=p.chosen==0 && configured.model ? configured.model : (selected ? selected->GetModel() : nullptr);
    p.name=partLabel(selected);
    p.available=!p.nativeOnly && selected && !selected->IsDeleted() && selected->type==Hair::HeadPartType::kHair &&
                (p.chosen || !configured.untouched) && Converted(model);
    auto mesh=std::make_shared<portrait::Mesh>();
    for (auto* record : {source,npc}) {
        const std::string module=File(record);
        if (!module.empty()) {
            const auto asset=std::format("meshes\\actors\\character\\facegendata\\facegeom\\{}\\{:08X}.nif",module,localID(record));
            const auto raw=bytes(asset);
            if (!raw.empty()) p.face=portrait::LoadFace(raw,*mesh);
        }
        if (p.face || source==npc) break;
    }
    if (!p.face) {
        auto* face=source->GetCurrentHeadPartByType(Hair::HeadPartType::kFace);
        auto raw=face ? bytes(pathFor(face->GetModel())) : std::vector<std::uint8_t>{};
        if (raw.empty()) raw=bytes(female ? "meshes\\actors\\character\\character assets\\femalehead.nif" :
                                           "meshes\\actors\\character\\character assets\\malehead.nif");
        if (!raw.empty()) portrait::LoadFace(raw,*mesh);
    }
    if (p.available) {
        const auto data=bytes(pathFor(model));
        if (!data.empty()) p.strands=portrait::LoadHair(data,*mesh);
    }
    p.nativeHair=!p.strands && !p.chosen;
    if (p.face) p.face=portrait::AttachTextures(*mesh,previewTexture);
    p.mesh=std::move(mesh);
    spdlog::info("NPC hair: preview {:08X}, hair {} ({:08X}), face {}, strand model {}, {} guides",
                 p.id,p.name,p.chosen,p.face,p.strands,p.mesh->guides.size());
}
}
std::string Lower(std::string_view text) {
    if (text.empty()) return {};
    auto ascii=[&]{
        std::string r(text);
        for (char& c:r) if (c>='A' && c<='Z') c=char(c+'a'-'A');
        return r;
    };
    if (std::all_of(text.begin(),text.end(),[](unsigned char c){return c<128;})) return ascii();
    const int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,text.data(),int(text.size()),nullptr,0);
    if (n<=0) return ascii();
    std::wstring w(n,L'\0');
    MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,text.data(),int(text.size()),w.data(),n);
    std::wstring lower(n,L'\0');
    if (LCMapStringEx(LOCALE_NAME_INVARIANT,LCMAP_LOWERCASE,w.data(),n,lower.data(),n,nullptr,nullptr,0)!=n) return ascii();
    const int count=WideCharToMultiByte(CP_UTF8,0,lower.data(),n,nullptr,0,nullptr,nullptr);
    if (count<=0) return ascii();
    std::string out(count,'\0');
    WideCharToMultiByte(CP_UTF8,0,lower.data(),n,out.data(),count,nullptr,nullptr);
    return out;
}
bool Converted(const char* model) {
    const auto path=pathFor(model);
    if (path.empty()) return false;
    std::ifstream file("Data\\"+path,std::ios::binary);
    if (!file) return false;
    std::array<char,16384> buf;
    file.read(buf.data(),buf.size());
    std::string_view view(buf.data(),size_t(file.gcount()));
    const size_t start=view.find("v1;points=");
    if (start==view.npos) return false;
    const auto tag=view.substr(start,200);
    return tag.find(";strands=")!=tag.npos && tag.find(";bones=")==tag.npos;
}
bool Style::matches(const Person& p) const {
    if ((male || female) && !(p.female ? female : male)) return false;
    return races.empty() || std::find(races.begin(),races.end(),p.race)!=races.end();
}
const Person* Index::person(ID id) const {
    const auto i=peopleByID.find(id); return i==peopleByID.end() ? nullptr : &people[i->second];
}
const Style* Index::style(ID id) const {
    const auto i=hairByID.find(id); return i==hairByID.end() ? nullptr : &hair[i->second];
}
std::shared_ptr<const Index> RequestIndex() {
    auto& s=state();
    {
        std::lock_guard lk(s.lock);
        if (s.index) return s.index;
    }
    auto* task=SKSE::GetTaskInterface();
    if (task && !s.indexing.exchange(true)) task->AddTask([]{ scan(); });
    return {};
}
std::shared_ptr<const Profile> RequestPortrait(ID id, ID hair, bool serana, bool nativeOnly) {
    auto& s=state();
    auto* task=SKSE::GetTaskInterface();
    if (!task || !id) return {};
    Profile req;
    if (nativeOnly) hair=0;
    req.id=id; req.chosen=hair; req.serana=serana; req.nativeOnly=nativeOnly; req.generation=length::GameGeneration();
    {
        std::lock_guard lk(s.lock);
        if (s.npc==id && s.hair==hair && s.serana==serana && s.nativeOnly==nativeOnly && s.generation==req.generation)
            return s.profile;
        s.npc=id; s.hair=hair; s.serana=serana; s.nativeOnly=nativeOnly; s.generation=req.generation;
        s.profile.reset();
        req.token=++s.serial;
    }
    task->AddTask([req]() {
        auto& s=state();
        {std::lock_guard lk(s.lock); if (req.token!=s.serial) return;}
        if (length::GameGeneration()!=req.generation) return;
        auto response=std::make_shared<Profile>(req);
        try { capture(*response); }
        catch(const std::exception& e) { spdlog::warn("NPC hair: unable to load preview ({})",e.what()); }
        if (length::GameGeneration()!=req.generation) return;
        std::lock_guard lk(s.lock);
        if (s.serial==req.token) s.profile=std::move(response);
    });
    return {};
}
void ForgetPortrait() {
    auto& s=state();
    std::lock_guard lk(s.lock);
    ++s.serial; s.npc=0; s.profile.reset();
}
}
