#pragma once
#include <Zydis/Zydis.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "xbe/xbe.h"

struct Config {
    std::string xbe_path;
    std::string out_dir;
    std::string library;  // the game code DLL, named in the generated exports.def
    std::vector<std::string> code_sections;
    std::vector<std::string> code_prefixes;
    uint32_t partitions = 128;
    std::map<uint32_t, std::string> functions;  // extra entry points
    // names the host binds to: functions it replaces and data it reads; 0 = not in this image
    std::map<std::string, uint32_t> symbols, data;
    std::vector<std::pair<uint32_t, uint32_t>> data_ranges;  // data inside code sections
    bool gap_fill = true;
    bool pointer_seeds = true;
};

enum class Flow : uint8_t { Normal, Jcc, Jmp, JmpIndirect, Call, CallIndirect, Ret, Stop, Invalid };

struct Insn {
    uint8_t len = 0;
    Flow flow = Flow::Invalid;
    uint32_t target = 0;  // direct branch or call target
};

struct JumpTable {
    uint32_t insn = 0;   // the jmp
    uint32_t table = 0;  // dword table
    std::vector<uint32_t> targets;
    std::vector<uint32_t> slots;  // where each target was read
};

class Analysis {
public:
    Analysis(const xbe::Image& img, const Config& cfg);
    void Run();

    bool IsCode(uint32_t va) const { return va >= lo_ && va < hi_ && code_[va - lo_]; }
    bool Decode(uint32_t va, ZydisDecodedInstruction& insn, ZydisDecodedOperand* ops) const;
    const Insn* InsnAt(uint32_t va) const {
        auto it = insns_.find(va);
        return it == insns_.end() ? nullptr : &it->second;
    }

    const xbe::Image& img;
    const Config& cfg;
    uint32_t lo_ = 0, hi_ = 0;
    std::set<uint32_t> functions;
    std::unordered_map<uint32_t, JumpTable> jump_tables;  // keyed by jmp address
    std::unordered_map<uint32_t, Insn> insns_;
    std::set<uint32_t> continuations;  // where C++ catch blocks resume, reached by the CRT's jmp eax

    // body of a function: instruction addresses reachable without entering other entries
    std::vector<uint32_t> Body(uint32_t entry) const;

private:
    bool DecodeFlow(uint32_t va, Insn& out, JumpTable* jt);
    bool Walk(uint32_t entry, bool trusted, std::vector<uint32_t>* calls);
    void SeedPointers();
    bool PlausibleEntry(uint32_t va) const;
    void Adopt(const std::vector<uint32_t>& calls, bool trusted);
    void GapFill();
    void EhContinuations();
    void MakeFunction(uint32_t va);
    bool ReadTable(uint32_t jmp_va, const ZydisDecodedOperand& mem, JumpTable& jt);
    bool SledTable(uint32_t jmp_va, const uint32_t* ring, int nring, JumpTable& jt);

    ZydisDecoder dec_;
    std::vector<uint8_t> code_;   // 1 = byte belongs to a code section
    std::vector<uint8_t> cover_;  // 0 unknown, 1 insn start, 2 insn body, 3 data
    const uint8_t* Bytes(uint32_t va, uint32_t& avail) const;
};
