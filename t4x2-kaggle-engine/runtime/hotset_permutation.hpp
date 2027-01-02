#pragma once

// Model-agnostic hot-set permutation maps, profile parser, and zero-allocation
// O(n_ids) host_cb deduplicator for t4x2_tp_moe_cache.
//
// Canonical header: t4x2-kaggle-engine/runtime/hotset_permutation.hpp
// Mirrored in t4x2_tp_moe_cache.patch as ggml/include/t4x2-hotset.h.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

struct t4x2_layer_hotset {
    int32_t n_expert = 0;
    int32_t n_hot    = 0;
    int32_t n_cold   = 0;
    // hot_slot_of[e] in [0, n_hot) if expert e is pinned in VRAM, else -1.
    std::vector<int32_t> hot_slot_of;
    // hot_expert_of[s] = expert ID pinned in VRAM hot slot s (size n_hot).
    std::vector<int32_t> hot_expert_of;
    // cold_idx_of[e] in [0, n_cold) if expert e lives in DDR4 cold pool, else -1.
    std::vector<int32_t> cold_idx_of;
    // cold_expert_of[c] = expert ID stored at DDR4 cold index c (size n_cold).
    std::vector<int32_t> cold_expert_of;
};

inline bool t4x2_validate_layer_hotset(const t4x2_layer_hotset & hs, std::string & err) {
    if (hs.n_expert < 0 || hs.n_hot < 0 || hs.n_cold < 0) {
        err = "negative hotset dimensions";
        return false;
    }
    if (hs.n_hot + hs.n_cold != hs.n_expert) {
        err = "n_hot + n_cold != n_expert";
        return false;
    }
    if ((int32_t) hs.hot_slot_of.size() != hs.n_expert ||
        (int32_t) hs.cold_idx_of.size() != hs.n_expert ||
        (int32_t) hs.hot_expert_of.size() != hs.n_hot ||
        (int32_t) hs.cold_expert_of.size() != hs.n_cold) {
        err = "hotset vector size mismatch";
        return false;
    }
    std::vector<uint8_t> hot_seen((size_t) hs.n_hot, 0);
    std::vector<uint8_t> cold_seen((size_t) hs.n_cold, 0);
    for (int32_t e = 0; e < hs.n_expert; ++e) {
        const int32_t slot = hs.hot_slot_of[e];
        const int32_t cidx = hs.cold_idx_of[e];
        const bool is_hot  = slot >= 0;
        const bool is_cold = cidx >= 0;
        if (is_hot == is_cold) {
            err = "expert " + std::to_string(e) + " must map to exactly one hot slot or cold index";
            return false;
        }
        if (is_hot) {
            if (slot >= hs.n_hot) {
                err = "hot_slot_of[" + std::to_string(e) + "] out of range";
                return false;
            }
            if (hot_seen[slot] != 0) {
                err = "duplicate hot slot " + std::to_string(slot);
                return false;
            }
            hot_seen[slot] = 1;
            if (hs.hot_expert_of[slot] != e) {
                err = "hot_expert_of inverse mismatch at slot " + std::to_string(slot);
                return false;
            }
        } else {
            if (cidx >= hs.n_cold) {
                err = "cold_idx_of[" + std::to_string(e) + "] out of range";
                return false;
            }
            if (cold_seen[cidx] != 0) {
                err = "duplicate cold index " + std::to_string(cidx);
                return false;
            }
            cold_seen[cidx] = 1;
            if (hs.cold_expert_of[cidx] != e) {
                err = "cold_expert_of inverse mismatch at cold index " + std::to_string(cidx);
                return false;
            }
        }
    }
    return true;
}

inline t4x2_layer_hotset t4x2_build_identity_hotset(int32_t n_expert, int32_t n_hot_req) {
    t4x2_layer_hotset hs;
    hs.n_expert = std::max<int32_t>(0, n_expert);
    hs.n_hot    = std::max<int32_t>(0, std::min<int32_t>(n_hot_req, hs.n_expert));
    hs.n_cold   = hs.n_expert - hs.n_hot;
    hs.hot_slot_of.assign((size_t) hs.n_expert, -1);
    hs.cold_idx_of.assign((size_t) hs.n_expert, -1);
    hs.hot_expert_of.resize((size_t) hs.n_hot);
    hs.cold_expert_of.resize((size_t) hs.n_cold);
    for (int32_t s = 0; s < hs.n_hot; ++s) {
        hs.hot_slot_of[s]   = s;
        hs.hot_expert_of[s] = s;
    }
    for (int32_t c = 0; c < hs.n_cold; ++c) {
        const int32_t e = hs.n_hot + c;
        hs.cold_idx_of[e]    = c;
        hs.cold_expert_of[c] = e;
    }
    return hs;
}

// Build per-layer hot/cold permutation maps from a priority list of expert IDs.
// Priority experts appear first (highest frequency -> lowest hot slot); any
// experts in [0, n_expert) omitted from priority_order are appended in ascending
// expert-ID order. Rejects out-of-range or duplicate expert IDs fail-closed.
inline bool t4x2_build_layer_hotset(
        int32_t n_expert,
        int32_t n_hot_req,
        const std::vector<int32_t> & priority_order,
        t4x2_layer_hotset & out,
        std::string & err) {
    if (n_expert < 0 || n_hot_req < 0) {
        err = "negative n_expert or n_hot";
        return false;
    }
    if (priority_order.empty()) {
        out = t4x2_build_identity_hotset(n_expert, n_hot_req);
        return t4x2_validate_layer_hotset(out, err);
    }
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    std::vector<int32_t> perm;
    perm.reserve((size_t) n_expert);
    for (int32_t e : priority_order) {
        if (e < 0 || e >= n_expert) {
            err = "expert id " + std::to_string(e) + " out of range [0, " + std::to_string(n_expert) + ")";
            return false;
        }
        if (seen[e] != 0) {
            err = "duplicate expert id " + std::to_string(e) + " in priority list";
            return false;
        }
        seen[e] = 1;
        perm.push_back(e);
    }
    for (int32_t e = 0; e < n_expert; ++e) {
        if (seen[e] == 0) {
            perm.push_back(e);
        }
    }
    out = t4x2_layer_hotset{};
    out.n_expert = n_expert;
    out.n_hot    = std::min<int32_t>(n_hot_req, n_expert);
    out.n_cold   = n_expert - out.n_hot;
    out.hot_slot_of.assign((size_t) n_expert, -1);
    out.cold_idx_of.assign((size_t) n_expert, -1);
    out.hot_expert_of.resize((size_t) out.n_hot);
    out.cold_expert_of.resize((size_t) out.n_cold);
    for (int32_t s = 0; s < out.n_hot; ++s) {
        const int32_t e = perm[s];
        out.hot_slot_of[e]   = s;
        out.hot_expert_of[s] = e;
    }
    for (int32_t c = 0; c < out.n_cold; ++c) {
        const int32_t e = perm[out.n_hot + c];
        out.cold_idx_of[e]    = c;
        out.cold_expert_of[c] = e;
    }
    return t4x2_validate_layer_hotset(out, err);
}

namespace t4x2_hotset_detail {

inline bool parse_strict_i32(const std::string & tok, int32_t & out) {
    if (tok.empty()) {
        return false;
    }
    size_t i = 0;
    if (tok[0] == '+' || tok[0] == '-') {
        i = 1;
        if (i == tok.size()) {
            return false;
        }
    }
    for (; i < tok.size(); ++i) {
        if (!std::isdigit((unsigned char) tok[i])) {
            return false;
        }
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    out = (int32_t) v;
    return true;
}

inline std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        --b;
    }
    return s.substr(a, b - a);
}

} // namespace t4x2_hotset_detail

// Parse a per-layer expert priority profile from an input stream.
// Format (one layer per non-empty, non-comment line):
//   <layer_id>: <e0> <e1> <e2> ...
// Delimiters after ':' may be whitespace or commas. '#' starts a comment.
// Missing layers are left empty in out_priorities (caller falls back to identity).
// Rejects malformed syntax, empty profiles, duplicate/out-of-range layer IDs,
// and duplicate/out-of-range expert IDs fail-closed.
inline bool t4x2_parse_hotset_profile_stream(
        std::istream & in,
        int32_t n_layers,
        const std::vector<int32_t> & layer_n_experts,
        std::vector<std::vector<int32_t>> & out_priorities,
        std::string & err) {
    if (n_layers < 0 || (int32_t) layer_n_experts.size() != n_layers) {
        err = "invalid layer_n_experts vector size";
        return false;
    }
    out_priorities.assign((size_t) n_layers, {});
    std::vector<uint8_t> layer_seen((size_t) n_layers, 0);
    std::string line;
    int line_no = 0;
    int n_entries = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line.resize(hash_pos);
        }
        const std::string trimmed = t4x2_hotset_detail::trim_ws(line);
        if (trimmed.empty()) {
            continue;
        }
        const size_t colon = trimmed.find(':');
        if (colon == std::string::npos) {
            err = "line " + std::to_string(line_no) + ": missing ':' separator";
            return false;
        }
        const std::string lhs = t4x2_hotset_detail::trim_ws(trimmed.substr(0, colon));
        const std::string rhs = t4x2_hotset_detail::trim_ws(trimmed.substr(colon + 1));
        int32_t il = -1;
        if (!t4x2_hotset_detail::parse_strict_i32(lhs, il) || il < 0 || il >= n_layers) {
            err = "line " + std::to_string(line_no) + ": invalid layer id '" + lhs + "'";
            return false;
        }
        if (layer_seen[il] != 0) {
            err = "line " + std::to_string(line_no) + ": duplicate layer id " + std::to_string(il);
            return false;
        }
        layer_seen[il] = 1;
        const int32_t ne = layer_n_experts[il];
        if (ne <= 0) {
            err = "line " + std::to_string(line_no) + ": layer " + std::to_string(il) + " has no routed experts";
            return false;
        }
        std::vector<uint8_t> exp_seen((size_t) ne, 0);
        std::vector<int32_t> ids;
        // Replace commas with spaces for uniform tokenization; reject empty comma runs like "1,,2".
        std::string norm = rhs;
        bool prev_comma = false;
        for (size_t i = 0; i < norm.size(); ++i) {
            if (norm[i] == ',') {
                if (prev_comma) {
                    err = "line " + std::to_string(line_no) + ": empty entry between commas";
                    return false;
                }
                prev_comma = true;
                norm[i] = ' ';
            } else if (!std::isspace((unsigned char) norm[i])) {
                prev_comma = false;
            }
        }
        std::istringstream iss(norm);
        std::string tok;
        while (iss >> tok) {
            int32_t e = -1;
            if (!t4x2_hotset_detail::parse_strict_i32(tok, e)) {
                err = "line " + std::to_string(line_no) + ": invalid expert token '" + tok + "'";
                return false;
            }
            if (e < 0 || e >= ne) {
                err = "line " + std::to_string(line_no) + ": expert id " + std::to_string(e) +
                      " out of range [0, " + std::to_string(ne) + ") for layer " + std::to_string(il);
                return false;
            }
            if (exp_seen[e] != 0) {
                err = "line " + std::to_string(line_no) + ": duplicate expert id " + std::to_string(e) +
                      " for layer " + std::to_string(il);
                return false;
            }
            exp_seen[e] = 1;
            ids.push_back(e);
        }
        if (ids.empty()) {
            err = "line " + std::to_string(line_no) + ": empty expert list for layer " + std::to_string(il);
            return false;
        }
        out_priorities[il] = std::move(ids);
        ++n_entries;
    }
    if (n_entries == 0) {
        err = "profile contains zero layer entries";
        return false;
    }
    return true;
}

inline bool t4x2_parse_hotset_profile_file(
        const std::string & path,
        int32_t n_layers,
        const std::vector<int32_t> & layer_n_experts,
        std::vector<std::vector<int32_t>> & out_priorities,
        std::string & err) {
    std::ifstream f(path);
    if (!f.is_open()) {
        err = "failed to open hotset profile '" + path + "'";
        return false;
    }
    return t4x2_parse_hotset_profile_stream(f, n_layers, layer_n_experts, out_priorities, err);
}

// Preallocated per-host_cb_ctx zero-allocation O(n_ids) deduplicator using
// a monotonic seen-epoch table. Preserves exact first-occurrence order.
struct t4x2_host_cb_dedup {
    std::vector<int32_t>  uniq_buf;
    std::vector<uint32_t> seen_epoch;
    uint32_t              epoch = 0;

    void init(int32_t n_expert) {
        const size_t n = (size_t) std::max<int32_t>(0, n_expert);
        uniq_buf.assign(n, 0);
        seen_epoch.assign(n, 0u);
        epoch = 0u;
    }

    // Deduplicates miss_ids[0..n_ids) in [0, n_expert) into uniq_buf[0..n_uniq).
    // Performs zero heap allocations when init(n_expert) was called beforehand.
    size_t dedup(const int32_t * miss_ids, int32_t n_ids, int32_t n_expert) {
        if (miss_ids == nullptr || n_ids <= 0 || n_expert <= 0) {
            return 0;
        }
        if ((size_t) n_expert > seen_epoch.size()) {
            init(n_expert);
        }
        uint32_t ep = ++epoch;
        if (ep == 0u) {
            std::fill(seen_epoch.begin(), seen_epoch.end(), 0u);
            ep = ++epoch;
        }
        int32_t  * uniq = uniq_buf.data();
        uint32_t * seen = seen_epoch.data();
        size_t n_uniq = 0;
        for (int32_t i = 0; i < n_ids; ++i) {
            const int32_t e = miss_ids[i];
            if (e >= 0 && e < n_expert && seen[e] != ep) {
                seen[e] = ep;
                uniq[n_uniq++] = e;
            }
        }
        return n_uniq;
    }
};
