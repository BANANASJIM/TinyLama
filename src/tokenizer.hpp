#pragma once

#include "gguf.hpp"
#include <charconv>
#include <format>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tinylama {

class Tokenizer {
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, int> token_to_id_;
    std::vector<float> scores_;
    int bos_id_ = -1;
    int eos_id_ = -1;

    float get_score(size_t id) const {
        return id < scores_.size() ? scores_[id] : -1e9f;
    }

public:
    static gguf::Result<Tokenizer> from_gguf(const gguf::GGUFFile& gguf) {
        Tokenizer tok;

        if (auto v = gguf.get_meta<std::vector<std::string>>("tokenizer.ggml.tokens"))
            tok.vocab_ = std::move(*v);

        if (auto v = gguf.get_meta<std::vector<float>>("tokenizer.ggml.scores"))
            tok.scores_ = std::move(*v);

        if (auto v = gguf.get_u32("tokenizer.ggml.bos_token_id"))
            tok.bos_id_ = static_cast<int>(*v);

        if (auto v = gguf.get_u32("tokenizer.ggml.eos_token_id"))
            tok.eos_id_ = static_cast<int>(*v);

        for (size_t i = 0; i < tok.vocab_.size(); ++i)
            tok.token_to_id_[tok.vocab_[i]] = static_cast<int>(i);

        return tok;
    }

    std::vector<int> encode(std::string_view text, bool add_bos = true) {
        std::vector<int> ids;
        if (add_bos && bos_id_ >= 0)
            ids.push_back(bos_id_);

        if (text.empty())
            return ids;

        std::vector<std::string> tokens;
        for (char c : text) {
            auto byte = static_cast<unsigned char>(c);
            std::string s(1, c);
            if (token_to_id_.contains(s)) {
                tokens.push_back(std::move(s));
            } else {
                tokens.push_back(std::format("<0x{:02X}>", byte));
            }
        }

        while (tokens.size() >= 2) {
            size_t best_idx = tokens.size();
            float best_score = -1e9f;

            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                std::string merged = tokens[i] + tokens[i + 1];
                if (auto it = token_to_id_.find(merged); it != token_to_id_.end()) {
                    float score = get_score(static_cast<size_t>(it->second));
                    if (score > best_score) {
                        best_score = score;
                        best_idx = i;
                    }
                }
            }

            if (best_idx >= tokens.size())
                break;

            tokens[best_idx] += tokens[best_idx + 1];
            tokens.erase(tokens.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }

        for (const auto& tok : tokens) {
            if (auto it = token_to_id_.find(tok); it != token_to_id_.end())
                ids.push_back(it->second);
        }

        return ids;
    }

    std::string decode(std::span<const int> ids) {
        std::string result;

        for (int id : ids) {
            if (id == bos_id_ || id == eos_id_)
                continue;

            if (id < 0 || static_cast<size_t>(id) >= vocab_.size())
                continue;

            const std::string& tok = vocab_[static_cast<size_t>(id)];

            if (tok.size() == 6 && tok.starts_with("<0x") && tok.ends_with(">")) {
                unsigned char byte = 0;
                auto [ptr, ec] = std::from_chars(tok.data() + 3, tok.data() + 5, byte, 16);
                if (ec == std::errc{})
                    result += static_cast<char>(byte);
            } else {
                result += tok;
            }
        }

        return result;
    }

    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }
    size_t vocab_size() const { return vocab_.size(); }
};

} // namespace tinylama
