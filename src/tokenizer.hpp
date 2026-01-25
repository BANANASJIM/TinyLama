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
    std::vector<std::string> m_vocab;
    std::unordered_map<std::string, int> m_token_to_id;
    std::vector<float> m_scores;
    int m_bos_id = -1;
    int m_eos_id = -1;

    float get_score(size_t id) const {
        return id < m_scores.size() ? m_scores[id] : -1e9f;
    }

public:
    static gguf::Result<Tokenizer> from_gguf(const gguf::GGUFFile& gguf) {
        Tokenizer tok;

        if (auto v = gguf.get_meta<std::vector<std::string>>("tokenizer.ggml.tokens"))
            tok.m_vocab = std::move(*v);

        if (auto v = gguf.get_meta<std::vector<float>>("tokenizer.ggml.scores"))
            tok.m_scores = std::move(*v);

        if (auto v = gguf.get_u32("tokenizer.ggml.bos_token_id"))
            tok.m_bos_id = static_cast<int>(*v);

        if (auto v = gguf.get_u32("tokenizer.ggml.eos_token_id"))
            tok.m_eos_id = static_cast<int>(*v);

        for (size_t i = 0; i < tok.m_vocab.size(); ++i)
            tok.m_token_to_id[tok.m_vocab[i]] = static_cast<int>(i);

        return tok;
    }

    std::vector<int> encode(std::string_view text, bool add_bos = true) {
        std::vector<int> ids;
        if (add_bos && m_bos_id >= 0)
            ids.push_back(m_bos_id);

        if (text.empty())
            return ids;

        std::vector<std::string> tokens;
        for (char c : text) {
            auto byte = static_cast<unsigned char>(c);
            std::string s(1, c);
            if (m_token_to_id.contains(s)) {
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
                if (auto it = m_token_to_id.find(merged); it != m_token_to_id.end()) {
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
            if (auto it = m_token_to_id.find(tok); it != m_token_to_id.end())
                ids.push_back(it->second);
        }

        return ids;
    }

    std::string decode(std::span<const int> ids) {
        std::string result;

        for (int id : ids) {
            if (id == m_bos_id || id == m_eos_id)
                continue;

            if (id < 0 || static_cast<size_t>(id) >= m_vocab.size())
                continue;

            const std::string& tok = m_vocab[static_cast<size_t>(id)];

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

    int bos_id() const { return m_bos_id; }
    int eos_id() const { return m_eos_id; }
    size_t vocab_size() const { return m_vocab.size(); }
};

} // namespace tinylama
