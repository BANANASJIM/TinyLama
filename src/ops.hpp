#pragma once

#include "backend.hpp"

namespace tl::ops {

Result<void> add(Backend& b, Tensor& out, const Tensor& a, const Tensor& c);
Result<void> mul(Backend& b, Tensor& out, const Tensor& a, const Tensor& c);
Result<void> silu(Backend& b, Tensor& out, const Tensor& x);
Result<void> softmax(Backend& b, Tensor& out, const Tensor& x);
Result<void> temp_softmax(Backend& b, Tensor& out, const Tensor& x, float temperature);
Result<void> argmax(Backend& b, Tensor& out, const Tensor& x);
Result<void> dequant_q4_0(Backend& b, Tensor& out, const Tensor& x);

Result<void> mat_vec(Backend& b, Tensor& out, const Tensor& mat, const Tensor& vec);
Result<void> rms_norm(Backend& b, Tensor& out, const Tensor& x, const Tensor& weight, float eps);
Result<void> rope(Backend& b, Tensor& out, const Tensor& x, int pos, int head_dim, float theta);

Result<void> get_rows(Backend& b, Tensor& out, const Tensor& embd, int row);
Result<void> copy_row(Backend& b, Tensor& dst, const Tensor& src, int pos);
Result<void> attn_score(Backend& b, Tensor& scores, const Tensor& q, const Tensor& k_cache,
                        int head, int kv_head, int head_dim, int seq_len);
Result<void> attn_output(Backend& b, Tensor& out, const Tensor& att, const Tensor& v_cache,
                         int head, int kv_head, int head_dim, int seq_len);

} // namespace tl::ops
