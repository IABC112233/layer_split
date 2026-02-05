#pragma once

#include "llama.h"

#include <cstdint>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool kv_unified;

    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;


    // ★★★ 层级切分相关参数（注意：这里我们需要重命名，避免冲突）★★★
    int layer_split;                    // 切分层，-1表示不切分（使用layer_split而不是split_layer）
    enum llama_layer_split_mode layer_split_mode; // 层级切分模式
    
    // ★★★ Hidden state 相关 ★★★
    const float * layer_hidden_input;   // 外部输入的hidden state（用于从中间层开始）
    size_t layer_hidden_input_size;     // hidden state的大小
    int layer_hidden_input_n_tokens;    // hidden state的token数量
    int layer_hidden_input_n_embd;      // hidden state的embedding维度
    
    // ★★★ 输出相关 ★★★
    const char * layer_split_output;    // 切分点hidden state输出文件
    const char * layer_split_input;     // 切分点hidden state输入文件




};
