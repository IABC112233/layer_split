// test_simple_decode_fixed.cpp
#include "llama.h"
#include <iostream>
#include <cstring>

int main() {
    std::cout << "=== Fixed Simple Decode Test ===" << std::endl;
    
    // 1. 加载模型
    const char* model_path = "/mnt/d/edgedownload/ggml-model-q4_0.gguf";
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    
    llama_model* model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }
    std::cout << "✓ Model loaded" << std::endl;
    
    // 2. 创建上下文
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "Failed to create context" << std::endl;
        llama_model_free(model);
        return 1;
    }
    std::cout << "✓ Context created" << std::endl;
    
    // 3. 创建并初始化batch
    int n_tokens = 1;
    
    // 使用正确的batch初始化
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    
    // 正确设置token
    batch.token[0] = 1;  // 使用有效的token ID
    
    // 正确设置位置
    batch.pos[0] = 0;
    
    // 设置序列ID - 确保内存正确分配
    batch.n_seq_id[0] = 1;
    
    // 为seq_id分配内存
    // 注意：llama_batch_init应该已经分配了内存，但我们需要确保正确访问
    batch.seq_id[0] = new llama_seq_id[1];
    batch.seq_id[0][0] = 0;
    
    // 设置logits
    batch.logits[0] = 1;  // 需要logits
    
    // 4. 解码
    std::cout << "Decoding..." << std::endl;
    int ret = llama_decode(ctx, batch);
    
    if (ret != 0) {
        std::cerr << "Decode failed: " << ret << std::endl;
        
        // 获取更详细的错误信息
        const char* error_msg = nullptr;
        switch (ret) {
            case -1: error_msg = "Invalid arguments"; break;
            case -2: error_msg = "Buffer allocation failed"; break;
            case -3: error_msg = "Invalid batch"; break;
            default: error_msg = "Unknown error"; break;
        }
        std::cerr << "Error: " << error_msg << std::endl;
    } else {
        std::cout << "✓ Decode successful" << std::endl;
        
        // 获取logits
        float* logits = llama_get_logits_ith(ctx, 0);
        if (logits) {
            std::cout << "Got logits (first 5): ";
            for (int i = 0; i < 5; ++i) {
                std::cout << logits[i] << " ";
            }
            std::cout << "..." << std::endl;
        }
    }
    
    // 5. 清理 - 释放动态分配的内存
    for (int i = 0; i < n_tokens; ++i) {
        if (batch.seq_id[i]) {
            delete[] batch.seq_id[i];
        }
    }
    
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    
    std::cout << "=== Test completed ===" << std::endl;
    
    return 0;
}