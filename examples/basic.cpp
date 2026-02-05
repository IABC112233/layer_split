// test_verify_basic.cpp
#include "llama.h"
#include <iostream>

int main() {
    std::cout << "=== Verify Basic Decoding ===" << std::endl;
    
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
    
    // 2. 创建上下文（不带层切分）
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "Failed to create context" << std::endl;
        llama_model_free(model);
        return 1;
    }
    std::cout << "✓ Context created" << std::endl;
    
    // 3. 使用llama_batch_get_one创建batch
    llama_token token = 1;
    llama_batch batch = llama_batch_get_one(&token, 1, 0, 0);
    
    // 4. 解码
    std::cout << "Decoding token " << token << "..." << std::endl;
    int ret = llama_decode(ctx, batch);
    
    if (ret != 0) {
        std::cerr << "Decode failed: " << ret << std::endl;
    } else {
        std::cout << "✓ Decode successful" << std::endl;
        
        // 获取logits
        float* logits = llama_get_logits_ith(ctx, 0);
        if (logits) {
            std::cout << "Got logits (first 3): " 
                      << logits[0] << ", " 
                      << logits[1] << ", " 
                      << logits[2] << std::endl;
        }
    }
    
    // 5. 清理
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    
    std::cout << "=== Test completed ===" << std::endl;
    
    return 0;
}