// examples/test_layer_split_basic.cpp
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>
#include <cstring>

int main() {
    std::cout << "=== Layer Split Basic Test ===" << std::endl;
    
    // 1. 模型路径
    const char* model_path = "/mnt/d/edgedownload/ggml-model-q4_0.gguf";
    
    // 2. 初始化模型参数
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0; // CPU only for testing
    
    // 3. 加载模型
    std::cout << "Loading model..." << std::endl;
    llama_model* model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }
    std::cout << "✓ Model loaded successfully" << std::endl;
    
    // 4. 获取词汇表
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (!vocab) {
        std::cerr << "Failed to get vocabulary" << std::endl;
        llama_model_free(model);
        return 1;
    }
    
    // 5. 设置上下文参数
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    
    // 检查结构体大小，看看我们的字段是否被识别
    std::cout << "sizeof(llama_context_params): " << sizeof(ctx_params) << std::endl;
    
    // 尝试设置层切分参数
    // 注意：这些字段需要在llama_context_params结构体中定义
    ctx_params.layer_split = 4; // 在第5层断开
    ctx_params.layer_split_mode = LLAMA_LAYER_SPLIT_MODE_FIRST;
    ctx_params.layer_split_output = "hidden_state_layer5.bin";
    
    std::cout << "Layer split set to: " << ctx_params.layer_split << std::endl;
    
    // 6. 创建上下文
    std::cout << "Creating context..." << std::endl;
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "Failed to create context" << std::endl;
        llama_model_free(model);
        return 1;
    }
    std::cout << "✓ Context created successfully" << std::endl;
    
    // 7. 准备输入
    std::string input_text = "Hello";
    std::cout << "Input text: " << input_text << std::endl;
    
    // 8. Tokenize
    std::vector<llama_token> tokens;
    tokens.resize(input_text.length() + 10);
    
    int n_tokens = llama_tokenize(
        vocab,
        input_text.c_str(),
        input_text.length(),
        tokens.data(),
        tokens.size(),
        true,  // add_bos
        false  // special
    );
    
    if (n_tokens <= 0) {
        std::cerr << "Tokenization failed" << std::endl;
        tokens = {1, 2, 3};
        n_tokens = tokens.size();
    } else {
        tokens.resize(n_tokens);
        std::cout << "Number of tokens: " << n_tokens << std::endl;
    }
    
    // 9. 创建batch
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tokens - 1);
    }
    
    // 10. 解码
    std::cout << "Decoding..." << std::endl;
    int ret = llama_decode(ctx, batch);
    
    if (ret != 0) {
        std::cerr << "Decode failed: " << ret << std::endl;
    } else {
        std::cout << "✓ Decode successful" << std::endl;
        
        // 获取logits
        float* logits = llama_get_logits_ith(ctx, n_tokens - 1);
        if (logits) {
            std::cout << "Got logits" << std::endl;
            
            // 打印前几个logits
            std::cout << "First 5 logits: ";
            for (int i = 0; i < 5; ++i) {
                std::cout << logits[i] << " ";
            }
            std::cout << "..." << std::endl;
        }
    }
    
    // 11. 清理
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    
    std::cout << "\n=== Test completed ===" << std::endl;
    
    return 0;
}