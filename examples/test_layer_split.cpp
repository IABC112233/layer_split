// examples/test_layer_split_debug.cpp
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>
#include <cstring>

int main() {
    std::cout << "=== Layer Split Debug Test ===" << std::endl;
    
    // 1. 模型路径
    const char* model_path = "/mnt/d/edgedownload/ggml-model-q4_0.gguf";
    
    // 2. 初始化模型参数
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    
    // 3. 加载模型
    std::cout << "Loading model..." << std::endl;
    llama_model* model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }
    std::cout << "✓ Model loaded successfully" << std::endl;
    
    // 4. 检查模型层数
    int n_layers = llama_model_n_layer(model);
    std::cout << "Model has " << n_layers << " layers" << std::endl;
    
    // 5. 设置上下文参数
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    
    // 设置层切分参数
    ctx_params.layer_split = 4; // 在第5层断开
    ctx_params.layer_split_mode = LLAMA_LAYER_SPLIT_MODE_FIRST;
    ctx_params.layer_split_output = "hidden_state_layer5.bin";
    // 关键：确保这些参数被正确设置
    ctx_params.layer_split_hidden_input = nullptr;  // 第一次运行没有隐藏输入
    ctx_params.layer_split_hidden_input_size = 0;
    ctx_params.layer_split_hidden_input_n_tokens = 0;
    ctx_params.layer_split_hidden_input_n_embd = 0;
    
    std::cout << "\n=== Layer Split Configuration ===" << std::endl;
    std::cout << "layer_split: " << ctx_params.layer_split << std::endl;
    std::cout << "layer_split_mode: " << ctx_params.layer_split_mode << std::endl;
    std::cout << "layer_split_output: " << ctx_params.layer_split_output << std::endl;
    
    // 6. 创建上下文
    std::cout << "\nCreating context..." << std::endl;
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "Failed to create context" << std::endl;
        llama_model_free(model);
        return 1;
    }
    std::cout << "✓ Context created successfully" << std::endl;
    
    // 7. 检查上下文中的层切分设置
    // 注意：您可能需要实现这些getter函数
    std::cout << "\nChecking context layer split settings..." << std::endl;
    
    // 8. 准备输入
    std::string input_text = "Hello world!";
    std::cout << "\nInput text: " << input_text << std::endl;
    
    // 9. Tokenize
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens;
    tokens.resize(input_text.length() + 10);
    
    int n_tokens = llama_tokenize(
        vocab,
        input_text.c_str(),
        input_text.length(),
        tokens.data(),
        tokens.size(),
        true,
        false
    );
    
    if (n_tokens <= 0) {
        std::cerr << "Tokenization failed" << std::endl;
        tokens = {1, 2, 3, 4, 5};
        n_tokens = tokens.size();
    } else {
        tokens.resize(n_tokens);
        std::cout << "Number of tokens: " << n_tokens << std::endl;
    }
    
    // 10. 创建batch
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tokens - 1);
    }
    
    // 11. 解码
    std::cout << "\n=== Starting Decode ===" << std::endl;
    std::cout << "If layer_split is working, this should stop at layer " << ctx_params.layer_split << std::endl;
        try {
    int ret = llama_decode(ctx, batch);
    
    if (ret != 0) {
        std::cerr << "Decode failed: " << ret << std::endl;
    } else {
        std::cout << "✓ Decode completed" << std::endl;
        
        // 检查隐藏状态
        std::cout << "\n=== Checking Results ===" << std::endl;
        
        // 检查是否有隐藏状态文件生成
        FILE* fp = fopen("hidden_state_layer5.bin", "rb");
        if (fp) {
            std::cout << "✓ Hidden state file generated!" << std::endl;
            fclose(fp);
            
            // 检查文件大小
            fp = fopen("hidden_state_layer5.bin", "rb");
            fseek(fp, 0, SEEK_END);
            long file_size = ftell(fp);
            fclose(fp);
            std::cout << "  File size: " << file_size << " bytes" << std::endl;
        } else {
            std::cout << "✗ No hidden state file generated" << std::endl;
            std::cout << "\nPossible reasons:" << std::endl;
            std::cout << "1. Layer split parameters not being processed" << std::endl;
            std::cout << "2. Layer split logic not implemented in model building" << std::endl;
            std::cout << "3. Context creation ignoring layer_split parameters" << std::endl;
        }
        
        // 获取logits
        float* logits = llama_get_logits_ith(ctx, n_tokens - 1);
        if (logits) {
            std::cout << "\nGot logits (first 5): ";
            for (int i = 0; i < 5; ++i) {
                std::cout << logits[i] << " ";
            }
            std::cout << "..." << std::endl;
        }
    }
    } catch (const std::exception& e) {
        std::cerr << "Exception during decode: " << e.what() << std::endl;
    }
    // 12. 清理
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    
    std::cout << "\n=== Test completed ===" << std::endl;
    
    return 0;
}