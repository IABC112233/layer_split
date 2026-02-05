// examples/compare_layer_split.cpp
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>

float compare_logits(float* logits1, float* logits2, int size) {
    float diff_sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        diff_sum += std::abs(logits1[i] - logits2[i]);
    }
    return diff_sum / size;
}

int main() {
    const char* model_path = "/mnt/d/edgedownload/ggml-model-q4_0.gguf";
    const char* hidden_state_file = "hidden_state_layer5.bin";
    
    // 读取隐藏状态文件获取token数量
    std::ifstream file(hidden_state_file, std::ios::binary);
    int n_tokens = 0, n_embd = 0;
    file.read(reinterpret_cast<char*>(&n_tokens), sizeof(int));
    file.close();
    
    // ===== 第一部分：运行完整模型 =====
    std::cout << "=== Running full model ===" << std::endl;
    
    llama_model_params model_params = llama_model_default_params();
    llama_model* model1 = llama_model_load_from_file(model_path, model_params);
    
    llama_context_params ctx_params1 = llama_context_default_params();
    ctx_params1.n_ctx = 512;
    llama_context* ctx1 = llama_init_from_model(model1, ctx_params1);
    
    // 使用与生成隐藏状态时相同的输入
    std::string input_text = "Hello world!";
    const llama_vocab* vocab = llama_model_get_vocab(model1);
    std::vector<llama_token> tokens;
    tokens.resize(input_text.length() + 10);
    int n_tokens_actual = llama_tokenize(vocab, input_text.c_str(), input_text.length(), 
                                         tokens.data(), tokens.size(), true, false);
    
    llama_batch batch1 = llama_batch_init(n_tokens_actual, 0, 1);
    batch1.n_tokens = n_tokens_actual;
    for (int i = 0; i < n_tokens_actual; ++i) {
        batch1.token[i] = tokens[i];
        batch1.pos[i] = i;
        batch1.n_seq_id[i] = 1;
        batch1.seq_id[i][0] = 0;
        batch1.logits[i] = (i == n_tokens_actual - 1);
    }
    
    int ret1 = llama_decode(ctx1, batch1);
    float* logits_full = llama_get_logits_ith(ctx1, n_tokens_actual - 1);
    
    // ===== 第二部分：运行SECOND模式 =====
    std::cout << "\n=== Running SECOND mode ===" << std::endl;
    
    llama_model* model2 = llama_model_load_from_file(model_path, model_params);
    
    llama_context_params ctx_params2 = llama_context_default_params();
    ctx_params2.n_ctx = 512;
    ctx_params2.layer_split = 4;
    ctx_params2.layer_split_mode = LLAMA_LAYER_SPLIT_MODE_SECOND;
    ctx_params2.layer_split_input = hidden_state_file;
    
    llama_context* ctx2 = llama_init_from_model(model2, ctx_params2);
    
    llama_batch batch2 = llama_batch_init(n_tokens, 0, 1);
    batch2.n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; ++i) {
        batch2.token[i] = 1;  // 任意token
        batch2.pos[i] = i;
        batch2.n_seq_id[i] = 1;
        batch2.seq_id[i][0] = 0;
        batch2.logits[i] = (i == n_tokens - 1);
    }
    
    int ret2 = llama_decode(ctx2, batch2);
    float* logits_second = llama_get_logits_ith(ctx2, n_tokens - 1);
    
    // ===== 比较结果 =====
    if (ret1 == 0 && ret2 == 0 && logits_full && logits_second) {
        int vocab_size = llama_vocab_n_tokens(vocab);
        
        // 计算差异
        float avg_diff = compare_logits(logits_full, logits_second, 100); // 只比较前100个
        
        std::cout << "\n=== Comparison Results ===" << std::endl;
        std::cout << "Average difference (first 100 logits): " << avg_diff << std::endl;
        
        if (avg_diff < 0.01f) {
            std::cout << "✓ SUCCESS: Logits match closely!" << std::endl;
        } else {
            std::cout << "⚠ WARNING: Logits differ significantly" << std::endl;
        }
        
        // 显示前5个logits的对比
        std::cout << "\nFirst 5 logits comparison:" << std::endl;
        for (int i = 0; i < 5 && i < vocab_size; ++i) {
            std::cout << "Token " << i << ": Full=" << logits_full[i] 
                      << ", Second=" << logits_second[i] 
                      << ", Diff=" << std::abs(logits_full[i] - logits_second[i]) << std::endl;
        }
    }
    
    // 清理
    llama_batch_free(batch1);
    llama_free(ctx1);
    llama_model_free(model1);
    
    llama_batch_free(batch2);
    llama_free(ctx2);
    llama_model_free(model2);
    
    return 0;
}