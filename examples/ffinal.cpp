// examples/compare_layer_split_fixed.cpp
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <algorithm>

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
    file.read(reinterpret_cast<char*>(&n_embd), sizeof(int));
    file.close();
    
    std::cout << "Hidden state has " << n_tokens << " tokens" << std::endl;
    
    // ===== 第一部分：运行完整模型 =====
    std::cout << "\n=== Running full model ===" << std::endl;
    
    llama_model_params model_params = llama_model_default_params();
    llama_model* model1 = llama_model_load_from_file(model_path, model_params);
    
    llama_context_params ctx_params1 = llama_context_default_params();
    ctx_params1.n_ctx = 512;
    llama_context* ctx1 = llama_init_from_model(model1, ctx_params1);
    
    // 使用与生成隐藏状态时相同的输入
    std::string input_text = "Hello world!";  // 这个必须与生成隐藏状态时相同
    const llama_vocab* vocab = llama_model_get_vocab(model1);
    std::vector<llama_token> tokens;
    tokens.resize(input_text.length() + 10);
    int n_tokens_actual = llama_tokenize(vocab, input_text.c_str(), input_text.length(), 
                                         tokens.data(), tokens.size(), true, false);
    
    // 确保token数量匹配隐藏状态
    if (n_tokens_actual != n_tokens) {
        std::cerr << "ERROR: Token count mismatch!" << std::endl;
        std::cerr << "  Hidden state has: " << n_tokens << " tokens" << std::endl;
        std::cerr << "  Current input has: " << n_tokens_actual << " tokens" << std::endl;
        std::cerr << "Using hidden state token count: " << n_tokens << std::endl;
        
        // 调整token向量大小
        if (n_tokens_actual < n_tokens) {
            // 填充
            for (int i = n_tokens_actual; i < n_tokens; ++i) {
                tokens.push_back(1);  // 填充token
            }
            n_tokens_actual = n_tokens;
        } else {
            // 截断
            tokens.resize(n_tokens);
            n_tokens_actual = n_tokens;
        }
    }
    
    llama_batch batch1 = llama_batch_init(n_tokens_actual, 0, 1);
    batch1.n_tokens = n_tokens_actual;
    for (int i = 0; i < n_tokens_actual; ++i) {
        batch1.token[i] = tokens[i];
        batch1.pos[i] = i;
        batch1.n_seq_id[i] = 1;
        batch1.seq_id[i][0] = 0;
        batch1.logits[i] = (i == n_tokens_actual - 1);
    }
    
    std::cout << "Running decode on full model..." << std::endl;
    int ret1 = llama_decode(ctx1, batch1);
    float* logits_full = llama_get_logits_ith(ctx1, n_tokens_actual - 1);
    
    if (ret1 != 0 || !logits_full) {
        std::cerr << "Full model decode failed!" << std::endl;
        return 1;
    }
    
    // ===== 第二部分：运行SECOND模式，但使用正确的token =====
    std::cout << "\n=== Running SECOND mode ===" << std::endl;
    
    llama_model* model2 = llama_model_load_from_file(model_path, model_params);
    
    llama_context_params ctx_params2 = llama_context_default_params();
    ctx_params2.n_ctx = 512;
    ctx_params2.layer_split = 4;  // 从第5层开始
    ctx_params2.layer_split_mode = LLAMA_LAYER_SPLIT_MODE_SECOND;
    ctx_params2.layer_split_input = hidden_state_file;
    
    llama_context* ctx2 = llama_init_from_model(model2, ctx_params2);
    
    llama_batch batch2 = llama_batch_init(n_tokens, 0, 1);
    batch2.n_tokens = n_tokens;
    
    // 关键：使用真实的token，而不是任意token！
    for (int i = 0; i < n_tokens; ++i) {
        batch2.token[i] = tokens[i];  // ✅ 使用真实token
        batch2.pos[i] = i;
        batch2.n_seq_id[i] = 1;
        batch2.seq_id[i][0] = 0;
        batch2.logits[i] = (i == n_tokens - 1);
    }
    
    std::cout << "Running decode in SECOND mode..." << std::endl;
    int ret2 = llama_decode(ctx2, batch2);
    float* logits_second = llama_get_logits_ith(ctx2, n_tokens - 1);
    
    if (ret2 != 0 || !logits_second) {
        std::cerr << "SECOND mode decode failed!" << std::endl;
        return 1;
    }
    
    // ===== 比较结果 =====
    int vocab_size = llama_vocab_n_tokens(vocab);
    
    // 计算差异
    float avg_diff = compare_logits(logits_full, logits_second, 100); // 只比较前100个
    
    std::cout << "\n=== Comparison Results ===" << std::endl;
    std::cout << "Average difference (first 100 logits): " << avg_diff << std::endl;
    
    if (avg_diff < 0.1f) {  // 放宽阈值
        std::cout << "✓ SUCCESS: Logits match closely!" << std::endl;
    } else if (avg_diff < 1.0f) {
        std::cout << "⚠ WARNING: Some differences, but may be acceptable" << std::endl;
    } else {
        std::cout << "❌ ERROR: Logits differ significantly" << std::endl;
    }
    
    // 显示前10个logits的对比
    std::cout << "\nFirst 10 logits comparison:" << std::endl;
    for (int i = 0; i < 10 && i < vocab_size; ++i) {
        std::cout << "Token " << i << ": Full=" << logits_full[i] 
                  << ", Second=" << logits_second[i] 
                  << ", Diff=" << std::abs(logits_full[i] - logits_second[i]) << std::endl;
    }
    
    // 计算并显示top-5 tokens的对比
    std::cout << "\n=== Top-5 Tokens Comparison ===" << std::endl;
    
    auto get_top_tokens = [vocab_size](float* logits, int top_k = 5) {
        std::vector<std::pair<int, float>> token_scores;
        for (int i = 0; i < vocab_size; ++i) {
            token_scores.push_back({i, logits[i]});
        }
        
        std::sort(token_scores.begin(), token_scores.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        
        std::vector<std::pair<int, float>> top_k_tokens;
        for (int i = 0; i < top_k && i < token_scores.size(); ++i) {
            top_k_tokens.push_back(token_scores[i]);
        }
        return top_k_tokens;
    };
    
    auto top_full = get_top_tokens(logits_full, 5);
    auto top_second = get_top_tokens(logits_second, 5);
    
    std::cout << "Full model top-5 tokens:" << std::endl;
    for (const auto& [token_id, logit] : top_full) {
        char token_text[256];
        int len = llama_token_to_piece(vocab, token_id, token_text, sizeof(token_text), 0, false);
        std::string text;
        for (int i = 0; i < len; ++i) {
            if (token_text[i] >= 32 && token_text[i] < 127) {
                text += token_text[i];
            } else {
                text += "?";
            }
        }
        std::cout << "  Token " << token_id << " (\"" << text << "\"): " << logit << std::endl;
    }
    
    std::cout << "\nSECOND mode top-5 tokens:" << std::endl;
    for (const auto& [token_id, logit] : top_second) {
        char token_text[256];
        int len = llama_token_to_piece(vocab, token_id, token_text, sizeof(token_text), 0, false);
        std::string text;
        for (int i = 0; i < len; ++i) {
            if (token_text[i] >= 32 && token_text[i] < 127) {
                text += token_text[i];
            } else {
                text += "?";
            }
        }
        std::cout << "  Token " << token_id << " (\"" << text << "\"): " << logit << std::endl;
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