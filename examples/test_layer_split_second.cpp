// examples/test_layer_split_second_final.cpp
#include "llama.h"
#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <fstream>
#include <algorithm>
// 辅助函数：读取隐藏状态文件头信息
bool read_hidden_state_header(const std::string& filename, int& n_tokens, int& n_embd) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return false;
    }
    
    // 读取头信息
    file.read(reinterpret_cast<char*>(&n_tokens), sizeof(int));
    file.read(reinterpret_cast<char*>(&n_embd), sizeof(int));
    
    if (!file) {
        std::cerr << "Failed to read header" << std::endl;
        return false;
    }
    
    if (n_tokens <= 0 || n_embd <= 0) {
        std::cerr << "Invalid dimensions in file: tokens=" << n_tokens 
                  << ", embd=" << n_embd << std::endl;
        return false;
    }
    
    return true;
}

int main(int argc, char** argv) {
    std::cout << "=== Layer Split SECOND Mode Test ===" << std::endl;
    
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model_path> <hidden_state_file>" << std::endl;
        std::cerr << "Example: " << argv[0] << " model.gguf hidden_state_layer5.bin" << std::endl;
        return 1;
    }
    
    const char* model_path = argv[1];
    const char* hidden_state_file = argv[2];
    
    // 1. 读取隐藏状态文件头信息
    std::cout << "\n[1] Reading hidden state header..." << std::endl;
    int n_tokens = 0, n_embd = 0;
    if (!read_hidden_state_header(hidden_state_file, n_tokens, n_embd)) {
        std::cerr << "Failed to read hidden state file header" << std::endl;
        return 1;
    }
    
    std::cout << "Hidden state info:" << std::endl;
    std::cout << "  - n_tokens: " << n_tokens << std::endl;
    std::cout << "  - n_embd: " << n_embd << std::endl;
    
    // 2. 初始化模型参数
    std::cout << "\n[2] Initializing model..." << std::endl;
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    
    // 3. 加载模型
    std::cout << "Loading model from: " << model_path << std::endl;
    llama_model* model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }
    std::cout << "✓ Model loaded successfully" << std::endl;
    
    // 4. 检查模型层数
    int n_layers = llama_model_n_layer(model);
    std::cout << "Model has " << n_layers << " layers" << std::endl;
    
    // 5. 设置上下文参数（SECOND模式）
    std::cout << "\n[3] Setting context parameters (SECOND mode)..." << std::endl;
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 512;
    
    // 关键：设置为SECOND模式
    ctx_params.layer_split = 4; // 从第5层开始（0-indexed）
    ctx_params.layer_split_mode = LLAMA_LAYER_SPLIT_MODE_SECOND;
    ctx_params.layer_split_input = hidden_state_file;
    
    std::cout << "Layer split configuration:" << std::endl;
    std::cout << "  - layer_split: " << ctx_params.layer_split << std::endl;
    std::cout << "  - layer_split_mode: SECOND" << std::endl;
    std::cout << "  - layer_split_input: " << ctx_params.layer_split_input << std::endl;
    
    // 6. 创建上下文
    std::cout << "\n[4] Creating context..." << std::endl;
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "Failed to create context" << std::endl;
        llama_model_free(model);
        return 1;
    }
    std::cout << "✓ Context created successfully" << std::endl;
    
    // 7. 准备batch
    std::cout << "\n[5] Preparing batch..." << std::endl;
    std::cout << "Using " << n_tokens << " tokens (from hidden state file)" << std::endl;
    
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    
    // 在SECOND模式下，token内容不重要，但位置信息必须匹配
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i] = 1;  // 任意token，不会被使用
        batch.pos[i] = i;    // 关键：位置必须与生成隐藏状态时一致
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tokens - 1); // 只计算最后一个token
    }
    
    // 8. 执行解码
    std::cout << "\n[6] Executing decode (SECOND mode)..." << std::endl;
    std::cout << "Starting from layer " << ctx_params.layer_split << std::endl;
    std::cout << "Using hidden state from: " << hidden_state_file << std::endl;
    
    int ret = llama_decode(ctx, batch);
    
    if (ret != 0) {
        std::cerr << "Decode failed: " << ret << std::endl;
    } else {
        std::cout << "✓ Decode completed successfully" << std::endl;
        
        // 9. 获取logits
        std::cout << "\n[7] Getting results..." << std::endl;
        float* logits = llama_get_logits_ith(ctx, n_tokens - 1);
        if (logits) {
            // 获取词汇表
            const llama_vocab* vocab = llama_model_get_vocab(model);
            if (vocab) {
                int vocab_size = llama_vocab_n_tokens(vocab);
                
                std::cout << "Vocab size: " << vocab_size << std::endl;
                
                // 显示前10个logits
                std::cout << "First 10 logits: ";
                for (int i = 0; i < 10 && i < vocab_size; ++i) {
                    std::cout << logits[i] << " ";
                }
                std::cout << "..." << std::endl;
                
                // 找到最佳token（前1000个中）
                int search_limit = std::min(vocab_size, 1000);
                int best_token = 0;
                float best_logit = logits[0];
                for (int i = 1; i < search_limit; ++i) {
                    if (logits[i] > best_logit) {
                        best_logit = logits[i];
                        best_token = i;
                    }
                }
                
                std::cout << "\nBest token (in first " << search_limit << "):" << std::endl;
                std::cout << "  Token ID: " << best_token << std::endl;
                std::cout << "  Logit: " << best_logit << std::endl;
                
                // 转换为文本
                char token_text[256];
                int len = llama_token_to_piece(vocab, best_token, token_text, sizeof(token_text), 0, false);
                if (len > 0) {
                    std::cout << "  Text: \"";
                    for (int i = 0; i < len; ++i) {
                        if (token_text[i] >= 32 && token_text[i] < 127) {
                            std::cout << token_text[i];
                        } else {
                            std::cout << "?";
                        }
                    }
                    std::cout << "\"" << std::endl;
                }
                
                // 保存logits到文件
                std::string logits_filename = "logits_second_mode.bin";
                std::ofstream logits_file(logits_filename, std::ios::binary);
                if (logits_file) {
                    // 保存词汇表大小和logits
                    logits_file.write(reinterpret_cast<const char*>(&vocab_size), sizeof(int));
                    logits_file.write(reinterpret_cast<const char*>(logits), vocab_size * sizeof(float));
                    std::cout << "\n✓ Logits saved to " << logits_filename << std::endl;
                    std::cout << "  Size: " << vocab_size << " floats (" 
                              << vocab_size * sizeof(float) + sizeof(int) << " bytes)" << std::endl;
                }
                
                // 保存前100个logits的文本表示
                std::ofstream logits_text("logits_top100.txt");
                if (logits_text) {
                    logits_text << "Top 100 logits from SECOND mode:\n";
                    logits_text << "================================\n\n";
                    
                    // 创建索引-logit对
                    std::vector<std::pair<int, float>> indexed_logits;
                    for (int i = 0; i < 100 && i < vocab_size; ++i) {
                        indexed_logits.push_back(std::make_pair(i, logits[i]));
                    }
                    
                    // 按logit值排序
                    std::sort(indexed_logits.begin(), indexed_logits.end(),
                              [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                                  return a.second > b.second;
                              });
                    
                    for (int i = 0; i < indexed_logits.size(); ++i) {
                        int token_id = indexed_logits[i].first;
                        float token_logit = indexed_logits[i].second;
                        
                        char token_text[256];
                        int text_len = llama_token_to_piece(vocab, token_id, token_text, sizeof(token_text), 0, false);
                        
                        logits_text << i+1 << ". Token " << token_id << ": ";
                        if (text_len > 0) {
                            for (int j = 0; j < text_len; ++j) {
                                if (token_text[j] >= 32 && token_text[j] < 127) {
                                    logits_text << token_text[j];
                                } else {
                                    logits_text << "?";
                                }
                            }
                        } else {
                            logits_text << "[unprintable]";
                        }
                        logits_text << " (logit=" << token_logit << ")\n";
                    }
                    
                    std::cout << "✓ Top 100 logits saved to logits_top100.txt" << std::endl;
                }
            }
        } else {
            std::cerr << "Failed to get logits" << std::endl;
        }
    }
    
    // 10. 清理
    std::cout << "\n[8] Cleaning up..." << std::endl;
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    
    std::cout << "\n=== Test completed successfully ===" << std::endl;
    
    return 0;
}