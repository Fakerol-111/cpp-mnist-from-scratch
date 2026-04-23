#pragma once
#include "densyLayer.h"
#include "matrix.h"
#include <vector>
#include <string>

class Network {
public:
    // 构造函数：传入每层的神经元数量
    // 例如：{784, 128, 10} 表示 输入784 -> 隐藏128 -> 输出10
    Network(const std::vector<int>& layer_sizes, 
            const std::string& hidden_activation = "relu",
            const std::string& output_activation = "softmax");

    // === 前向传播 ===
    Matrix forward(const Matrix& input);

    // === 预测（返回类别索引） ===
    std::vector<int> predict(const Matrix& input);

    // === 训练一步（前向 + 反向 + 更新） ===
    double trainStep(const Matrix& input, const Matrix& target, double learning_rate);

    // === 计算损失（交叉熵） ===
    double computeLoss(const Matrix& output, const Matrix& target);

    // === 计算准确率 ===
    double accuracy(const Matrix& input, const std::vector<int>& labels);

private:
    std::vector<DenseLayer> m_layers;
    std::string m_hidden_activation;
    std::string m_output_activation;

    // 缓存每层的输出（反向传播需要）
    std::vector<Matrix> m_layer_outputs;
};
