#pragma once
#include "matrix.h"
#include <string>

class DenseLayer {
public:
    // 构造函数：输入维度、输出维度、激活函数类型
    DenseLayer(int input_size, int output_size, const std::string& activation = "relu");

    // === 前向传播 ===
    Matrix forward(const Matrix& input);

    // === 反向传播 ===
    // 输入：上一层传来的梯度 dLoss/dOutput
    // 返回：传递给下一层的梯度 dLoss/dInput
    Matrix backward(const Matrix& dOutput);

    // === 权重更新 (SGD) ===
    void update(double learning_rate);

    // === 获取梯度 (用于调试) ===
    const Matrix& getWeights() const { return m_weights; }
    const Matrix& getBiases() const { return m_biases; }
    const Matrix& getDWeights() const { return m_dWeights; }
    const Matrix& getDBiases() const { return m_dBiases; }

private:
    // === 参数 ===
    Matrix m_weights;      // 权重 [input_size, output_size]
    Matrix m_biases;       // 偏置 [1, output_size]
    
    // === 梯度 ===
    Matrix m_dWeights;     // 权重梯度 [input_size, output_size]
    Matrix m_dBiases;      // 偏置梯度 [1, output_size]
    
    // === 缓存 (反向传播需要) ===
    Matrix m_input;        // 前向传播的输入
    Matrix m_z;            // 激活前的值 Z = XW + B
    
    // === 配置 ===
    int m_input_size;
    int m_output_size;
    std::string m_activation;
    
private:
    // === 权重初始化 ===
    void initializeWeights();
};
