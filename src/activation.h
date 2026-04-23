#pragma once
#include "matrix.h"

class Activation {
public:
    // === ReLU ===
    static Matrix relu(const Matrix& input);
    static Matrix reluDerivative(const Matrix& input);  // 需要原始输入计算导数

    // === Sigmoid ===
    static Matrix sigmoid(const Matrix& input);
    static Matrix sigmoidDerivative(const Matrix& output); // 需要输出值计算导数

    // === Softmax (用于输出层) ===
    static Matrix softmax(const Matrix& input);  // 按行做 softmax

    // === 可选：Leaky ReLU ===
    static Matrix leakyRelu(const Matrix& input, double alpha = 0.01);
    static Matrix leakyReluDerivative(const Matrix& input, double alpha = 0.01);
};
