#include <random>
#include <cmath>
#include <stdexcept>

#include "activation.h"
#include "densyLayer.h"

DenseLayer::DenseLayer(int input_size, int output_size, const std::string& activation)
    : m_input_size(input_size), m_output_size(output_size), m_activation(activation) {
    initializeWeights();
}

void DenseLayer::initializeWeights() {
    // 使用简单的随机初始化，范围在 [-0.1, 0.1]
    m_weights = Matrix(m_input_size, m_output_size);
    m_biases = Matrix(1, m_output_size);
    m_dWeights = Matrix(m_input_size, m_output_size);
    m_dBiases = Matrix(1, m_output_size);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(-0.1, 0.1);

    for (int i = 0; i < m_input_size; ++i) {
        for (int j = 0; j < m_output_size; ++j) {
            m_weights.setElement(i, j, dis(gen));
        }
    }
    for (int j = 0; j < m_output_size; ++j) {
        m_biases.setElement(0, j, dis(gen));
    }
}

Matrix DenseLayer::forward(const Matrix& input) {
    m_input = input; // 缓存输入以供反向传播使用
    
    int batch_size = input.getRows();

    Matrix batch_biases(batch_size, m_output_size);
    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < m_output_size; ++j) {
            batch_biases.setElement(i, j, m_biases.getElement(0, j));
        }
    }   
    m_z = input.matrixMultiply(m_weights)+ batch_biases ; // Z = XW + B

    if (m_activation == "relu") {
        return Activation::relu(m_z);
    } else if (m_activation == "sigmoid") {
        return Activation::sigmoid(m_z);
    } else if (m_activation == "softmax") {
        return Activation::softmax(m_z);
    } else {
        throw std::runtime_error("Unsupported activation function: " + m_activation);
    }
}

Matrix DenseLayer::backward(const Matrix& dOutput) {
    Matrix dZ;
    if (m_activation == "relu") {
        dZ = dOutput.hadamardProduct(Activation::reluDerivative(m_z));
    } else if (m_activation == "sigmoid") {
        dZ = dOutput.hadamardProduct(Activation::sigmoidDerivative(Activation::sigmoid(m_z)));
    } else if (m_activation == "softmax") {
        // 对于 softmax + 交叉熵，dZ 已经是正确的梯度
        dZ = dOutput;
    } else {
        throw std::runtime_error("Unsupported activation function: " + m_activation);
    }

    // 计算权重和偏置的梯度
    const int batch_size = dZ.getRows();
    m_dWeights = m_input.transpose().matrixMultiply(dZ);
    m_dBiases = Matrix(1, m_output_size);
    for (int j = 0; j < m_output_size; ++j) {
        double sum = 0.0;
        for (int i = 0; i < dZ.getRows(); ++i) {
            sum += dZ.getElement(i, j);
        }
        m_dBiases.setElement(0, j, sum / batch_size);
    }

    m_dWeights = m_dWeights / batch_size;

    // 计算传递给上一层的梯度
    return dZ.matrixMultiply(m_weights.transpose());
}

void DenseLayer::update(double learning_rate) {
    m_weights = m_weights - m_dWeights * learning_rate;
    m_biases = m_biases - m_dBiases * learning_rate;

    m_dWeights.fill(0.0);
    m_dBiases.fill(0.0);
}