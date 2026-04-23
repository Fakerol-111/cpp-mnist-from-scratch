#include <stdexcept>
#include <cmath>

#include "network.h"

Network::Network(const std::vector<int>& layer_sizes, const std::string& hidden_activation, const std::string& output_activation)
    : m_hidden_activation(hidden_activation), m_output_activation(output_activation) {
    for (size_t i = 0; i < layer_sizes.size() - 1; ++i) {
        std::string activation = (i == layer_sizes.size() - 2) ? m_output_activation : m_hidden_activation;
        m_layers.emplace_back(layer_sizes[i], layer_sizes[i + 1], activation);
    }
}

Matrix Network::forward(const Matrix& input) {
    Matrix output = input;
    m_layer_outputs.clear();
    for (DenseLayer& layer : m_layers) {
        output = layer.forward(output);
        m_layer_outputs.push_back(output); // 缓存每层输出
    }
    return output;
}

std::vector<int> Network::predict(const Matrix& input) {
    Matrix output = forward(input);
    std::vector<int> predictions(output.getRows());
    for (int i = 0; i < output.getRows(); ++i) {
        int maxIndex = 0;
        double maxValue = output.getElement(i, 0);
        for (int j = 1; j < output.getCols(); ++j) {
            double value = output.getElement(i, j);
            if (value > maxValue) {
                maxValue = value;
                maxIndex = j;
            }
        }
        predictions[i] = maxIndex;
    }
    return predictions;
}

double Network::trainStep(const Matrix& input, const Matrix& target, double learning_rate) {
    Matrix output = forward(input);
    double loss = computeLoss(output, target);

    // 计算输出层的梯度
    Matrix dOutput;
    if (m_output_activation == "softmax") {
        dOutput = output - target; // 交叉熵损失的梯度
    } else {
        throw std::runtime_error("Unsupported output activation for training: " + m_output_activation);
    }

    // 反向传播
    for (int i = static_cast<int>(m_layers.size()) - 1; i >= 0; --i) {
        dOutput = m_layers[i].backward(dOutput);
        m_layers[i].update(learning_rate);
    }

    return loss;
}

double Network::computeLoss(const Matrix& output, const Matrix& target) {
    double loss = 0.0;
    for (int i = 0; i < output.getRows(); ++i) {
        for (int j = 0; j < output.getCols(); ++j) {
            double yTrue = target.getElement(i, j);
            double yPred = output.getElement(i, j);
            if (yTrue > 0) {
                loss -= std::log(yPred + 1e-15); // 加小值防止 log(0)
            }
        }
    }
    return loss / output.getRows();
}

double Network::accuracy(const Matrix& input, const std::vector<int>& labels) {
    std::vector<int> predictions = predict(input);
    int correct = 0;
    for (size_t i = 0; i < predictions.size(); ++i) {
        if (predictions[i] == labels[i]) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / predictions.size();
}