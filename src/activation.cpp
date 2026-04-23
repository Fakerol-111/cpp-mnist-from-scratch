#include <algorithm>
#include <cmath>
#include <limits>

#include "activation.h"

Matrix Activation::relu(const Matrix& input) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        for (int j = 0; j < input.getCols(); ++j) {
            output.setElement(i, j, std::max(0.0, input.getElement(i, j)));
        }
    }
    return output;
}

Matrix Activation::reluDerivative(const Matrix& input) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        for (int j = 0; j < input.getCols(); ++j) {
            output.setElement(i, j, input.getElement(i, j) > 0 ? 1.0 : 0.0);
        }
    }
    return output;
}

Matrix Activation::sigmoid(const Matrix& input) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        for (int j = 0; j < input.getCols(); ++j) {
            double x = input.getElement(i, j);
            output.setElement(i, j, 1.0 / (1.0 + std::exp(-x)));
        }
    }
    return output;
}

Matrix Activation::sigmoidDerivative(const Matrix& output) {
    Matrix derivative(output.getRows(), output.getCols());
    for (int i = 0; i < output.getRows(); ++i) {
        for (int j = 0; j < output.getCols(); ++j) {
            double y = output.getElement(i, j);
            derivative.setElement(i, j, y * (1.0 - y));
        }
    }
    return derivative;
}

Matrix Activation::softmax(const Matrix& input) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        double maxVal = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < input.getCols(); ++j) {
            maxVal = std::max(maxVal, input.getElement(i, j));
        }

        double sumExp = 0.0;
        for (int j = 0; j < input.getCols(); ++j) {
            double expVal = std::exp(input.getElement(i, j) - maxVal);
            output.setElement(i, j, expVal);
            sumExp += expVal;
        }

        for (int j = 0; j < input.getCols(); ++j) {
            output.setElement(i, j, output.getElement(i, j) / sumExp);
        }
    }
    return output;
}

Matrix Activation::leakyRelu(const Matrix& input, double alpha) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        for (int j = 0; j < input.getCols(); ++j) {
            double x = input.getElement(i, j);
            output.setElement(i, j, x > 0 ? x : alpha * x);
        }
    }
    return output;
}

Matrix Activation::leakyReluDerivative(const Matrix& input, double alpha) {
    Matrix output(input.getRows(), input.getCols());
    for (int i = 0; i < input.getRows(); ++i) {
        for (int j = 0; j < input.getCols(); ++j) {
            double x = input.getElement(i, j);
            output.setElement(i, j, x > 0 ? 1.0 : alpha);
        }
    }
    return output;
}