#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/densyLayer.h"

using std::cout;
using std::endl;
using std::vector;

namespace {

bool nearlyEqual(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

Matrix makeMatrix(const vector<double>& data, int rows, int cols) {
    return Matrix(data, rows, cols);
}

void setMatrixValues(Matrix& m, const vector<double>& values) {
    assert(static_cast<int>(values.size()) == m.getRows() * m.getCols());
    int idx = 0;
    for (int r = 0; r < m.getRows(); ++r) {
        for (int c = 0; c < m.getCols(); ++c) {
            m.setElement(r, c, values[idx++]);
        }
    }
}

void setParams(DenseLayer& layer, const vector<double>& wValues, const vector<double>& bValues) {
    Matrix& w = const_cast<Matrix&>(layer.getWeights());
    Matrix& b = const_cast<Matrix&>(layer.getBiases());
    setMatrixValues(w, wValues);
    setMatrixValues(b, bValues);
}

void assertMatrixValue(const Matrix& m, int r, int c, double expected, double eps = 1e-9) {
    assert(nearlyEqual(m.getElement(r, c), expected, eps));
}

void test_constructor_and_getters_shape() {
    DenseLayer layer(3, 2, "relu");
    assert(layer.getWeights().getRows() == 3);
    assert(layer.getWeights().getCols() == 2);
    assert(layer.getBiases().getRows() == 1);
    assert(layer.getBiases().getCols() == 2);
    assert(layer.getDWeights().getRows() == 3);
    assert(layer.getDWeights().getCols() == 2);
    assert(layer.getDBiases().getRows() == 1);
    assert(layer.getDBiases().getCols() == 2);
    cout << "test_constructor_and_getters_shape passed." << endl;
}

void test_forward_relu_backward_update_and_getters() {
    DenseLayer layer(2, 2, "relu");
    setParams(layer, {1.0, -1.0, 0.5, 2.0}, {0.1, -0.2});

    Matrix input = makeMatrix({1.0, 2.0, 3.0, 4.0}, 2, 2);
    Matrix output = layer.forward(input);

    assert(output.getRows() == 2);
    assert(output.getCols() == 2);
    assertMatrixValue(output, 0, 0, 2.1);
    assertMatrixValue(output, 0, 1, 2.8);
    assertMatrixValue(output, 1, 0, 5.1);
    assertMatrixValue(output, 1, 1, 4.8);

    Matrix dOutput = makeMatrix({1.0, 2.0, 3.0, 4.0}, 2, 2);
    Matrix dInput = layer.backward(dOutput);

    assert(dInput.getRows() == 2);
    assert(dInput.getCols() == 2);
    assertMatrixValue(dInput, 0, 0, -1.0);
    assertMatrixValue(dInput, 0, 1, 4.5);
    assertMatrixValue(dInput, 1, 0, -1.0);
    assertMatrixValue(dInput, 1, 1, 9.5);

    const Matrix& dW = layer.getDWeights();
    const Matrix& dB = layer.getDBiases();
    assertMatrixValue(dW, 0, 0, 10.0);
    assertMatrixValue(dW, 0, 1, 14.0);
    assertMatrixValue(dW, 1, 0, 14.0);
    assertMatrixValue(dW, 1, 1, 20.0);
    assertMatrixValue(dB, 0, 0, 4.0);
    assertMatrixValue(dB, 0, 1, 6.0);

    layer.update(0.1);

    const Matrix& newW = layer.getWeights();
    const Matrix& newB = layer.getBiases();
    assertMatrixValue(newW, 0, 0, 0.0);
    assertMatrixValue(newW, 0, 1, -2.4);
    assertMatrixValue(newW, 1, 0, -0.9);
    assertMatrixValue(newW, 1, 1, 0.0);
    assertMatrixValue(newB, 0, 0, -0.3);
    assertMatrixValue(newB, 0, 1, -0.8);

    const Matrix& clearedDW = layer.getDWeights();
    const Matrix& clearedDB = layer.getDBiases();
    assertMatrixValue(clearedDW, 0, 0, 0.0);
    assertMatrixValue(clearedDW, 0, 1, 0.0);
    assertMatrixValue(clearedDW, 1, 0, 0.0);
    assertMatrixValue(clearedDW, 1, 1, 0.0);
    assertMatrixValue(clearedDB, 0, 0, 0.0);
    assertMatrixValue(clearedDB, 0, 1, 0.0);

    cout << "test_forward_relu_backward_update_and_getters passed." << endl;
}

void test_sigmoid_path() {
    DenseLayer layer(2, 1, "sigmoid");
    setParams(layer, {0.0, 0.0}, {0.0});

    Matrix input = makeMatrix({1.0, 2.0, 3.0, 4.0}, 2, 2);
    Matrix output = layer.forward(input);
    assert(output.getRows() == 2);
    assert(output.getCols() == 1);
    assertMatrixValue(output, 0, 0, 0.5);
    assertMatrixValue(output, 1, 0, 0.5);

    Matrix dOutput = makeMatrix({1.0, 1.0}, 2, 1);
    Matrix dInput = layer.backward(dOutput);
    assert(dInput.getRows() == 2);
    assert(dInput.getCols() == 2);
    assertMatrixValue(dInput, 0, 0, 0.0);
    assertMatrixValue(dInput, 0, 1, 0.0);
    assertMatrixValue(dInput, 1, 0, 0.0);
    assertMatrixValue(dInput, 1, 1, 0.0);

    const Matrix& dW = layer.getDWeights();
    const Matrix& dB = layer.getDBiases();
    assertMatrixValue(dW, 0, 0, 1.0);
    assertMatrixValue(dW, 1, 0, 1.5);
    assertMatrixValue(dB, 0, 0, 0.5);

    cout << "test_sigmoid_path passed." << endl;
}

void test_softmax_path() {
    DenseLayer layer(3, 3, "softmax");
    setParams(layer, {
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0
    }, {0.0, 0.0, 0.0});

    Matrix input = makeMatrix({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 2, 3);
    Matrix output = layer.forward(input);
    assert(output.getRows() == 2);
    assert(output.getCols() == 3);

    const double uniform = 1.0 / 3.0;
    for (int r = 0; r < 2; ++r) {
        double sum = 0.0;
        for (int c = 0; c < 3; ++c) {
            assertMatrixValue(output, r, c, uniform, 1e-8);
            sum += output.getElement(r, c);
        }
        assert(nearlyEqual(sum, 1.0, 1e-8));
    }

    Matrix dOutput = makeMatrix({
        0.1, -0.2, 0.3,
        0.4, 0.0, -0.1
    }, 2, 3);
    Matrix dInput = layer.backward(dOutput);

    assert(dInput.getRows() == 2);
    assert(dInput.getCols() == 3);
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            assertMatrixValue(dInput, r, c, 0.0);
        }
    }

    const Matrix& dW = layer.getDWeights();
    const Matrix& dB = layer.getDBiases();
    assertMatrixValue(dW, 0, 0, 1.7);
    assertMatrixValue(dW, 0, 1, -0.2);
    assertMatrixValue(dW, 0, 2, -0.1);
    assertMatrixValue(dW, 1, 0, 2.2);
    assertMatrixValue(dW, 1, 1, -0.4);
    assertMatrixValue(dW, 1, 2, 0.1);
    assertMatrixValue(dW, 2, 0, 2.7);
    assertMatrixValue(dW, 2, 1, -0.6);
    assertMatrixValue(dW, 2, 2, 0.3);
    assertMatrixValue(dB, 0, 0, 0.5);
    assertMatrixValue(dB, 0, 1, -0.2);
    assertMatrixValue(dB, 0, 2, 0.2);

    cout << "test_softmax_path passed." << endl;
}

void test_unsupported_activation_throws() {
    DenseLayer layer(2, 2, "tanh");
    Matrix input = makeMatrix({1.0, 2.0}, 1, 2);
    Matrix dOutput = makeMatrix({1.0, 1.0}, 1, 2);

    bool forwardThrown = false;
    try {
        (void)layer.forward(input);
    } catch (const std::runtime_error& e) {
        forwardThrown = std::string(e.what()).find("Unsupported activation function") != std::string::npos;
    }
    assert(forwardThrown);

    bool backwardThrown = false;
    try {
        (void)layer.backward(dOutput);
    } catch (const std::runtime_error& e) {
        backwardThrown = std::string(e.what()).find("Unsupported activation function") != std::string::npos;
    }
    assert(backwardThrown);

    cout << "test_unsupported_activation_throws passed." << endl;
}

}  // namespace

int main() {
    test_constructor_and_getters_shape();
    test_forward_relu_backward_update_and_getters();
    test_sigmoid_path();
    test_softmax_path();
    test_unsupported_activation_throws();

    cout << "All DenseLayer tests passed." << endl;

    system("pause");
    return 0;
}
