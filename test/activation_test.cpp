#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../src/activation.h"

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

void assertMatrixShape(const Matrix& m, int rows, int cols) {
    assert(m.getRows() == rows);
    assert(m.getCols() == cols);
}

void test_relu() {
    Matrix input = makeMatrix({-2.0, -0.0, 0.0, 1.5, -3.2, 4.0}, 2, 3);
    Matrix output = Activation::relu(input);

    assertMatrixShape(output, 2, 3);
    assert(nearlyEqual(output.getElement(0, 0), 0.0));
    assert(nearlyEqual(output.getElement(0, 1), 0.0));
    assert(nearlyEqual(output.getElement(0, 2), 0.0));
    assert(nearlyEqual(output.getElement(1, 0), 1.5));
    assert(nearlyEqual(output.getElement(1, 1), 0.0));
    assert(nearlyEqual(output.getElement(1, 2), 4.0));

    cout << "test_relu passed." << endl;
}

void test_reluDerivative() {
    Matrix input = makeMatrix({-2.0, 0.0, 3.0, -0.1}, 2, 2);
    Matrix output = Activation::reluDerivative(input);

    assertMatrixShape(output, 2, 2);
    assert(nearlyEqual(output.getElement(0, 0), 0.0));
    assert(nearlyEqual(output.getElement(0, 1), 0.0));
    assert(nearlyEqual(output.getElement(1, 0), 1.0));
    assert(nearlyEqual(output.getElement(1, 1), 0.0));

    cout << "test_reluDerivative passed." << endl;
}

void test_sigmoid_and_derivative() {
    Matrix input = makeMatrix({-2.0, 0.0, 2.0}, 1, 3);
    Matrix output = Activation::sigmoid(input);

    assertMatrixShape(output, 1, 3);
    const double s0 = 1.0 / (1.0 + std::exp(2.0));
    const double s1 = 0.5;
    const double s2 = 1.0 / (1.0 + std::exp(-2.0));
    assert(nearlyEqual(output.getElement(0, 0), s0));
    assert(nearlyEqual(output.getElement(0, 1), s1));
    assert(nearlyEqual(output.getElement(0, 2), s2));

    Matrix derivative = Activation::sigmoidDerivative(output);
    assertMatrixShape(derivative, 1, 3);
    assert(nearlyEqual(derivative.getElement(0, 0), s0 * (1.0 - s0)));
    assert(nearlyEqual(derivative.getElement(0, 1), 0.25));
    assert(nearlyEqual(derivative.getElement(0, 2), s2 * (1.0 - s2)));

    cout << "test_sigmoid_and_derivative passed." << endl;
}

void test_softmax() {
    Matrix input = makeMatrix({1.0, 2.0, 3.0, -1.0, 0.0, 1.0}, 2, 3);
    Matrix output = Activation::softmax(input);

    assertMatrixShape(output, 2, 3);

    for (int r = 0; r < 2; ++r) {
        double sum = 0.0;
        for (int c = 0; c < 3; ++c) {
            const double v = output.getElement(r, c);
            assert(v > 0.0 && v < 1.0);
            sum += v;
        }
        assert(nearlyEqual(sum, 1.0));
    }

    const double e1 = std::exp(1.0 - 3.0);
    const double e2 = std::exp(2.0 - 3.0);
    const double e3 = 1.0;
    const double denom0 = e1 + e2 + e3;
    assert(nearlyEqual(output.getElement(0, 0), e1 / denom0));
    assert(nearlyEqual(output.getElement(0, 1), e2 / denom0));
    assert(nearlyEqual(output.getElement(0, 2), e3 / denom0));

    cout << "test_softmax passed." << endl;
}

void test_leakyRelu_and_derivative() {
    Matrix input = makeMatrix({-2.0, -0.5, 0.0, 3.0}, 2, 2);
    Matrix output = Activation::leakyRelu(input);

    assertMatrixShape(output, 2, 2);
    assert(nearlyEqual(output.getElement(0, 0), -0.02));
    assert(nearlyEqual(output.getElement(0, 1), -0.005));
    assert(nearlyEqual(output.getElement(1, 0), 0.0));
    assert(nearlyEqual(output.getElement(1, 1), 3.0));

    Matrix custom = Activation::leakyRelu(input, 0.2);
    assert(nearlyEqual(custom.getElement(0, 0), -0.4));
    assert(nearlyEqual(custom.getElement(0, 1), -0.1));
    assert(nearlyEqual(custom.getElement(1, 0), 0.0));
    assert(nearlyEqual(custom.getElement(1, 1), 3.0));

    Matrix derivative = Activation::leakyReluDerivative(input);
    assert(nearlyEqual(derivative.getElement(0, 0), 0.01));
    assert(nearlyEqual(derivative.getElement(0, 1), 0.01));
    assert(nearlyEqual(derivative.getElement(1, 0), 0.01));
    assert(nearlyEqual(derivative.getElement(1, 1), 1.0));

    Matrix customDerivative = Activation::leakyReluDerivative(input, 0.2);
    assert(nearlyEqual(customDerivative.getElement(0, 0), 0.2));
    assert(nearlyEqual(customDerivative.getElement(0, 1), 0.2));
    assert(nearlyEqual(customDerivative.getElement(1, 0), 0.2));
    assert(nearlyEqual(customDerivative.getElement(1, 1), 1.0));

    cout << "test_leakyRelu_and_derivative passed." << endl;
}

}  // namespace

int main() {
    test_relu();
    test_reluDerivative();
    test_sigmoid_and_derivative();
    test_softmax();
    test_leakyRelu_and_derivative();

    cout << "All Activation tests passed." << endl;
    system("pause");
    return 0;
}