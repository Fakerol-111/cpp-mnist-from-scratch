#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../src/network.h"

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

void test_forward_shape_and_softmax_range() {
    Network net({2, 4, 3}, "relu", "softmax");
    Matrix input = makeMatrix({1.0, 2.0, 3.0, 4.0}, 2, 2);

    Matrix output = net.forward(input);
    assert(output.getRows() == 2);
    assert(output.getCols() == 3);

    for (int r = 0; r < output.getRows(); ++r) {
        double sum = 0.0;
        for (int c = 0; c < output.getCols(); ++c) {
            double v = output.getElement(r, c);
            assert(v > 0.0);
            assert(v < 1.0);
            sum += v;
        }
        assert(nearlyEqual(sum, 1.0, 1e-8));
    }

    cout << "test_forward_shape_and_softmax_range passed." << endl;
}

void test_predict_and_accuracy_consistency() {
    Network net({2, 5, 3}, "relu", "softmax");
    Matrix input = makeMatrix({0.2, -0.5, 1.0, 0.3, -0.7, 0.9}, 3, 2);

    vector<int> preds = net.predict(input);
    assert(preds.size() == 3);
    for (int p : preds) {
        assert(p >= 0 && p < 3);
    }

    // 用模型自己预测的标签作为真值，准确率应为 1。
    double acc = net.accuracy(input, preds);
    assert(nearlyEqual(acc, 1.0));

    cout << "test_predict_and_accuracy_consistency passed." << endl;
}

void test_computeLoss_manual_value() {
    Network net({2, 3}, "relu", "softmax");

    Matrix output = makeMatrix({
        0.7, 0.2, 0.1,
        0.1, 0.8, 0.1
    }, 2, 3);
    Matrix target = makeMatrix({
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0
    }, 2, 3);

    double loss = net.computeLoss(output, target);
    double expected = (-std::log(0.7 + 1e-15) - std::log(0.8 + 1e-15)) / 2.0;
    assert(nearlyEqual(loss, expected, 1e-12));

    cout << "test_computeLoss_manual_value passed." << endl;
}

void test_trainStep_runs_and_zero_lr_keeps_output() {
    Network net({2, 4, 3}, "relu", "softmax");
    Matrix input = makeMatrix({1.0, 0.0, 0.0, 1.0}, 2, 2);
    Matrix target = makeMatrix({
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0
    }, 2, 3);

    Matrix before = net.forward(input);
    double loss = net.trainStep(input, target, 0.0);
    Matrix after = net.forward(input);

    assert(loss >= 0.0);
    for (int r = 0; r < before.getRows(); ++r) {
        for (int c = 0; c < before.getCols(); ++c) {
            assert(nearlyEqual(before.getElement(r, c), after.getElement(r, c), 1e-12));
        }
    }

    cout << "test_trainStep_runs_and_zero_lr_keeps_output passed." << endl;
}

void test_trainStep_unsupported_output_activation_throws() {
    Network net({2, 3}, "relu", "sigmoid");
    Matrix input = makeMatrix({1.0, 2.0}, 1, 2);
    Matrix target = makeMatrix({1.0, 0.0, 0.0}, 1, 3);

    bool thrown = false;
    try {
        (void)net.trainStep(input, target, 0.1);
    } catch (const std::runtime_error& e) {
        thrown = std::string(e.what()).find("Unsupported output activation") != std::string::npos;
    }
    assert(thrown);

    cout << "test_trainStep_unsupported_output_activation_throws passed." << endl;
}

}  // namespace

int main() {
    test_forward_shape_and_softmax_range();
    test_predict_and_accuracy_consistency();
    test_computeLoss_manual_value();
    test_trainStep_runs_and_zero_lr_keeps_output();
    test_trainStep_unsupported_output_activation_throws();

    cout << "All Network tests passed." << endl;
    system("pause");
    return 0;
}
