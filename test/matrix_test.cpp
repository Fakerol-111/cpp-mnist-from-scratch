#include <iostream>
#include <vector>
#include <cassert>
#include <cstdlib>
#include "../src/matrix.h"
using std::cout;
using std::endl;
using std::vector;

void test_constructor_and_basic() {
	Matrix m1(2, 3);
	cout << "m1 (2x3 zero matrix):" << endl;
	m1.print();
	assert(m1.getRows() == 2);
	assert(m1.getCols() == 3);
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 3; ++j)
			assert(m1.getElement(i, j) == 0.0);

	vector<double> data = {1, 2, 3, 4, 5, 6};
	Matrix m2(data, 2, 3);
	cout << "m2 (from data):" << endl;
	m2.print();
	assert(m2.getRows() == 2);
	assert(m2.getCols() == 3);
	assert(m2.getElement(1, 2) == 6);
	cout << "Constructor and basic get/set test passed." << endl;
}

void test_setElement_and_fill() {
	Matrix m(2, 2);
	m.setElement(0, 0, 5.5);
	cout << "After setElement(0,0,5.5):" << endl;
	m.print();
	assert(m.getElement(0, 0) == 5.5);
	m.fill(3.14);
	cout << "After fill(3.14):" << endl;
	m.print();
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 2; ++j)
			assert(m.getElement(i, j) == 3.14);
	cout << "setElement and fill test passed." << endl;
}

void test_to2DVector_and_print() {
	vector<double> data = {1, 2, 3, 4};
	Matrix m(data, 2, 2);
	cout << "Matrix for to2DVector test:" << endl;
	m.print();
	auto v2d = m.to2DVector();
	assert(v2d.size() == 2 && v2d[0].size() == 2);
	assert(v2d[1][1] == 4);
	cout << "2D vector result:" << endl;
	for (const auto& row : v2d) {
		for (double v : row) cout << v << " ";
		cout << endl;
	}
	cout << "to2DVector test passed. Print output above." << endl;
}

void test_randomize() {
	Matrix m(2, 2);
	m.randomize(1.0, 2.0);
	cout << "Randomized matrix (range 1.0~2.0):" << endl;
	m.print();
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 2; ++j) {
			double val = m.getElement(i, j);
			assert(val >= 1.0 && val <= 2.0);
		}
	cout << "randomize test passed." << endl;
}

void test_add_sub_scalar() {
	vector<double> data1 = {1, 2, 3, 4};
	vector<double> data2 = {4, 3, 2, 1};
	Matrix m1(data1, 2, 2);
	Matrix m2(data2, 2, 2);
	cout << "m1:" << endl; m1.print();
	cout << "m2:" << endl; m2.print();
	Matrix sum = m1 + m2;
	cout << "m1 + m2:" << endl; sum.print();
	Matrix diff = m1 - m2;
	cout << "m1 - m2:" << endl; diff.print();
	assert(sum.getElement(0, 0) == 5);
	assert(diff.getElement(1, 1) == 3);
	Matrix mul = m1 * 2.0;
	cout << "m1 * 2.0:" << endl; mul.print();
	Matrix div = m2 / 2.0;
	cout << "m2 / 2.0:" << endl; div.print();
	assert(mul.getElement(0, 1) == 4);
	assert(div.getElement(1, 0) == 1);
	cout << "+, -, *, / test passed." << endl;
}

void test_transpose() {
	vector<double> data = {1, 2, 3, 4, 5, 6};
	Matrix m(data, 2, 3);
	cout << "Original matrix for transpose:" << endl;
	m.print();
	Matrix t = m.transpose();
	cout << "Transposed matrix:" << endl;
	t.print();
	assert(t.getRows() == 3 && t.getCols() == 2);
	assert(t.getElement(1, 0) == 2);
	assert(t.getElement(2, 1) == 6);
	cout << "transpose test passed." << endl;
}

void test_matrixMultiply() {
	vector<double> data1 = {1, 2, 3, 4, 5, 6}; // 2x3
	vector<double> data2 = {7, 8, 9, 10, 11, 12}; // 3x2
	Matrix m1(data1, 2, 3);
	Matrix m2(data2, 3, 2);
	cout << "m1 for matrixMultiply:" << endl; m1.print();
	cout << "m2 for matrixMultiply:" << endl; m2.print();
	Matrix prod = m1.matrixMultiply(m2);
	cout << "m1 * m2:" << endl; prod.print();
	assert(prod.getRows() == 2 && prod.getCols() == 2);
	assert(prod.getElement(0, 0) == 58); // 1*7+2*9+3*11
	assert(prod.getElement(1, 1) == 154); // 4*8+5*10+6*12
	cout << "matrixMultiply test passed." << endl;
}

void test_hadamardProduct() {
	vector<double> data1 = {1, 2, 3, 4};
	vector<double> data2 = {2, 3, 4, 5};
	Matrix m1(data1, 2, 2);
	Matrix m2(data2, 2, 2);
	cout << "m1 for hadamardProduct:" << endl; m1.print();
	cout << "m2 for hadamardProduct:" << endl; m2.print();
	Matrix h = m1.hadamardProduct(m2);
	cout << "Hadamard product result:" << endl; h.print();
	assert(h.getElement(0, 0) == 2);
	assert(h.getElement(1, 1) == 20);
	cout << "hadamardProduct test passed." << endl;
}

int main() {
	test_constructor_and_basic();
	test_setElement_and_fill();
	test_to2DVector_and_print();
	test_randomize();
	test_add_sub_scalar();
	test_transpose();
	test_matrixMultiply();
	test_hadamardProduct();
	cout << "All matrix tests passed!" << endl;

    system("pause");

	return 0;
}
