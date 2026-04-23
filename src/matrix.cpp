#include<vector>
#include<cassert>
#include<iostream>
#include "matrix.h"
using std::vector;
using std::cout;
using std::endl;


Matrix::Matrix(int r, int c)
:rows(r), cols(c), matrix(r * c, 0.0)
{

}

Matrix::Matrix()
:rows(0), cols(0), matrix()
{

}

Matrix::Matrix(const vector<double>& data, int r, int c)
:rows(r), cols(c), matrix(data)
{

}
int Matrix::getRows() const {
    return rows;
}
int Matrix::getCols() const {
    return cols;
}
double Matrix::getElement(int r, int c) const {
    assert(r >= 0 && r < rows);
    assert(c >= 0 && c < cols);
    return matrix[r * cols + c];
}
vector<vector<double>> Matrix::to2DVector() const {
    vector<vector<double>> result(rows, vector<double>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result[i][j] = matrix[i * cols + j];
        }
    }
    return result;
}
void Matrix::print() const {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << matrix[i * cols + j] << " ";
        }
        std::cout << std::endl;
    }
}
void Matrix::randomize(double minValue, double maxValue) {
    for (int i = 0; i < rows * cols; ++i) {
        matrix[i] = minValue + static_cast<double>(rand()) / RAND_MAX * (maxValue - minValue);
    }
}
void Matrix::setElement(int r, int c, double value) {
    assert(r >= 0 && r < rows);
    assert(c >= 0 && c < cols);
    matrix[r * cols + c] = value;
}
void Matrix::fill(double value) {
    std::fill(matrix.begin(), matrix.end(), value);
}

Matrix Matrix::operator+(const Matrix& other) const {
    assert(rows == other.rows && cols == other.cols && "Matrix dimensions must match for addition.");
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.matrix[i] = matrix[i] + other.matrix[i];
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    assert(rows == other.rows && cols == other.cols && "Matrix dimensions must match for subtraction.");
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.matrix[i] = matrix[i] - other.matrix[i];
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.matrix[i] = matrix[i] * scalar;
    }
    return result;
}

Matrix Matrix::operator/(double scalar) const {
    assert(scalar != 0 && "Division by zero is not allowed.");
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.matrix[i] = matrix[i] / scalar;
    }
    return result;
}

Matrix Matrix::transpose() const {
    Matrix result(cols, rows);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result.matrix[j * rows + i] = matrix[i * cols + j];
        }
    }
    return result;
}

Matrix Matrix::matrixMultiply(const Matrix& other) const {
    assert(cols == other.rows && "Matrix dimensions must match for multiplication.");
    Matrix result(rows, other.cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < other.cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < cols; ++k) {
                sum += matrix[i * cols + k] * other.matrix[k * other.cols + j];
            }
            result.matrix[i * other.cols + j] = sum;
        }
    }
    return result;
}

Matrix Matrix::hadamardProduct(const Matrix& other) const {
    assert(rows == other.rows && cols == other.cols && "Matrix dimensions must match for Hadamard product.");
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.matrix[i] = matrix[i] * other.matrix[i];
    }
    return result;
}

