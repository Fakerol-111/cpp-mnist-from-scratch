# pragma once

#include <vector>
using std::vector;

class Matrix {
public:
    // 不涉及计算的成员函数
    Matrix(int r, int c);
    Matrix();
    Matrix(const vector<double>& data, int r, int c);
    int getRows() const;
    int getCols() const;
    double getElement(int r, int c) const;
    vector<vector<double>> to2DVector() const;
    void print() const;
    void randomize(double minValue, double maxValue);
    void setElement(int r, int c, double value);
    void fill(double value);


public:
    //计算相关
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(double scalar) const;
    Matrix operator/(double scalar) const;
    Matrix transpose() const;

    Matrix matrixMultiply(const Matrix& other) const;
    Matrix hadamardProduct(const Matrix& other) const;

private:
    vector<double> matrix;
    int rows;
    int cols;
};