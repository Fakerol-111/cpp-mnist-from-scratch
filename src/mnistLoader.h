#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <utility>
#include "matrix.h"

using std::vector;
using std::string;

class MnistLoader
{
public:
    MnistLoader(const string& images_path, const string& labels_path);
    std::pair<Matrix, Matrix> getBatch(int batch_size);

    void shuffle();
    int getNumSamples() const;
    bool isEpochEnd() const;
    void reset();
private:
    Matrix labelToOneHot(const vector<int>& labels, int num_classes=10);
    int readBigEndianInt(std::ifstream& file);
private:
    Matrix m_images;
    vector<int> m_labels;

    int m_current_index;
    int m_num_samples;
};
