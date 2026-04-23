#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/mnistLoader.h"

using std::cout;
using std::endl;
using std::string;
using std::vector;

namespace {

bool nearlyEqual(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

int readBigEndianInt(std::ifstream& in) {
    unsigned char bytes[4];
    in.read(reinterpret_cast<char*>(bytes), 4);
    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

struct MnistHeader {
    int imageMagic;
    int sampleCount;
    int rows;
    int cols;
    int labelMagic;
    int labelCount;
};

MnistHeader readHeaders(const std::filesystem::path& imagePath, const std::filesystem::path& labelPath) {
    std::ifstream imageIn(imagePath, std::ios::binary);
    std::ifstream labelIn(labelPath, std::ios::binary);
    assert(imageIn.is_open());
    assert(labelIn.is_open());

    MnistHeader h;
    h.imageMagic = readBigEndianInt(imageIn);
    h.sampleCount = readBigEndianInt(imageIn);
    h.rows = readBigEndianInt(imageIn);
    h.cols = readBigEndianInt(imageIn);
    h.labelMagic = readBigEndianInt(labelIn);
    h.labelCount = readBigEndianInt(labelIn);
    return h;
}

void readSamples(
    const std::filesystem::path& imagePath,
    const std::filesystem::path& labelPath,
    int sampleCount,
    int rows,
    int cols,
    vector<vector<unsigned char>>& images,
    vector<unsigned char>& labels) {

    std::ifstream imageIn(imagePath, std::ios::binary);
    std::ifstream labelIn(labelPath, std::ios::binary);
    assert(imageIn.is_open());
    assert(labelIn.is_open());

    (void)readBigEndianInt(imageIn);
    (void)readBigEndianInt(imageIn);
    (void)readBigEndianInt(imageIn);
    (void)readBigEndianInt(imageIn);
    (void)readBigEndianInt(labelIn);
    (void)readBigEndianInt(labelIn);

    images.assign(sampleCount, vector<unsigned char>(rows * cols));
    labels.assign(sampleCount, 0);

    for (int i = 0; i < sampleCount; ++i) {
        imageIn.read(reinterpret_cast<char*>(images[i].data()), rows * cols);
        labelIn.read(reinterpret_cast<char*>(&labels[i]), 1);
        assert(imageIn.good());
        assert(labelIn.good());
    }
}

unsigned char readFirstLabel(const std::filesystem::path& labelPath) {
    std::ifstream labelIn(labelPath, std::ios::binary);
    assert(labelIn.is_open());

    (void)readBigEndianInt(labelIn);
    (void)readBigEndianInt(labelIn);

    unsigned char label = 0;
    labelIn.read(reinterpret_cast<char*>(&label), 1);
    assert(labelIn.good());
    return label;
}

void assertOneHotRow(const Matrix& y, int row, int expectedClass) {
    int hotIndex = -1;
    double sum = 0.0;
    for (int c = 0; c < y.getCols(); ++c) {
        const double v = y.getElement(row, c);
        if (nearlyEqual(v, 1.0)) {
            hotIndex = c;
        }
        sum += v;
    }

    assert(hotIndex == expectedClass);
    assert(nearlyEqual(sum, 1.0));
}

void test_constructor_and_first_batch_matches_real_file(const std::filesystem::path& root) {
    const auto imagePath = root / "mnist_data" / "t10k-images-idx3-ubyte";
    const auto labelPath = root / "mnist_data" / "t10k-labels-idx1-ubyte";

    assert(std::filesystem::exists(imagePath));
    assert(std::filesystem::exists(labelPath));

    const MnistHeader h = readHeaders(imagePath, labelPath);
    assert(h.imageMagic == 2051);
    assert(h.labelMagic == 2049);
    assert(h.sampleCount == h.labelCount);
    assert(h.rows == 28);
    assert(h.cols == 28);

    const int checkCount = 16;
    vector<vector<unsigned char>> expectedImages;
    vector<unsigned char> expectedLabels;
    readSamples(imagePath, labelPath, checkCount, h.rows, h.cols, expectedImages, expectedLabels);

    MnistLoader loader(imagePath.string(), labelPath.string());
    assert(loader.getNumSamples() == h.sampleCount);
    assert(!loader.isEpochEnd());

    auto batch = loader.getBatch(checkCount);
    Matrix x = batch.first;
    Matrix y = batch.second;

    assert(x.getRows() == checkCount);
    assert(x.getCols() == h.rows * h.cols);
    assert(y.getRows() == checkCount);
    assert(y.getCols() == 10);

    for (int r = 0; r < checkCount; ++r) {
        for (int c = 0; c < h.rows * h.cols; ++c) {
            const double expected = static_cast<double>(expectedImages[r][c]) / 255.0;
            assert(nearlyEqual(x.getElement(r, c), expected));
        }
        assertOneHotRow(y, r, expectedLabels[r]);
    }

    cout << "test_constructor_and_first_batch_matches_real_file passed." << endl;
}

void test_getBatch_epoch_and_reset_with_real_data(const std::filesystem::path& root) {
    const auto imagePath = root / "mnist_data" / "t10k-images-idx3-ubyte";
    const auto labelPath = root / "mnist_data" / "t10k-labels-idx1-ubyte";

    const MnistHeader h = readHeaders(imagePath, labelPath);
    MnistLoader loader(imagePath.string(), labelPath.string());

    bool invalidBatchThrown = false;
    try {
        loader.getBatch(0);
    } catch (const std::runtime_error& e) {
        invalidBatchThrown = string(e.what()).find("Invalid batch size") != string::npos;
    }
    assert(invalidBatchThrown);

    int consumed = 0;
    const int chunk = 1024;
    while (!loader.isEpochEnd()) {
        auto b = loader.getBatch(chunk);
        consumed += b.first.getRows();
        assert(b.first.getRows() == b.second.getRows());
    }
    assert(consumed == h.sampleCount);

    bool noMoreThrown = false;
    try {
        loader.getBatch(1);
    } catch (const std::runtime_error& e) {
        noMoreThrown = string(e.what()).find("No more samples available") != string::npos;
    }
    assert(noMoreThrown);

    loader.reset();
    assert(!loader.isEpochEnd());
    auto b = loader.getBatch(1);
    assert(b.first.getRows() == 1);
    assert(b.second.getRows() == 1);
    assert(b.second.getCols() == 10);
    assertOneHotRow(b.second, 0, readFirstLabel(labelPath));

    cout << "test_getBatch_epoch_and_reset_with_real_data passed." << endl;
}

void test_shuffle_and_range_with_real_data(const std::filesystem::path& root) {
    const auto imagePath = root / "mnist_data" / "t10k-images-idx3-ubyte";
    const auto labelPath = root / "mnist_data" / "t10k-labels-idx1-ubyte";

    MnistLoader loader(imagePath.string(), labelPath.string());

    loader.shuffle();
    loader.reset();

    const int checkCount = 128;
    auto batch = loader.getBatch(checkCount);
    Matrix xs = batch.first;
    Matrix ys = batch.second;

    assert(xs.getRows() == checkCount);
    assert(ys.getRows() == checkCount);

    double minValue = std::numeric_limits<double>::max();
    double maxValue = std::numeric_limits<double>::lowest();

    for (int r = 0; r < checkCount; ++r) {
        for (int c = 0; c < xs.getCols(); ++c) {
            const double v = xs.getElement(r, c);
            minValue = std::min(minValue, v);
            maxValue = std::max(maxValue, v);
        }
        int hotCount = 0;
        double hotSum = 0.0;
        for (int c = 0; c < ys.getCols(); ++c) {
            const double v = ys.getElement(r, c);
            if (nearlyEqual(v, 1.0)) {
                hotCount += 1;
            }
            hotSum += v;
        }
        assert(hotCount == 1);
        assert(nearlyEqual(hotSum, 1.0));
    }

    assert(minValue >= 0.0);
    assert(maxValue <= 1.0);

    cout << "test_shuffle_and_range_with_real_data passed." << endl;
}

}  // namespace

int main() {
    const auto root = std::filesystem::current_path();
    const auto imagePath = root / "mnist_data" / "t10k-images-idx3-ubyte";
    const auto labelPath = root / "mnist_data" / "t10k-labels-idx1-ubyte";
    if (!std::filesystem::exists(imagePath) || !std::filesystem::exists(labelPath)) {
        std::cerr << "MNIST raw files not found under mnist_data/." << endl;
        return 1;
    }

    test_constructor_and_first_batch_matches_real_file(root);
    test_getBatch_epoch_and_reset_with_real_data(root);
    test_shuffle_and_range_with_real_data(root);

    cout << "All MnistLoader real-data tests passed." << endl;

    system("pause");
    return 0;
}
