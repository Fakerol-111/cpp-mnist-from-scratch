#include <algorithm>
#include <random>
#include <cassert>

#include "mnistLoader.h"

MnistLoader::MnistLoader(const string& images_path, const string& labels_path)
    : m_current_index(0)
{
    std::ifstream images_file(images_path, std::ios::binary);
    std::ifstream labels_file(labels_path, std::ios::binary);

    if (!images_file.is_open() || !labels_file.is_open())
    {
        throw std::runtime_error("Failed to open MNIST files.");
    }

    int magic_number_images = readBigEndianInt(images_file);
    int magic_number_labels = readBigEndianInt(labels_file);

    if (magic_number_images != 2051 || magic_number_labels != 2049)
    {
        throw std::runtime_error("Invalid MNIST file format.");
    }

    m_num_samples = readBigEndianInt(images_file);
    int num_rows = readBigEndianInt(images_file);
    int num_cols = readBigEndianInt(images_file);
    int num_labels = readBigEndianInt(labels_file);


    if (num_labels != m_num_samples)
    {
        throw std::runtime_error("Image and label counts do not match.");
    }

    m_images = Matrix(m_num_samples, num_rows * num_cols);
    m_labels.resize(m_num_samples);

    for (int i = 0; i < m_num_samples; ++i)
    {
        for (int j = 0; j < num_rows * num_cols; ++j)
        {
            unsigned char pixel;
            images_file.read(reinterpret_cast<char*>(&pixel), 1);
            m_images.setElement(i, j, static_cast<double>(pixel) / 255.0);
        }
        unsigned char label;
        labels_file.read(reinterpret_cast<char*>(&label), 1);
        m_labels[i] = label;
    }
}

int MnistLoader::readBigEndianInt(std::ifstream& file)
{
    unsigned char bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);
    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

Matrix MnistLoader::labelToOneHot(const vector<int>& labels, int num_classes)
{
    Matrix one_hot(labels.size(), num_classes);
    for (size_t i = 0; i < labels.size(); ++i)
    {
        one_hot.setElement(i, labels[i], 1.0);
    }
    return one_hot;
}

std::pair<Matrix, Matrix> MnistLoader::getBatch(int batch_size)
{
    if (batch_size <= 0)
    {
        throw std::runtime_error("Invalid batch size.");
    }

    if (m_current_index >= m_num_samples)
    {
        throw std::runtime_error("No more samples available. Please reset the loader.");
    }


    int actual_batch_size = std::min(batch_size, m_num_samples - m_current_index);
    Matrix batch_images(actual_batch_size, m_images.getCols());
    vector<int> batch_labels(actual_batch_size);

    for (int i = 0; i < actual_batch_size; ++i)
    {
        for (int j = 0; j < m_images.getCols(); ++j)
        {
            batch_images.setElement(i, j, m_images.getElement(m_current_index + i, j));
        }
        batch_labels[i] = m_labels[m_current_index + i];
    }

    m_current_index += actual_batch_size;
    return {batch_images, labelToOneHot(batch_labels)};
}

void MnistLoader::shuffle()
{
    std::vector<int> indices(m_num_samples);
    for (int i = 0; i < m_num_samples; ++i)
    {
        indices[i] = i;
    }

    std::random_device rd;  
    std::mt19937 g(rd());   

    std::shuffle(indices.begin(), indices.end(), g);

    Matrix shuffled_images(m_num_samples, m_images.getCols());
    vector<int> shuffled_labels(m_num_samples);

    for (int i = 0; i < m_num_samples; ++i)
    {
        for (int j = 0; j < m_images.getCols(); ++j)
        {
            shuffled_images.setElement(i, j, m_images.getElement(indices[i], j));
        }
        shuffled_labels[i] = m_labels[indices[i]];
    }

    m_images = shuffled_images;
    m_labels = shuffled_labels;
}

int MnistLoader::getNumSamples() const
{
    return m_num_samples;
}

bool MnistLoader::isEpochEnd() const
{
    return m_current_index >= m_num_samples;
}

void MnistLoader::reset()
{
    m_current_index = 0;
}

