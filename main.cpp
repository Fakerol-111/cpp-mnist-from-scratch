#include <iostream>
#include <iomanip>
#include <chrono>

#include "src/network.h"
#include "src/mnistLoader.h"

int main() {
    try {
        std::cout << "========================================" << std::endl;
        std::cout << "   C++ MNIST Handwritten Digit Recognition" << std::endl;
        std::cout << "========================================" << std::endl;

        // === 1. 加载数据 ===
        std::cout << "\n[1] Loading MNIST data..." << std::endl;
        MnistLoader trainLoader("mnist_data/train-images-idx3-ubyte",
                               "mnist_data/train-labels-idx1-ubyte");
        MnistLoader testLoader("mnist_data/t10k-images-idx3-ubyte",
                              "mnist_data/t10k-labels-idx1-ubyte");
        
        std::cout << "    Training samples: " << trainLoader.getNumSamples() << std::endl;
        std::cout << "    Test samples: " << testLoader.getNumSamples() << std::endl;

        // === 2. 创建网络 ===
        std::cout << "\n[2] Creating network..." << std::endl;
        // 网络结构：784 (输入) -> 128 (隐藏) -> 10 (输出)
        Network net({784, 128, 10}, "relu", "softmax");
        std::cout << "    Network structure: 784 -> 128 -> 10" << std::endl;

        // === 3. 训练参数 ===
        int epochs = 10;
        int batch_size = 64;
        double learning_rate = 0.1;

        std::cout << "\n[3] Training parameters:" << std::endl;
        std::cout << "    Epochs: " << epochs << std::endl;
        std::cout << "    Batch size: " << batch_size << std::endl;
        std::cout << "    Learning rate: " << learning_rate << std::endl;

        // 固定验证集（每个 epoch 在同一批样本上评估，便于观察趋势）
        const int val_size = 1000;
        testLoader.reset();
        auto val_batch = testLoader.getBatch(val_size);
        Matrix val_images = val_batch.first;
        Matrix val_targets = val_batch.second;
        std::vector<int> val_labels(val_images.getRows());
        for (int i = 0; i < val_images.getRows(); ++i) {
            for (int j = 0; j < val_targets.getCols(); ++j) {
                if (val_targets.getElement(i, j) > 0.5) {
                    val_labels[i] = j;
                    break;
                }
            }
        }

        // === 4. 训练循环 ===
        std::cout << "\n[4] Starting training..." << std::endl;
        std::cout << "----------------------------------------" << std::endl;
        std::cout << std::fixed << std::setprecision(4);
        const int log_interval = 20;

        for (int epoch = 0; epoch < epochs; ++epoch) {
            auto epoch_start = std::chrono::high_resolution_clock::now();

            // 重置并打乱训练数据
            trainLoader.reset();
            trainLoader.shuffle();

            double total_loss = 0.0;
            int num_batches = 0;
            int total_samples = 0;
            int total_batches = (trainLoader.getNumSamples() + batch_size - 1) / batch_size;

            // 遍历所有批次
            while (!trainLoader.isEpochEnd()) {
                auto batch = trainLoader.getBatch(batch_size);
                Matrix& images = batch.first;
                Matrix& labels = batch.second;

                // 训练一步
                double batch_loss = net.trainStep(images, labels, learning_rate);
                total_loss += batch_loss * images.getRows();

                num_batches++;
                total_samples += images.getRows();

                if (num_batches % log_interval == 0 || trainLoader.isEpochEnd()) {
                    auto now = std::chrono::high_resolution_clock::now();
                    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - epoch_start);
                    double avg_loss_so_far = total_loss / total_samples;
                    double progress = 100.0 * total_samples / trainLoader.getNumSamples();

                    std::cout << "\r    Epoch " << (epoch + 1)
                              << " | Batch " << num_batches << "/" << total_batches
                              << " | Progress: " << std::setw(6) << progress << "%"
                              << " | Batch Loss: " << std::setw(8) << batch_loss
                              << " | Avg Train Loss: " << std::setw(8) << avg_loss_so_far
                              << " | Elapsed: " << elapsed.count() << "ms"
                              << std::flush;

                    if (trainLoader.isEpochEnd()) {
                        std::cout << std::endl;
                    }
                }
            }

            auto epoch_end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(epoch_end - epoch_start);

            double avg_train_loss = total_loss / total_samples;
            Matrix val_output = net.forward(val_images);
            double val_loss = net.computeLoss(val_output, val_targets);
            double val_acc = net.accuracy(val_images, val_labels);

            std::cout << "Epoch " << std::setw(2) << (epoch + 1) 
                      << " | Train Loss: " << std::setw(8) << avg_train_loss
                      << " | Val Loss: " << std::setw(8) << val_loss
                      << " | Val Acc: " << std::setw(6) << (val_acc * 100) << "%"
                      << " | Time: " << duration.count() << "ms" << std::endl;
        }

        // === 5. 最终测试 ===
        std::cout << "----------------------------------------" << std::endl;
        std::cout << "\n[5] Final evaluation on full test set..." << std::endl;
        
        testLoader.reset();
        int total_correct = 0;
        int total_test = 0;

        while (!testLoader.isEpochEnd()) {
            auto batch = testLoader.getBatch(100);
            std::vector<int> batch_labels(batch.first.getRows());
            for (int i = 0; i < batch.first.getRows(); ++i) {
                for (int j = 0; j < batch.second.getCols(); ++j) {
                    if (batch.second.getElement(i, j) > 0.5) {
                        batch_labels[i] = j;
                        break;
                    }
                }
            }
            
            double acc = net.accuracy(batch.first, batch_labels);
            total_correct += acc * batch.first.getRows();
            total_test += batch.first.getRows();
        }

        double final_acc = static_cast<double>(total_correct) / total_test;
        std::cout << "    Final Test Accuracy: " << (final_acc * 100) << "%" << std::endl;
        std::cout << "\n========================================" << std::endl;
        std::cout << "   Training Complete!" << std::endl;
        std::cout << "========================================" << std::endl;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "\n❌ Error: " << e.what() << std::endl;   
        return 1;
    }
}
