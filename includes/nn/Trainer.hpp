/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Trainer
*/

#pragma once

#include "nn/Loss.hpp"
#include "nn/Network.hpp"
#include "nn/Optimizer.hpp"
#include "parsing/Config.hpp"

#include <cstddef>
#include <functional>
#include <ostream>
#include <vector>

namespace mytorch {

    // construit le batch {indices.size(), features} des exemples demandes,
    // pour encoder les donnees a la volee au lieu de tout garder en memoire
    template <typename T>
    using InputProvider = std::function<Tensor<T>(const std::vector<std::size_t> &indices)>;

    struct Evaluation {
        double loss = 0.0;
        double accuracy = 0.0;
    };

    struct EpochStats {
        double learningRate = 0.0;
        double loss = 0.0;
        double valLoss = 0.0;
        double valAccuracy = 0.0;
    };

    template <typename T>
    class Trainer {
        public:
            Trainer(Network<T> &network, Loss<T> &loss, Optimizer<T> &optimizer,
                const NetworkConfig &config, std::ostream &log);

            std::vector<EpochStats> fit(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
                const std::vector<std::size_t> &trainIndices, const std::vector<std::size_t> &validationIndices);
            Evaluation evaluate(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
                const std::vector<std::size_t> &indices);

        private:
            double trainEpoch(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
                const std::vector<std::size_t> &order);
            void logEpoch(std::size_t epoch, const EpochStats &stats, double seconds);

            Network<T> &_network;
            Loss<T> &_loss;
            Optimizer<T> &_optimizer;
            NetworkConfig _config;
            std::ostream &_log;
            std::size_t _evalBatchSize = 1024;
    };

}
