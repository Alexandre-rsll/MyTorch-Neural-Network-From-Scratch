/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Trainer
*/

#include "nn/Trainer.hpp"
#include "nn/EarlyStopping.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <random>
#include <stdexcept>

namespace mytorch {

namespace {

std::vector<std::size_t> slice(const std::vector<std::size_t> &indices, std::size_t from, std::size_t size)
{
    const std::size_t to = std::min(indices.size(), from + size);

    return std::vector<std::size_t>(indices.begin() + static_cast<std::ptrdiff_t>(from),
        indices.begin() + static_cast<std::ptrdiff_t>(to));
}

std::vector<std::size_t> labelsOf(const std::vector<std::size_t> &labels, const std::vector<std::size_t> &batchIndices)
{
    std::vector<std::size_t> result(batchIndices.size());

    for (std::size_t i = 0; i < batchIndices.size(); ++i)
        result[i] = labels[batchIndices[i]];
    return result;
}

double secondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}

template <typename T>
Trainer<T>::Trainer(Network<T> &network, Loss<T> &loss, Optimizer<T> &optimizer,
    const NetworkConfig &config, std::ostream &log)
    : _network(network), _loss(loss), _optimizer(optimizer), _config(config), _log(log)
{
}

template <typename T>
Evaluation Trainer<T>::evaluate(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
    const std::vector<std::size_t> &indices)
{
    Evaluation result;

    if (indices.empty())
        return result;
    for (std::size_t start = 0; start < indices.size(); start += _evalBatchSize) {
        const auto batchIndices = slice(indices, start, _evalBatchSize);
        const auto expected = labelsOf(labels, batchIndices);

        const Tensor<T> output = _network.forward(buildBatch(batchIndices), false);
        const auto predicted = output.argmaxRows();

        result.loss += static_cast<double>(_loss.forward(output, expected)) * static_cast<double>(batchIndices.size());
        for (std::size_t i = 0; i < batchIndices.size(); ++i)
            result.accuracy += predicted[i] == expected[i];
    }
    result.loss /= static_cast<double>(indices.size());
    result.accuracy /= static_cast<double>(indices.size());
    return result;
}

template <typename T>
double Trainer<T>::trainEpoch(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
    const std::vector<std::size_t> &order)
{
    double total = 0.0;

    for (std::size_t start = 0; start < order.size(); start += _config.batchSize) {
        const auto batchIndices = slice(order, start, _config.batchSize);
        const T value = _network.trainStep(buildBatch(batchIndices), labelsOf(labels, batchIndices), _loss, _optimizer);
        total += static_cast<double>(value) * static_cast<double>(batchIndices.size());
    }
    return total / static_cast<double>(order.size());
}

template <typename T>
void Trainer<T>::logEpoch(std::size_t epoch, const EpochStats &stats, double seconds)
{
    _log << std::fixed << std::setprecision(4) << "epoch " << epoch << "/" << _config.epochs
        << " - lr " << std::setprecision(6) << stats.learningRate << std::setprecision(4)
        << " - loss " << stats.loss << " - val_loss " << stats.valLoss
        << " - val_acc " << stats.valAccuracy << " - " << std::setprecision(1) << seconds << "s" << std::endl;
}

template <typename T>
std::vector<EpochStats> Trainer<T>::fit(const std::vector<std::size_t> &labels, const InputProvider<T> &buildBatch,
    const std::vector<std::size_t> &trainIndices, const std::vector<std::size_t> &validationIndices)
{
    if (trainIndices.empty())
        throw std::invalid_argument("trainer: no training sample");
    const bool earlyStopping = _config.patience > 0 && !validationIndices.empty();
    std::mt19937 rng(_config.seed.value_or(std::random_device{}()));
    std::vector<std::size_t> order = trainIndices;
    std::vector<EpochStats> history;
    EarlyStopping<T> stopper(_config.patience);

    for (std::size_t epoch = 1; epoch <= _config.epochs; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        std::shuffle(order.begin(), order.end(), rng);

        EpochStats stats;
        stats.learningRate = _config.learningRate * std::pow(_config.lrDecay, static_cast<double>(epoch - 1));
        _optimizer.setLearningRate(static_cast<T>(stats.learningRate));
        stats.loss = trainEpoch(labels, buildBatch, order);
        const Evaluation validation = evaluate(labels, buildBatch, validationIndices);
        stats.valLoss = validation.loss;
        stats.valAccuracy = validation.accuracy;
        history.push_back(stats);
        logEpoch(epoch, stats, secondsSince(start));

        if (earlyStopping && stopper.shouldStop(stats.valLoss, _network)) {
            _log << "early stopping: no progress for " << _config.patience << " epochs" << std::endl;
            break;
        }
    }
    stopper.restoreBest(_network);
    return history;
}

template class Trainer<float>;
template class Trainer<double>;

}
