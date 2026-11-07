/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Train
*/

#include "analyzer/Batch.hpp"
#include "analyzer/Train.hpp"
#include "nn/NetworkIO.hpp"
#include "nn/OptimizerFactory.hpp"
#include "nn/SoftmaxCrossEntropy.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>

namespace mytorch {

namespace {

// Melange avec le seed du reseau : relancer --train sur le meme fichier garde la meme validation,
// le reseau ne s'entraine donc jamais sur ses positions de validation
void splitIndices(std::size_t count, const NetworkConfig &config,
    std::vector<std::size_t> &train, std::vector<std::size_t> &validation)
{
    std::vector<std::size_t> order(count);
    std::mt19937 rng(config.seed.value_or(std::random_device{}()));
    const auto validationCount = static_cast<std::size_t>(static_cast<double>(count) * config.validationSplit);

    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    validation.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(validationCount));
    train.assign(order.begin() + static_cast<std::ptrdiff_t>(validationCount), order.end());
}

std::vector<Scalar> classWeightsFor(const NetworkConfig &config, const std::vector<std::size_t> &labels,
    const std::vector<std::size_t> &trainIndices)
{
    std::vector<std::size_t> counts(NB_LABELS, 0);
    std::vector<Scalar> weights(NB_LABELS, Scalar(1));
    std::size_t presentClasses = 0;

    if (config.classWeights == ClassWeights::None)
        return {};
    for (const std::size_t index : trainIndices)
        ++counts[labels[index]];
    for (const std::size_t count : counts)
        presentClasses += count > 0;
    for (std::size_t label = 0; label < NB_LABELS; ++label)
        if (counts[label] > 0)
            weights[label] = static_cast<Scalar>(trainIndices.size())
                / static_cast<Scalar>(presentClasses * counts[label]);
    return weights;
}

} // namespace

void train(const AnalyzerArgs &args)
{
    SavedNetwork<Scalar> saved = loadNetwork<Scalar>(args.loadFile);
    const auto samples = loadChessFile(args.chessFile, true);
    std::vector<std::size_t> labels(samples.size());
    std::vector<std::size_t> trainIndices;
    std::vector<std::size_t> validationIndices;

    for (std::size_t i = 0; i < samples.size(); ++i)
        labels[i] = labelIndex(*samples[i].label);
    splitIndices(samples.size(), saved.config, trainIndices, validationIndices);
    std::cout << "training on " << trainIndices.size() << " positions, validating on "
              << validationIndices.size() << std::endl;

    const std::unique_ptr<Optimizer<Scalar>> optimizer = makeOptimizer<Scalar>(saved.config);
    SoftmaxCrossEntropy<Scalar> loss(classWeightsFor(saved.config, labels, trainIndices));
    Trainer<Scalar> trainer(saved.network, loss, *optimizer, saved.config, std::cout);

    trainer.fit(labels, makeInputProvider(samples), trainIndices, validationIndices);
    saveNetwork(args.saveFile, saved.config, saved.network);
    std::cout << "network saved in '" << args.saveFile << "'" << std::endl;
}

} // namespace mytorch
