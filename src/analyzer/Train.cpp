/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Train
*/

#include "analyzer/Batch.hpp"
#include "analyzer/Train.hpp"
#include "nn/NetworkIO.hpp"
#include "nn/SGD.hpp"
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

    SGD<Scalar> optimizer(saved.config.learningRate, saved.config.l2);
    SoftmaxCrossEntropy<Scalar> loss;
    Trainer<Scalar> trainer(saved.network, loss, optimizer, saved.config, std::cout);

    trainer.fit(labels, makeInputProvider(samples), trainIndices, validationIndices);
    saveNetwork(args.saveFile, saved.config, saved.network);
    std::cout << "network saved in '" << args.saveFile << "'" << std::endl;
}

} // namespace mytorch
