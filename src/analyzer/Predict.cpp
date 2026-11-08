/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Predict
*/

#include "analyzer/Batch.hpp"
#include "analyzer/Predict.hpp"
#include "nn/NetworkIO.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>

namespace mytorch {

namespace {

constexpr std::size_t PREDICT_BATCH_SIZE = 1024;

} // namespace

void predict(const AnalyzerArgs &args)
{
    SavedNetwork<Scalar> saved = loadNetwork<Scalar>(args.loadFile);
    const auto samples = loadChessFile(args.chessFile, false);
    const InputProvider<Scalar> buildBatch = makeInputProvider(samples, saved.config.encoding);
    std::vector<std::size_t> indices;

    for (std::size_t start = 0; start < samples.size(); start += PREDICT_BATCH_SIZE) {
        indices.resize(std::min(PREDICT_BATCH_SIZE, samples.size() - start));
        std::iota(indices.begin(), indices.end(), start);
        for (const std::size_t prediction : saved.network.predict(buildBatch(indices)))
            std::cout << labelToString(labelFromIndex(prediction)) << '\n';
    }
    std::cout.flush();
}

} // namespace mytorch
