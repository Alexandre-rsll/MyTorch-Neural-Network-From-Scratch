/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Batch
*/

#include "analyzer/Batch.hpp"

namespace mytorch {

InputProvider<Scalar> makeInputProvider(const std::vector<Sample> &samples)
{
    return [&samples](const std::vector<std::size_t> &indices) {
        Tensor<Scalar> batch({indices.size(), FEN_INPUT_SIZE});

        for (std::size_t i = 0; i < indices.size(); ++i)
            encodeFen(samples[indices[i]].fen, batch.data() + i * FEN_INPUT_SIZE);
        return batch;
    };
}

} // namespace mytorch
