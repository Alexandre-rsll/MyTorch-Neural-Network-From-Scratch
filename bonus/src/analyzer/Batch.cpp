/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Batch
*/

#include "analyzer/Batch.hpp"

namespace mytorch {

InputProvider<Scalar> makeInputProvider(const std::vector<Sample> &samples, Encoding encoding)
{
    return [&samples, encoding](const std::vector<std::size_t> &indices) {
        const std::size_t width = encodingSize(encoding);
        Tensor<Scalar> batch({indices.size(), width});

        for (std::size_t i = 0; i < indices.size(); ++i)
            encodeFen(samples[indices[i]].fen, encoding, batch.data() + i * width);
        return batch;
    };
}

} // namespace mytorch
