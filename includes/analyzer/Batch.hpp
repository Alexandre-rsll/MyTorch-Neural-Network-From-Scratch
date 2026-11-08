/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Batch
*/

#pragma once

#include "nn/Trainer.hpp"
#include "parsing/Dataset.hpp"

#include <vector>

namespace mytorch {

using Scalar = float;

InputProvider<Scalar> makeInputProvider(const std::vector<Sample> &samples, Encoding encoding);

} // namespace mytorch
