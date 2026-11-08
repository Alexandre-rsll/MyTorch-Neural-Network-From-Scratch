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

// double car encodeFen ecrit des doubles directement dans le batch
using Scalar = double;

// Encode les positions demandees a la volee : tout le dataset encode d'avance prendrait ~4,5 Go.
// samples doit rester en vie tant que le provider est utilise.
InputProvider<Scalar> makeInputProvider(const std::vector<Sample> &samples);

} // namespace mytorch
