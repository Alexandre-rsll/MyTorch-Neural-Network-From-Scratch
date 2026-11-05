/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Config
*/

#pragma once

#include <cstddef>
#include <istream>
#include <optional>
#include <string>
#include <vector>

namespace mytorch {

// Ajouter une valeur ici et dans Config.cpp quand une nouvelle option est codee
enum class Activation {
    Relu,
};

enum class WeightInit {
    He,
};

struct NetworkConfig {
    std::vector<std::size_t> layers;
    Activation hiddenActivation = Activation::Relu;
    WeightInit weightInit = WeightInit::He;
    double learningRate = 0.01;
    std::size_t epochs = 20;
    std::size_t batchSize = 64;
    double l2 = 0.0;
    double validationSplit = 0.2;
    std::size_t patience = 5;
    std::optional<unsigned> seed;
};

NetworkConfig parseConfig(std::istream &in, const std::string &sourceName);
NetworkConfig loadConfig(const std::string &path);

} // namespace mytorch
