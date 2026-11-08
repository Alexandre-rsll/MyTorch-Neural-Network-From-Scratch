/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** NetworkIO
*/

#pragma once

#include "nn/Network.hpp"
#include "parsing/Config.hpp"

#include <string>

namespace mytorch {

    template <typename T>
    struct SavedNetwork {
        NetworkConfig config;
        Network<T> network;
    };

    template <typename T>
    void saveNetwork(const std::string &path, const NetworkConfig &config, Network<T> &network);

    template <typename T>
    SavedNetwork<T> loadNetwork(const std::string &path);

}
