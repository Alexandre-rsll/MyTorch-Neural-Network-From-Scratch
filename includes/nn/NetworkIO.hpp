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

    // Format du fichier .nn :
    //   MY_TORCH_NETWORK 1          <- version du format
    //   layers=781,256,128,6        <- config complete en cle=valeur (architecture + hyperparametres)
    //   ...
    //   WEIGHTS
    //   <binaire>                   <- pour chaque parametre de network.params() :
    //                                  rows (uint64), cols (uint64), puis rows * cols doubles
    // L'en-tete reste lisible avec un editeur, les poids en binaire sont exacts et compacts.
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
