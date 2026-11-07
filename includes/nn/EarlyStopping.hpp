/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** EarlyStopping
*/

#pragma once

#include "nn/Network.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace mytorch {

    template <typename T>
    class EarlyStopping {
        public:
            explicit EarlyStopping(std::size_t patience);

            bool shouldStop(double valLoss, Network<T> &network);
            void restoreBest(Network<T> &network) const;

        private:
            std::size_t _patience;
            std::size_t _epochsWithoutProgress = 0;
            double _bestLoss = std::numeric_limits<double>::infinity();
            std::vector<Tensor<T>> _bestWeights;
    };

}
