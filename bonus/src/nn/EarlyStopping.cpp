/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** EarlyStopping
*/

#include "nn/EarlyStopping.hpp"

namespace mytorch {

template <typename T>
EarlyStopping<T>::EarlyStopping(std::size_t patience) : _patience(patience)
{
}

template <typename T>
bool EarlyStopping<T>::shouldStop(double valLoss, Network<T> &network)
{
    if (valLoss < _bestLoss) {
        _bestLoss = valLoss;
        _epochsWithoutProgress = 0;
        _bestWeights.clear();
        for (const Param<T> &param : network.params())
            _bestWeights.push_back(*param.value);
        return false;
    }
    return ++_epochsWithoutProgress >= _patience;
}

template <typename T>
void EarlyStopping<T>::restoreBest(Network<T> &network) const
{
    if (_bestWeights.empty())
        return;
    const auto params = network.params();
    for (std::size_t i = 0; i < params.size(); ++i)
        *params[i].value = _bestWeights[i];
}

template class EarlyStopping<float>;
template class EarlyStopping<double>;

}
