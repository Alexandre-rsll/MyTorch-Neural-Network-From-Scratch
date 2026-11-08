/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Network
*/

#include "nn/Network.hpp"
#include "nn/Activations.hpp"
#include "nn/Dense.hpp"
#include "nn/Dropout.hpp"
#include "nn/Init.hpp"

#include <stdexcept>
#include <string>

namespace mytorch {

namespace {

template <typename T>
std::unique_ptr<Layer<T>> makeActivation(Activation activation)
{
    switch (activation) {
        case Activation::Relu:
            return std::make_unique<ReLU<T>>();
        case Activation::LeakyRelu:
            return std::make_unique<LeakyReLU<T>>();
        case Activation::Tanh:
            return std::make_unique<Tanh<T>>();
        case Activation::Sigmoid:
            return std::make_unique<Sigmoid<T>>();
    }
    throw std::invalid_argument("network: unknown activation");
}

}

template <typename T>
Network<T>::Network(const NetworkConfig &config, std::mt19937 &rng)
{
    if (config.layers.size() < 2)
        throw std::invalid_argument("network: needs at least 2 layer sizes, got "
            + std::to_string(config.layers.size()));
    for (std::size_t i = 0; i + 1 < config.layers.size(); ++i) {
        auto dense = std::make_unique<Dense<T>>(config.layers[i], config.layers[i + 1], i == 0);
        initWeights(dense->weights(), config.weightInit, rng);
        add(std::move(dense));
        if (i + 2 < config.layers.size()) {
            add(makeActivation<T>(config.hiddenActivation));
            if (config.dropout > 0.0)
                add(std::make_unique<Dropout<T>>(static_cast<T>(config.dropout), static_cast<unsigned>(rng())));
        }
    }
}

template <typename T>
void Network<T>::add(std::unique_ptr<Layer<T>> layer)
{
    if (!layer)
        throw std::invalid_argument("network: cannot add a null layer");
    _layers.push_back(std::move(layer));
}

template <typename T>
Tensor<T> Network<T>::forward(const Tensor<T> &input, bool training)
{
    Tensor<T> output = input;

    for (const auto &layer : _layers)
        output = layer->forward(output, training);
    return output;
}

template <typename T>
Tensor<T> Network<T>::backward(const Tensor<T> &gradOutput)
{
    Tensor<T> grad = gradOutput;

    for (auto it = _layers.rbegin(); it != _layers.rend(); ++it)
        grad = (*it)->backward(grad);
    return grad;
}

template <typename T>
std::vector<Param<T>> Network<T>::params()
{
    std::vector<Param<T>> all;

    for (const auto &layer : _layers)
        for (const Param<T> &param : layer->params())
            all.push_back(param);
    return all;
}

template <typename T>
std::vector<std::size_t> Network<T>::predict(const Tensor<T> &input)
{
    return forward(input, false).argmaxRows();
}

template <typename T>
T Network<T>::trainStep(const Tensor<T> &input, const std::vector<std::size_t> &labels,
    Loss<T> &loss, Optimizer<T> &optimizer)
{
    const T value = loss.forward(forward(input, true), labels);

    backward(loss.backward());
    optimizer.step(params());
    return value;
}

template class Network<float>;
template class Network<double>;

}
