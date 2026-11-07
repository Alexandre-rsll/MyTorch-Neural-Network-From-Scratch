/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** main
*/

#include "nn/Network.hpp"
#include "nn/NetworkIO.hpp"
#include "parsing/Config.hpp"
#include "parsing/GeneratorArgs.hpp"

#include <exception>
#include <iostream>
#include <random>
#include <vector>

namespace {

// Un seed different par reseau, sinon les nb reseaux d'une meme config seraient identiques.
// Le seed utilise est ecrit dans le .nn : on peut toujours regenerer exactement le meme reseau.
mytorch::NetworkConfig configForNetwork(const mytorch::NetworkConfig &config, std::size_t index)
{
    mytorch::NetworkConfig result = config;

    if (config.seed)
        result.seed = *config.seed + static_cast<unsigned>(index - 1);
    else
        result.seed = std::random_device{}();
    return result;
}

} // namespace

int main(int argc, char **argv)
{
    try {
        const mytorch::GeneratorArgs args = mytorch::parseGeneratorArgs(argc, argv);

        if (args.help) {
            mytorch::printGeneratorUsage(std::cout);
            return 0;
        }
        std::vector<mytorch::NetworkConfig> configs;
        for (const auto &job : args.jobs)
            configs.push_back(mytorch::loadConfig(job.configFile));
        for (std::size_t i = 0; i < args.jobs.size(); ++i) {
            for (std::size_t n = 1; n <= args.jobs[i].count; ++n) {
                const mytorch::NetworkConfig config = configForNetwork(configs[i], n);
                std::mt19937 rng(*config.seed);
                mytorch::Network<double> network(config, rng);

                mytorch::saveNetwork(mytorch::generatedNetworkName(args.jobs[i].configFile, n), config, network);
            }
        }
    } catch (const std::exception &error) {
        std::cerr << "my_torch_generator: " << error.what() << std::endl;
        return 84;
    }
    return 0;
}
