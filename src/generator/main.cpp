/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** main
*/

#include "parsing/Config.hpp"
#include "parsing/GeneratorArgs.hpp"

#include <exception>
#include <iostream>
#include <vector>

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
                const std::string outputFile = mytorch::generatedNetworkName(args.jobs[i].configFile, n);
                // TODO: creer un reseau vierge depuis configs[i] et le sauvegarder dans outputFile
                (void)outputFile;
            }
        }
    } catch (const std::exception &error) {
        std::cerr << "my_torch_generator: " << error.what() << std::endl;
        return 84;
    }
    return 0;
}
