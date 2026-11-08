/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** GeneratorArgs
*/

#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace mytorch {

struct GeneratorJob {
    std::string configFile;
    std::size_t count = 0;
};

struct GeneratorArgs {
    bool help = false;
    std::vector<GeneratorJob> jobs;
};

GeneratorArgs parseGeneratorArgs(int argc, const char *const *argv);
void printGeneratorUsage(std::ostream &out);

std::string generatedNetworkName(const std::string &configFile, std::size_t index);

} // namespace mytorch
