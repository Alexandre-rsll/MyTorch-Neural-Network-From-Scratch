/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** main
*/

#include "analyzer/Predict.hpp"
#include "analyzer/Train.hpp"
#include "parsing/AnalyzerArgs.hpp"

#include <exception>
#include <iostream>

int main(int argc, char **argv)
{
    try {
        const mytorch::AnalyzerArgs args = mytorch::parseAnalyzerArgs(argc, argv);

        if (args.help) {
            mytorch::printAnalyzerUsage(std::cout);
            return 0;
        }
        if (args.mode == mytorch::Mode::Train)
            mytorch::train(args);
        else
            mytorch::predict(args);
    } catch (const std::exception &error) {
        std::cerr << "my_torch_analyzer: " << error.what() << std::endl;
        return 84;
    }
    return 0;
}
