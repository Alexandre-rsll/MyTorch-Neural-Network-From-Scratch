/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** main
*/

#include "analyzer/Train.hpp"
#include "parsing/AnalyzerArgs.hpp"
#include "parsing/Dataset.hpp"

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
        if (args.mode == mytorch::Mode::Train) {
            mytorch::train(args);
        } else {
            const auto samples = mytorch::loadChessFile(args.chessFile, false);
            // TODO: charger le reseau depuis args.loadFile puis afficher
            //       mytorch::labelToString(prediction) pour chaque sample, dans l'ordre
            (void)samples;
        }
    } catch (const std::exception &error) {
        std::cerr << "my_torch_analyzer: " << error.what() << std::endl;
        return 84;
    }
    return 0;
}
