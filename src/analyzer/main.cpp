/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** main
*/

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
        const auto samples = mytorch::loadChessFile(args.chessFile, args.mode == mytorch::Mode::Train);
        // TODO: charger le reseau depuis args.loadFile,
        //       Train : entrainer sur samples puis sauvegarder dans args.saveFile
        //       Predict : afficher mytorch::labelToString(prediction) pour chaque sample, dans l'ordre
        (void)samples;
    } catch (const std::exception &error) {
        std::cerr << "my_torch_analyzer: " << error.what() << std::endl;
        return 84;
    }
    return 0;
}
