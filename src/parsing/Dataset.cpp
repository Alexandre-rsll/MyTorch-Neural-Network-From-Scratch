/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dataset
*/

#include "parsing/Dataset.hpp"
#include "parsing/ParseError.hpp"
#include "parsing/StringUtils.hpp"

#include <fstream>
#include <span>

namespace mytorch {

Sample parseChessLine(std::string_view line, bool labelRequired)
{
    const auto tokens = utils::splitWhitespace(line);
    Sample sample;

    if (tokens.size() < 4)
        throw ParseError("a FEN needs at least 4 fields (board, side, castling, en passant)");
    // les 2 derniers champs du FEN sont optionnels : on les prend tant que ce sont des nombres,
    // le label commence toujours par une lettre
    std::size_t fenFields = 4;
    while (fenFields < 6 && fenFields < tokens.size() && utils::parseInt(tokens[fenFields]))
        ++fenFields;
    sample.fen = parseFen(std::span<const std::string_view>(tokens.data(), fenFields));

    if (fenFields == tokens.size()) {
        if (labelRequired)
            throw ParseError("missing expected output after the FEN");
        return sample;
    }
    std::string labelText;
    for (std::size_t i = fenFields; i < tokens.size(); ++i) {
        if (!labelText.empty())
            labelText += ' ';
        labelText += tokens[i];
    }
    sample.label = parseLabel(labelText);
    if (!sample.label && labelRequired)
        throw ParseError("unknown expected output '" + labelText + "'");
    return sample;
}

std::vector<Sample> loadChessFile(const std::string &path, bool labelRequired)
{
    std::ifstream file(path);
    std::vector<Sample> samples;
    std::string line;
    std::size_t lineNumber = 0;

    if (!file)
        throw ParseError("cannot open '" + path + "'");
    while (std::getline(file, line)) {
        ++lineNumber;
        if (utils::trim(line).empty())
            continue;
        try {
            samples.push_back(parseChessLine(line, labelRequired));
        } catch (const ParseError &error) {
            throw ParseError(path + ":" + std::to_string(lineNumber) + ": " + error.what());
        }
    }
    if (file.bad())
        throw ParseError("error while reading '" + path + "'");
    if (samples.empty() && labelRequired)
        throw ParseError("'" + path + "' contains no chessboard to train on");
    return samples;
}

}