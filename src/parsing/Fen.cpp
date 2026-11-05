/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Fen
*/

#include "parsing/Fen.hpp"
#include "parsing/ParseError.hpp"
#include "parsing/StringUtils.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace mytorch {

namespace {

constexpr std::string_view PIECES = "PNBRQKpnbrqk";
constexpr std::string_view CASTLING_RIGHTS = "KQkq";

void parseBoard(std::string_view text, Fen &fen)
{
    const auto ranks = utils::split(text, '/');

    if (ranks.size() != 8)
        throw ParseError("board must have 8 ranks separated by '/', got " + std::to_string(ranks.size()));
    fen.board.fill('.');
    for (std::size_t rank = 0; rank < 8; ++rank) {
        const std::string rankName = "rank " + std::to_string(8 - rank);
        std::size_t file = 0;
        bool previousWasDigit = false;

        for (const char c : ranks[rank]) {
            if (c >= '1' && c <= '8') {
                if (previousWasDigit)
                    throw ParseError(rankName + " has two consecutive digits");
                file += static_cast<std::size_t>(c - '0');
                previousWasDigit = true;
            } else if (PIECES.find(c) != std::string_view::npos) {
                if (file >= 8)
                    throw ParseError(rankName + " describes more than 8 squares");
                fen.board[rank * 8 + file] = c;
                ++file;
                previousWasDigit = false;
            } else {
                throw ParseError(std::string("invalid character '") + c + "' in " + rankName);
            }
        }
        if (file != 8)
            throw ParseError(rankName + " describes " + std::to_string(file) + " squares instead of 8");
    }
}

void parseSide(std::string_view text, Fen &fen)
{
    if (text == "w")
        fen.whiteToMove = true;
    else if (text == "b")
        fen.whiteToMove = false;
    else
        throw ParseError("side to move must be 'w' or 'b', got '" + std::string(text) + "'");
}

void parseCastling(std::string_view text, Fen &fen)
{
    fen.castling.fill(false);
    if (text == "-")
        return;
    for (const char c : text) {
        const std::size_t index = CASTLING_RIGHTS.find(c);
        if (index == std::string_view::npos)
            throw ParseError("invalid castling rights '" + std::string(text) + "'");
        if (fen.castling[index])
            throw ParseError("castling right '" + std::string(1, c) + "' given twice");
        fen.castling[index] = true;
    }
}

void parseEnPassant(std::string_view text, Fen &fen)
{
    fen.enPassantFile = -1;
    if (text == "-")
        return;
    if (text.size() != 2 || text[0] < 'a' || text[0] > 'h' || (text[1] != '3' && text[1] != '6'))
        throw ParseError("invalid en passant square '" + std::string(text) + "'");
    fen.enPassantFile = text[0] - 'a';
}

int parseCounter(std::string_view text, std::string_view name, long long minimum)
{
    const auto value = utils::parseInt(text);

    if (!value || *value < minimum || *value > std::numeric_limits<int>::max())
        throw ParseError("invalid " + std::string(name) + " '" + std::string(text) + "'");
    return static_cast<int>(*value);
}

} // namespace

Fen parseFen(std::span<const std::string_view> fields)
{
    Fen fen;

    if (fields.size() < 4 || fields.size() > 6)
        throw ParseError("a FEN has 4 to 6 fields, got " + std::to_string(fields.size()));
    parseBoard(fields[0], fen);
    parseSide(fields[1], fen);
    parseCastling(fields[2], fen);
    parseEnPassant(fields[3], fen);
    if (fields.size() > 4)
        fen.halfmoveClock = parseCounter(fields[4], "halfmove clock", 0);
    if (fields.size() > 5)
        fen.fullmoveNumber = parseCounter(fields[5], "fullmove number", 1);
    return fen;
}

Fen parseFen(std::string_view text)
{
    const auto fields = utils::splitWhitespace(text);
    return parseFen(std::span<const std::string_view>(fields));
}

void encodeFen(const Fen &fen, double *out)
{
    std::fill(out, out + FEN_INPUT_SIZE, 0.0);
    for (std::size_t square = 0; square < 64; ++square) {
        const std::size_t piece = PIECES.find(fen.board[square]);
        if (piece != std::string_view::npos)
            out[piece * 64 + square] = 1.0;
    }
    out[FEN_SIDE_INPUT] = fen.whiteToMove ? 1.0 : 0.0;
    for (std::size_t i = 0; i < 4; ++i)
        out[FEN_CASTLING_INPUT + i] = fen.castling[i] ? 1.0 : 0.0;
    if (fen.enPassantFile >= 0)
        out[FEN_EN_PASSANT_INPUT + static_cast<std::size_t>(fen.enPassantFile)] = 1.0;
}

std::vector<double> encodeFen(const Fen &fen)
{
    std::vector<double> input(FEN_INPUT_SIZE);
    encodeFen(fen, input.data());
    return input;
}

} // namespace mytorch
