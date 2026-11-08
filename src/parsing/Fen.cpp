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
#include <cctype>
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

void encodeKingRelative(const Fen &fen, float *out)
{
    for (std::size_t king = 0; king < 2; ++king) {
        const auto found = std::find(fen.board.begin(), fen.board.end(), king == 0 ? 'K' : 'k');

        if (found == fen.board.end())
            continue;
        const auto kingSquare = static_cast<std::size_t>(found - fen.board.begin());
        float *planes = out + king * 12 * KING_CELLS;
        for (std::size_t square = 0; square < 64; ++square) {
            const std::size_t piece = PIECES.find(fen.board[square]);

            if (piece == std::string_view::npos || square == kingSquare)
                continue;
            const std::size_t rank = square / 8 + 7 - kingSquare / 8;
            const std::size_t file = square % 8 + 7 - kingSquare % 8;
            planes[piece * KING_CELLS + rank * KING_SPAN + file] = 1.0f;
        }
    }
}

int parseCounter(std::string_view text, long long minimum, int fallback)
{
    const auto value = utils::parseInt(text);

    if (!value || *value < minimum || *value > std::numeric_limits<int>::max())
        return fallback;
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
        fen.halfmoveClock = parseCounter(fields[4], 0, fen.halfmoveClock);
    if (fields.size() > 5)
        fen.fullmoveNumber = parseCounter(fields[5], 1, fen.fullmoveNumber);
    return fen;
}

Fen parseFen(std::string_view text)
{
    const auto fields = utils::splitWhitespace(text);
    return parseFen(std::span<const std::string_view>(fields));
}

std::size_t encodingSize(Encoding encoding)
{
    return encoding == Encoding::KingRelative ? KING_RELATIVE_INPUT_SIZE : FEN_INPUT_SIZE;
}

void encodeFen(const Fen &fen, Encoding encoding, float *out)
{
    std::fill(out, out + encodingSize(encoding), 0.0f);
    for (std::size_t square = 0; square < 64; ++square) {
        const std::size_t piece = PIECES.find(fen.board[square]);
        if (piece != std::string_view::npos)
            out[piece * 64 + square] = 1.0f;
    }
    out[FEN_SIDE_INPUT] = fen.whiteToMove ? 1.0f : 0.0f;
    for (std::size_t i = 0; i < 4; ++i)
        out[FEN_CASTLING_INPUT + i] = fen.castling[i] ? 1.0f : 0.0f;
    if (fen.enPassantFile >= 0)
        out[FEN_EN_PASSANT_INPUT + static_cast<std::size_t>(fen.enPassantFile)] = 1.0f;
    if (encoding == Encoding::KingRelative)
        encodeKingRelative(fen, out + FEN_INPUT_SIZE);
}

Fen flipColors(const Fen &fen)
{
    Fen flipped = fen;

    for (std::size_t square = 0; square < 64; ++square) {
        const char piece = fen.board[square];
        const char swapped = std::isupper(static_cast<unsigned char>(piece))
            ? static_cast<char>(std::tolower(static_cast<unsigned char>(piece)))
            : static_cast<char>(std::toupper(static_cast<unsigned char>(piece)));

        flipped.board[(7 - square / 8) * 8 + square % 8] = swapped;
    }
    flipped.whiteToMove = !fen.whiteToMove;
    flipped.castling = {fen.castling[2], fen.castling[3], fen.castling[0], fen.castling[1]};
    return flipped;
}

Fen mirrorFiles(const Fen &fen)
{
    Fen mirrored = fen;

    for (std::size_t square = 0; square < 64; ++square)
        mirrored.board[square / 8 * 8 + 7 - square % 8] = fen.board[square];
    mirrored.castling.fill(false);
    if (fen.enPassantFile >= 0)
        mirrored.enPassantFile = 7 - fen.enPassantFile;
    return mirrored;
}

} // namespace mytorch
