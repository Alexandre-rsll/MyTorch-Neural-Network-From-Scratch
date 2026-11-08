/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Fen
*/

#pragma once

#include "parsing/Config.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace mytorch {

inline constexpr std::size_t FEN_PIECE_INPUTS = 12 * 64;
inline constexpr std::size_t FEN_SIDE_INPUT = FEN_PIECE_INPUTS;
inline constexpr std::size_t FEN_CASTLING_INPUT = FEN_SIDE_INPUT + 1;
inline constexpr std::size_t FEN_EN_PASSANT_INPUT = FEN_CASTLING_INPUT + 4;
inline constexpr std::size_t FEN_INPUT_SIZE = FEN_EN_PASSANT_INPUT + 8;
inline constexpr std::size_t KING_SPAN = 15;
inline constexpr std::size_t KING_CELLS = KING_SPAN * KING_SPAN;
inline constexpr std::size_t KING_RELATIVE_INPUT_SIZE = FEN_INPUT_SIZE + 2 * 12 * KING_CELLS;

struct Fen {
    std::array<char, 64> board{};
    bool whiteToMove = true;
    std::array<bool, 4> castling{};
    int enPassantFile = -1;
    int halfmoveClock = 0;
    int fullmoveNumber = 1;
};

Fen parseFen(std::span<const std::string_view> fields);
Fen parseFen(std::string_view text);

std::size_t encodingSize(Encoding encoding);
void encodeFen(const Fen &fen, Encoding encoding, float *out);

Fen flipColors(const Fen &fen);
Fen mirrorFiles(const Fen &fen);

} // namespace mytorch
