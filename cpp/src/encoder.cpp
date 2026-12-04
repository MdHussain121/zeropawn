#include "zeropawn/encoder.hpp"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstring>
#include <utility>

namespace zeropawn {

namespace {

void write_piece_planes(const chess::Board& board, chess::Color us,
                        bool white_to_move, int plane_offset, float* out) {
    for (int sq = 0; sq < 64; ++sq) {
        auto p = board.at(chess::Square(sq));
        if (p != chess::Piece::NONE) {
            int rank = sq / 8;
            int file = sq % 8;
            int r = white_to_move ? rank : (7 - rank);
            int c = file;
            int target_plane = (p.color() == us)
                ? static_cast<int>(p.type())        // 0-5
                : (6 + static_cast<int>(p.type())); // 6-11
            out[(plane_offset + target_plane) * 64 + r * 8 + c] = 1.0f;
        }
    }
}

} // namespace

void encode_state(const ChessGame& game, float* out) {
    std::memset(out, 0, STATE_SIZE * sizeof(float));

    const auto& board = game.raw_board();
    chess::Color us = board.sideToMove();
    chess::Color them = ~us;
    bool white_to_move = (us == chess::Color::WHITE);

    // Planes 0-11: Current position pieces (t=0)
    write_piece_planes(board, us, white_to_move, 0, out);

    // Planes 12-23: Previous-ply pieces (t=-1) from current side-to-move's perspective
    if (game.has_prev_board()) {
        write_piece_planes(game.prev_board(), us, white_to_move, 12, out);
    }

    // Planes 24-27: Castling rights
    auto cr = board.castlingRights();
    bool own_ks = cr.has(us, chess::Board::CastlingRights::Side::KING_SIDE);
    bool own_qs = cr.has(us, chess::Board::CastlingRights::Side::QUEEN_SIDE);
    bool opp_ks = cr.has(them, chess::Board::CastlingRights::Side::KING_SIDE);
    bool opp_qs = cr.has(them, chess::Board::CastlingRights::Side::QUEEN_SIDE);

    if (own_ks) std::fill_n(&out[24 * 64], 64, 1.0f);
    if (own_qs) std::fill_n(&out[25 * 64], 64, 1.0f);
    if (opp_ks) std::fill_n(&out[26 * 64], 64, 1.0f);
    if (opp_qs) std::fill_n(&out[27 * 64], 64, 1.0f);

    // Plane 28: En passant square. Written only when the ep capture is
    // actually legal: the chess library normalizes obsolete ep fields on
    // move application (after 1.e4 the FEN keeps "e3" but this plane stays
    // empty). Do NOT assume raw-FEN ep semantics here; train and serve agree
    // because every path uses this encoder (see python/constants.py and the
    // ep-plane coverage in tests/test_encoder.py).
    auto ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ && ep.is_valid()) {
        int sq = ep.index();
        int rank = sq / 8;
        int file = sq % 8;
        int r = white_to_move ? rank : (7 - rank);
        int c = file;
        out[28 * 64 + r * 8 + c] = 1.0f;
    }

    // Plane 29: Halfmove clock / 100.0
    float hf = static_cast<float>(board.halfMoveClock()) / 100.0f;
    std::fill_n(&out[29 * 64], 64, hf);

    // Plane 30: Repetition flag
    if (game.is_repetition(1)) {
        std::fill_n(&out[30 * 64], 64, 1.0f);
    }

    // Plane 31: History valid mask (1.0 if a previous ply exists, else 0.0)
    if (game.has_prev_board()) {
        std::fill_n(&out[31 * 64], 64, 1.0f);
    }
}

std::vector<float> encode_state_vec(const ChessGame& game) {
    std::vector<float> vec(STATE_SIZE);
    encode_state(game, vec.data());
    return vec;
}

int move_to_index(const ChessGame& game, const std::string& uci) {
    // Reject over-long strings and out-of-board files/ranks: an aliased square
    // (e.g. "i1g3") previously decoded to a valid-looking index (ZC-190).
    if (uci.length() < 4 || uci.length() > 5) return -1;
    bool white_to_move = game.side_to_move();

    int from_file = uci[0] - 'a';
    int from_rank = uci[1] - '1';
    int to_file = uci[2] - 'a';
    int to_rank = uci[3] - '1';
    char promo = (uci.length() > 4) ? uci[4] : '\0';

    // Audit 2026-11-28 NB-1: a 5th char outside [qrbn] (case-insensitive) is
    // an undecodable move. It previously fell into the queen-ray branch where
    // a promotion-shaped delta (dy=1, dx=0) silently resolved to the queen
    // plane — e.g. "e7e8k" produced the e7e8q index. Reject with the
    // documented -1 undecodable sentinel (REM-01 contract; see
    // Connect4::string_to_action in connect4.cpp).
    if (promo != '\0') {
        // Normalize ONCE, before both validation and encoding: validating a
        // lowercased copy while encoding the original mapped uppercase 'N'/'B'/'R'
        // to the queen plane (ZC-123).
        promo = static_cast<char>(std::tolower(static_cast<unsigned char>(promo)));
        if (promo != 'q' && promo != 'r' && promo != 'b' && promo != 'n') {
            return -1;
        }
    }
    if (from_file < 0 || from_file > 7 || from_rank < 0 || from_rank > 7 ||
        to_file < 0 || to_file > 7 || to_rank < 0 || to_rank > 7) {
        return -1;
    }

    int from_r = white_to_move ? from_rank : (7 - from_rank);
    int from_c = from_file;
    int to_r = white_to_move ? to_rank : (7 - to_rank);
    int to_c = to_file;

    int dy = to_r - from_r;
    int dx = to_c - from_c;
    int from_s = from_r * 8 + from_c;
    int to_s = to_r * 8 + to_c;

    if (from_s < 0 || from_s >= 64 || to_s < 0 || to_s >= 64) return -1;

    int plane = -1;

    // Check underpromotion first (n, b, r)
    if (promo == 'n' || promo == 'b' || promo == 'r') {
        int base = 64;
        if (promo == 'b') base = 67;
        else if (promo == 'r') base = 70;
        int dir_offset = dx + 1; // dx can be -1 (left), 0 (center), +1 (right)
        if (dir_offset >= 0 && dir_offset <= 2 && dy == 1) {
            plane = base + dir_offset;
        }
    } else {
        // Check knight moves (8 offsets)
        static const std::pair<int, int> knight_deltas[8] = {
            {+2, +1}, {+1, +2}, {-1, +2}, {-2, +1},
            {-2, -1}, {-1, -2}, {+1, -2}, {+2, -1}
        };
        for (int k = 0; k < 8; ++k) {
            if (dy == knight_deltas[k].first && dx == knight_deltas[k].second) {
                plane = 56 + k;
                break;
            }
        }

        // If not a knight move, check queen-style ray moves (8 directions)
        if (plane == -1) {
            int dir_id = -1;
            int dist = 0;

            if (dx == 0 && dy > 0) { dir_id = 0; dist = dy; }
            else if (dx > 0 && dy > 0 && dx == dy) { dir_id = 1; dist = dy; }
            else if (dy == 0 && dx > 0) { dir_id = 2; dist = dx; }
            else if (dx > 0 && dy < 0 && dx == -dy) { dir_id = 3; dist = dx; }
            else if (dx == 0 && dy < 0) { dir_id = 4; dist = -dy; }
            else if (dx < 0 && dy < 0 && dx == dy) { dir_id = 5; dist = -dx; }
            else if (dy == 0 && dx < 0) { dir_id = 6; dist = -dx; }
            else if (dx < 0 && dy > 0 && -dx == dy) { dir_id = 7; dist = dy; }

            if (dir_id != -1 && dist >= 1 && dist <= 7) {
                plane = dir_id * 7 + (dist - 1);
            }
        }
    }

    if (plane == -1 || from_s < 0 || from_s >= 64) return -1;
    return from_s * 73 + plane;
}

std::string index_to_move(const ChessGame& game, int index) {
    if (index < 0 || index >= NUM_ACTIONS) return "";
    bool white_to_move = game.side_to_move();

    int from_s = index / 73;
    int plane = index % 73;

    int from_r = from_s / 8;
    int from_c = from_s % 8;

    int dx = 0;
    int dy = 0;
    char promo = '\0';

    if (plane < 56) {
        int dir_id = plane / 7;
        int dist = (plane % 7) + 1;
        switch (dir_id) {
            case 0: dy = dist; dx = 0; break;
            case 1: dy = dist; dx = dist; break;
            case 2: dy = 0; dx = dist; break;
            case 3: dy = -dist; dx = dist; break;
            case 4: dy = -dist; dx = 0; break;
            case 5: dy = -dist; dx = -dist; break;
            case 6: dy = 0; dx = -dist; break;
            case 7: dy = dist; dx = -dist; break;
        }
        // Check if pawn promotion to queen
        if (from_r == 6 && (from_r + dy) == 7) {
            int orig_sq = white_to_move ? (from_r * 8 + from_c) : ((7 - from_r) * 8 + from_c);
            auto p = game.raw_board().at(chess::Square(orig_sq));
            if (p.type() == chess::PieceType::PAWN) {
                promo = 'q';
            }
        }
    } else if (plane < 64) {
        int k = plane - 56;
        static const std::pair<int, int> knight_deltas[8] = {
            {+2, +1}, {+1, +2}, {-1, +2}, {-2, +1},
            {-2, -1}, {-1, -2}, {+1, -2}, {+2, -1}
        };
        dy = knight_deltas[k].first;
        dx = knight_deltas[k].second;
    } else {
        int up_idx = plane - 64;
        int piece_type = up_idx / 3;
        int dir_type = up_idx % 3;
        if (piece_type == 0) promo = 'n';
        else if (piece_type == 1) promo = 'b';
        else promo = 'r';

        dy = 1;
        dx = dir_type - 1;
    }

    int to_r = from_r + dy;
    int to_c = from_c + dx;

    if (to_r < 0 || to_r >= 8 || to_c < 0 || to_c >= 8) return "";

    int orig_from_rank = white_to_move ? from_r : (7 - from_r);
    int orig_from_file = from_c;
    int orig_to_rank = white_to_move ? to_r : (7 - to_r);
    int orig_to_file = to_c;

    // Friendly piece color validation on source square (ZC-167)
    chess::Square from_sq(orig_from_rank * 8 + orig_from_file);
    auto piece = game.raw_board().at(from_sq);
    chess::Color stm = white_to_move ? chess::Color::WHITE : chess::Color::BLACK;
    // No assert: Debug builds aborted the whole process on an empty/opponent
    // source square instead of returning the empty-move sentinel (ZC-016).
    if (piece == chess::Piece::NONE || piece.color() != stm) return "";

    std::string uci = "";
    uci += static_cast<char>('a' + orig_from_file);
    uci += static_cast<char>('1' + orig_from_rank);
    uci += static_cast<char>('a' + orig_to_file);
    uci += static_cast<char>('1' + orig_to_rank);
    if (promo != '\0') uci += promo;

    return uci;
}

} // namespace zeropawn
