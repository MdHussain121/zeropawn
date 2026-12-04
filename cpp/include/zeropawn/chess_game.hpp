#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <memory>
#include "chess.hpp"
#include "zeropawn/game.hpp"

namespace zeropawn {

class ChessGame : public Game {
public:
    ChessGame();
    explicit ChessGame(const std::string& fen);

    bool set_fen(const std::string& fen);
    std::string get_fen() const;

    std::vector<std::string> legal_moves_uci() const;
    bool is_legal(const std::string& uci) const;
    bool make_move_uci(const std::string& uci);
    bool unmake_move();

    uint64_t get_hash() const override;
    bool side_to_move() const; // true: White, false: Black
    bool in_check() const;

    // Terminal state detection
    bool is_game_over() const;
    bool is_checkmate() const;
    bool is_stalemate() const;
    bool is_repetition(int count = 2) const;
    bool is_50_move_rule() const;
    bool is_insufficient_material() const;
    int half_move_clock() const;
    // Halfmove clock + repetition state + a hash of the full played-move history
    // packed into one key (SR-02, ZC-141).
    //
    // The clock and the immediate-repetition flag alone aliased distinct move
    // histories: two games can share board, clock and is_repetition(1) yet differ
    // in whether a descendant move completes a third repetition. Including the
    // multiset hash of every position already reached makes such histories (and
    // therefore their draw status) distinct, so a retained subtree is never
    // reused for a position whose repetitions differ.
    uint64_t draw_history_key() const override {
        uint64_t key = history_hash_ * 0x9E3779B97F4A7C15ULL;
        key ^= (static_cast<uint64_t>(half_move_clock()) << 1)
             | static_cast<uint64_t>(is_repetition(1) ? 1u : 0u);
        return key;
    }
    int full_move_number() const;
    // Number of moves applied in this game object (exact ply count, unlike the
    // halfmove-clock estimate derived from a FEN).
    int history_len() const { return static_cast<int>(move_history_.size()); }

    // Game interface overrides
    std::unique_ptr<Game> clone() const override;
    std::vector<int> legal_actions() const override;

    // Combined terminal + legal-action query using at most one movegen pass.
    struct TerminalAndActions {
        bool is_terminal = false;
        float terminal_value = 0.0f;
        std::vector<int> legal_actions;
    };
    TerminalAndActions evaluate_terminal_and_actions() const;
    void apply_action(int action) override;
    bool is_terminal() const override;
    float terminal_value() const override;
    int num_planes() const override;
    int state_size() const override;
    int num_actions() const override { return 4672; }
    void encode_state(float* out) const override;
    std::string action_to_string(int action) const override;
    int string_to_action(const std::string& str) const override;

    // Direct access to chess::Board
    chess::Board& raw_board() { return board_; }
    const chess::Board& raw_board() const { return board_; }
    bool has_prev_board() const { return has_prev_board_; }
    const chess::Board& prev_board() const { return prev_board_; }

    uint64_t perft(int depth);

    // Maximum supported perft depth (remediation F-02). compute_perft recurses
    // once per remaining depth (~1 KB Movelist per frame), so an unbounded
    // depth reached the stack guard page from Python (perft(20000) killed the
    // process). 32 is far above any reachable workload (the established
    // correctness suite tops out at depth 6) while keeping recursion trivially
    // stack-safe; deeper requests raise std::invalid_argument (ValueError).
    static constexpr int MAX_PERFT_DEPTH = 32;

private:
    chess::Board board_;
    chess::Board prev_board_;
    bool has_prev_board_ = false;
    std::vector<chess::Move> move_history_;
    // Order-insensitive multiset hash of the hashes of all positions reached by
    // moves in this game (repetition depends on multiplicities, not order).
    uint64_t history_hash_ = 0;
};

uint64_t compute_perft(chess::Board& board, int depth);

} // namespace zeropawn
