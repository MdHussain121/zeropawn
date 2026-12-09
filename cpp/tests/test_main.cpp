#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <numeric>
#include <limits>
#include <memory>
#include <stdexcept>
#include "zeropawn/stub.h"
#include "zeropawn/chess_game.hpp"
#include "zeropawn/encoder.hpp"
#include "zeropawn/mcts.hpp"
#include "zeropawn/connect4.hpp"

#define TEST_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[FAIL] " << msg << " (" << #cond << ") at line " << __LINE__ << "\n"; \
            std::exit(1); \
        } \
    } while (0)

void test_stub() {
    const char* v = zeropawn::version();
    TEST_CHECK(v != nullptr, "version string not null");
    TEST_CHECK(std::string(v) == "0.1.0", "version() must match pyproject.toml (0.1.0)");
    std::cout << "[PASS] version() = " << v << "\n";
}

void test_board_basics() {
    zeropawn::ChessGame game;
    TEST_CHECK(game.side_to_move() == true, "White should move first");
    TEST_CHECK(game.full_move_number() == 1, "Full move 1");
    TEST_CHECK(game.half_move_clock() == 0, "Half move clock 0");
    TEST_CHECK(!game.in_check(), "Not in check at start");

    auto moves = game.legal_moves_uci();
    TEST_CHECK(moves.size() == 20, "Startpos should have 20 moves");

    uint64_t h0 = game.get_hash();
    bool ok = game.make_move_uci("e2e4");
    TEST_CHECK(ok, "e2e4 should be legal");
    TEST_CHECK(game.side_to_move() == false, "Black should move after e2e4");
    uint64_t h1 = game.get_hash();
    TEST_CHECK(h0 != h1, "Hash must change after move");

    bool unmake_ok = game.unmake_move();
    TEST_CHECK(unmake_ok, "Unmake should succeed");
    TEST_CHECK(game.side_to_move() == true, "White to move after unmake");
    TEST_CHECK(game.get_hash() == h0, "Hash must restore after unmake");

    // Clone test
    auto clone_game = game.clone();
    TEST_CHECK(clone_game != nullptr, "Clone should not be null");
    TEST_CHECK(clone_game->get_hash() == game.get_hash(), "Clone hash matches original");
    auto* chess_clone = dynamic_cast<zeropawn::ChessGame*>(clone_game.get());
    TEST_CHECK(chess_clone != nullptr, "Clone should cast to ChessGame");
    TEST_CHECK(chess_clone->side_to_move() == game.side_to_move(), "Clone side to move matches");

    // Safe set_fen: invalid FEN must return false and not corrupt board state
    bool bad_fen_res = game.set_fen("invalid fen syntax");
    TEST_CHECK(!bad_fen_res, "Invalid FEN must return false");
    TEST_CHECK(game.side_to_move() == true, "Board must not be corrupted by invalid FEN");
    TEST_CHECK(game.get_hash() == h0, "Hash must be intact after rejected invalid FEN");

    std::cout << "[PASS] test_board_basics\n";
}

void test_perft() {
    zeropawn::ChessGame game;
    std::vector<uint64_t> startpos_expected = {20, 400, 8902, 197281, 4865609};
    for (int d = 1; d <= 5; ++d) {
        uint64_t nodes = game.perft(d);
        TEST_CHECK(nodes == startpos_expected[d-1], "Startpos perft mismatch");
    }

    std::string kiwi_fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    game.set_fen(kiwi_fen);
    std::vector<uint64_t> kiwi_expected = {48, 2039, 97862, 4085603};
    for (int d = 1; d <= 4; ++d) {
        uint64_t nodes = game.perft(d);
        TEST_CHECK(nodes == kiwi_expected[d-1], "Kiwipete perft mismatch");
    }

    std::string pos3_fen = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    game.set_fen(pos3_fen);
    std::vector<uint64_t> pos3_expected = {14, 191, 2812, 43238};
    for (int d = 1; d <= 4; ++d) {
        uint64_t nodes = game.perft(d);
        TEST_CHECK(nodes == pos3_expected[d-1], "Position 3 perft mismatch");
    }

    std::cout << "[PASS] test_perft\n";
}

void test_terminal() {
    zeropawn::ChessGame game;
    game.set_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 2");
    TEST_CHECK(game.in_check(), "White must be in check");
    TEST_CHECK(game.is_checkmate(), "Fool's mate must be checkmate");
    TEST_CHECK(!game.is_stalemate(), "Checkmate is not stalemate");
    TEST_CHECK(game.is_game_over(), "Checkmate must be game over");

    game.set_fen("k7/8/1Q6/8/8/8/8/7K b - - 0 1");
    TEST_CHECK(!game.in_check(), "Black is not in check");
    TEST_CHECK(game.is_stalemate(), "Must be stalemate");

    std::cout << "[PASS] test_terminal\n";
}

void test_encoder() {
    zeropawn::ChessGame game;
    std::vector<float> state = zeropawn::encode_state_vec(game);
    TEST_CHECK(state.size() == zeropawn::STATE_SIZE, "State size must be 2048");
    TEST_CHECK(!game.has_prev_board(), "Startpos must have no previous board");
    for (int i = 12 * 64; i < 24 * 64; ++i) {
        TEST_CHECK(state[i] == 0.0f, "Previous-ply planes must be zero with no prior ply");
    }
    for (int i = 31 * 64; i < 32 * 64; ++i) {
        TEST_CHECK(state[i] == 0.0f, "history_valid plane must be 0.0 with no prior ply");
    }

    // Play e2e4 -> now Black to move; t=-1 is startpos from Black's perspective.
    TEST_CHECK(game.make_move_uci("e2e4"), "e2e4 must be legal");
    TEST_CHECK(game.has_prev_board(), "has_prev_board must be true after move");
    std::vector<float> state_after = zeropawn::encode_state_vec(game);
    for (int i = 31 * 64; i < 32 * 64; ++i) {
        TEST_CHECK(state_after[i] == 1.0f, "history_valid plane must be 1.0 after move");
    }
    // In t=-1 (startpos), White pawn was at e2 (rank=1, file=4); from Black's perspective r=7-1=6, c=4, opp pawn = plane 18.
    TEST_CHECK(state_after[18 * 64 + 6 * 8 + 4] == 1.0f, "t=-1 opp pawn at e2 from Black perspective");
    // In t=0 (after e2e4), White pawn is at e4 (rank=3, file=4); from Black's perspective r=7-3=4, c=4, opp pawn = plane 6.
    TEST_CHECK(state_after[6 * 64 + 4 * 8 + 4] == 1.0f, "t=0 opp pawn at e4 from Black perspective");
    TEST_CHECK(state_after[18 * 64 + 4 * 8 + 4] == 0.0f, "t=-1 opp pawn not at e4");

    // set_fen resets history
    TEST_CHECK(game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "set_fen succeeds");
    TEST_CHECK(!game.has_prev_board(), "set_fen must clear has_prev_board");

    auto moves = game.legal_moves_uci();
    for (const auto& m : moves) {
        int idx = zeropawn::move_to_index(game, m);
        TEST_CHECK(idx >= 0 && idx < zeropawn::NUM_ACTIONS, "Action index in bounds");
        std::string back = zeropawn::index_to_move(game, idx);
        TEST_CHECK(back == m, "Move round trip failed for " + m);
    }

    std::cout << "[PASS] test_encoder\n";
}

void test_mcts() {
    auto dummy_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        int n = g.num_actions();
        std::vector<float> policy(n, 1.0f / static_cast<float>(n));
        return {policy, 0.0f};
    };

    struct MateCase {
        std::string fen;
        std::string mate_move;
        std::string alt_move = "";
    };

    std::vector<MateCase> mate_cases = {
        {"r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1", "f3f7"},
        {"rnbqkbnr/ppppp2p/8/5pp1/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1", "d1h5"},
        {"6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1", "e1e8"},
        {"8/8/8/8/8/5K2/4Q3/7k w - - 0 1", "e2g2", "e2f1"},
        {"7k/5K2/8/8/8/8/8/R7 w - - 0 1", "a1h1"},
        // Black to move mate-in-1 cases
        {"rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2", "d8h4"},
        {"8/8/8/8/8/5k2/4q3/7K b - - 0 1", "e2g2"},
        {"4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1", "e8e1"}
    };

    zeropawn::MCTSConfig config;
    config.c_puct = 2.0f;
    config.add_noise = false;
    config.seed = 12345;
    zeropawn::MCTS mcts(config);

    for (size_t i = 0; i < mate_cases.size(); ++i) {
        zeropawn::ChessGame game(mate_cases[i].fen);
        auto res = mcts.search(game, 200, dummy_eval);
        std::string found_move = game.action_to_string(res.best_action);
        if (!mate_cases[i].alt_move.empty()) {
            TEST_CHECK(found_move == mate_cases[i].mate_move ||
                           found_move == mate_cases[i].alt_move,
                       "Mate move mismatch (with alt)");
        } else {
            TEST_CHECK(found_move == mate_cases[i].mate_move, "Mate move mismatch");
        }
    }

    zeropawn::ChessGame startpos;
    mcts.set_seed(42);
    auto res1 = mcts.search(startpos, 100, dummy_eval);
    float sum_visits = 0.0f;
    for (float v : res1.action_visits) sum_visits += v;
    TEST_CHECK(std::abs(sum_visits - 1.0f) < 1e-4f, "Action visits must sum to 1.0");

    mcts.set_seed(42);
    auto res2 = mcts.search(startpos, 100, dummy_eval);
    TEST_CHECK(res1.best_action == res2.best_action, "Deterministic search with same seed");

    std::cout << "[PASS] test_mcts\n";
}

void test_connect4() {
    zeropawn::Connect4 c4;
    TEST_CHECK(c4.legal_actions().size() == 7, "Initial legal actions 7");
    TEST_CHECK(!c4.is_terminal(), "Not terminal at start");
    TEST_CHECK(c4.current_player() == 1, "Player 1 starts");

    // Vertical win for Player 1:
    // P1: col 0, P2: col 1, P1: col 0, P2: col 1, P1: col 0, P2: col 1, P1: col 0 (win!)
    c4.apply_action(0); // P1
    c4.apply_action(1); // P2
    c4.apply_action(0); // P1
    c4.apply_action(1); // P2
    c4.apply_action(0); // P1
    c4.apply_action(1); // P2
    TEST_CHECK(!c4.is_terminal(), "Still ongoing before 4th move");
    c4.apply_action(0); // P1 connects 4!
    TEST_CHECK(c4.is_terminal(), "Terminal after 4 in a col");
    TEST_CHECK(c4.winner() == 1, "Player 1 should win");
    TEST_CHECK(c4.terminal_value() == -1.0f, "Terminal value from loser perspective is -1.0");

    // Connect 4 with MCTS:
    // With 3 in a row on col 0, MCTS should immediately pick col 0 to win in 1!
    zeropawn::Connect4 c4_mcts;
    c4_mcts.apply_action(0); // P1
    c4_mcts.apply_action(1); // P2
    c4_mcts.apply_action(0); // P1
    c4_mcts.apply_action(1); // P2
    c4_mcts.apply_action(0); // P1
    c4_mcts.apply_action(1); // P2
    // Now P1 to move, col 0 completes 4!
    auto dummy_c4_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(7, 1.0f / 7.0f), 0.0f};
    };
    zeropawn::MCTS mcts;
    auto res = mcts.search(c4_mcts, 50, dummy_c4_eval);
    TEST_CHECK(res.best_action == 0, "MCTS must find winning column 0 in Connect 4");

    // REM-02: apply_action on a finished game must raise std::invalid_argument.
    bool raised_after_win = false;
    try {
        c4.apply_action(2);
    } catch (const std::invalid_argument&) {
        raised_after_win = true;
    }
    TEST_CHECK(raised_after_win, "apply_action on finished Connect4 must raise");
    TEST_CHECK(c4.legal_actions().empty(), "legal_actions empty after Connect4 win");

    // Horizontal win (both branch ends: winning at right end col 3, and at left end col 0).
    {
        zeropawn::Connect4 h_right;
        h_right.apply_action(0); h_right.apply_action(0);
        h_right.apply_action(1); h_right.apply_action(1);
        h_right.apply_action(2); h_right.apply_action(2);
        TEST_CHECK(!h_right.is_terminal(), "Horizontal 3-in-a-row not terminal");
        h_right.apply_action(3);
        TEST_CHECK(h_right.is_terminal() && h_right.winner() == 1, "Horizontal win at right end");
        TEST_CHECK(h_right.terminal_value() == -1.0f, "Horizontal win terminal_value -1");

        zeropawn::Connect4 h_left;
        h_left.apply_action(3); h_left.apply_action(3);
        h_left.apply_action(2); h_left.apply_action(2);
        h_left.apply_action(1); h_left.apply_action(1);
        h_left.apply_action(0);
        TEST_CHECK(h_left.is_terminal() && h_left.winner() == 1, "Horizontal win at left end");
    }

    // Diagonal up-right win (dir {1, 1}: (0,0),(1,1),(2,2),(3,3)), both ends.
    {
        zeropawn::Connect4 du_top;
        du_top.apply_action(0); // P1 (0,0)
        du_top.apply_action(1); // P2 (0,1)
        du_top.apply_action(1); // P1 (1,1)
        du_top.apply_action(2); // P2 (0,2)
        du_top.apply_action(2); // P1 (1,2)
        du_top.apply_action(3); // P2 (0,3)
        du_top.apply_action(2); // P1 (2,2)
        du_top.apply_action(3); // P2 (1,3)
        du_top.apply_action(6); // P1 filler
        du_top.apply_action(3); // P2 (2,3)
        TEST_CHECK(!du_top.is_terminal(), "Diagonal up-right 3 not terminal");
        du_top.apply_action(3); // P1 (3,3) -> win!
        TEST_CHECK(du_top.is_terminal() && du_top.winner() == 1, "Diagonal up-right win at top-right");

        // Winning at bottom-left end (0,0) after (1,1),(2,2),(3,3) are placed.
        zeropawn::Connect4 du_bot;
        du_bot.apply_action(1); // P1 (0,1)
        du_bot.apply_action(1); // P2 (1,1)
        du_bot.apply_action(2); // P1 (0,2)
        du_bot.apply_action(2); // P2 (1,2)
        du_bot.apply_action(3); // P1 (0,3)
        du_bot.apply_action(2); // P2 (2,2)
        du_bot.apply_action(3); // P1 (1,3)
        du_bot.apply_action(3); // P2 (2,3)
        du_bot.apply_action(6); // P1 filler
        du_bot.apply_action(3); // P2 (3,3)
        du_bot.apply_action(6); // P1 filler
        du_bot.apply_action(0); // P2 (0,0) -> win!
        TEST_CHECK(du_bot.is_terminal() && du_bot.winner() == 2, "Diagonal up-right win at bottom-left");
    }

    // Diagonal down-right win (dir {1, -1}: (3,0),(2,1),(1,2),(0,3)), both ends.
    {
        zeropawn::Connect4 dd_top;
        dd_top.apply_action(3); // P1 (0,3)
        dd_top.apply_action(2); // P2 (0,2)
        dd_top.apply_action(2); // P1 (1,2)
        dd_top.apply_action(1); // P2 (0,1)
        dd_top.apply_action(1); // P1 (1,1)
        dd_top.apply_action(0); // P2 (0,0)
        dd_top.apply_action(1); // P1 (2,1)
        dd_top.apply_action(0); // P2 (1,0)
        dd_top.apply_action(6); // P1 filler
        dd_top.apply_action(0); // P2 (2,0)
        TEST_CHECK(!dd_top.is_terminal(), "Diagonal down-right 3 not terminal");
        dd_top.apply_action(0); // P1 (3,0) -> win!
        TEST_CHECK(dd_top.is_terminal() && dd_top.winner() == 1, "Diagonal down-right win at top-left");

        zeropawn::Connect4 dd_bot;
        dd_bot.apply_action(2); // P1 (0,2)
        dd_bot.apply_action(2); // P2 (1,2)
        dd_bot.apply_action(1); // P1 (0,1)
        dd_bot.apply_action(1); // P2 (1,1)
        dd_bot.apply_action(0); // P1 (0,0)
        dd_bot.apply_action(1); // P2 (2,1)
        dd_bot.apply_action(0); // P1 (1,0)
        dd_bot.apply_action(0); // P2 (2,0)
        dd_bot.apply_action(6); // P1 filler
        dd_bot.apply_action(0); // P2 (3,0)
        dd_bot.apply_action(6); // P1 filler
        dd_bot.apply_action(3); // P2 (0,3) -> win!
        TEST_CHECK(dd_bot.is_terminal() && dd_bot.winner() == 2, "Diagonal down-right win at bottom-right");
    }

    // Full-board draw (42 moves, no 4-in-a-row).
    {
        zeropawn::Connect4 draw_g;
        const int two_row_seq[14] = {0, 2, 1, 3, 4, 6, 5, 0, 2, 1, 3, 4, 6, 5};
        for (int rep = 0; rep < 3; ++rep) {
            for (int m : two_row_seq) {
                draw_g.apply_action(m);
            }
        }
        TEST_CHECK(draw_g.is_terminal(), "Full 42-cell board must be terminal");
        TEST_CHECK(draw_g.winner() == -1, "Full board with no 4-in-a-row must have winner() == -1");
        TEST_CHECK(draw_g.terminal_value() == 0.0f, "Draw terminal_value must be 0.0f");
        TEST_CHECK(draw_g.legal_actions().empty(), "Draw must have empty legal_actions");
        bool raised_on_draw = false;
        try {
            draw_g.apply_action(0);
        } catch (const std::invalid_argument&) {
            raised_on_draw = true;
        }
        TEST_CHECK(raised_on_draw, "apply_action on drawn game must raise");
    }

    // encode_state (own/opp/turn plane semantics) and clone() deep-copy independence.
    {
        zeropawn::Connect4 enc;
        enc.apply_action(3); // P1 at (0,3), now P2 to move
        std::vector<float> buf(3 * 42, -1.0f);
        enc.encode_state(buf.data());
        // Current player is P2: own=P2 (none yet), opp=P1 at (0,3)=idx 3, turn_val=1.0f
        TEST_CHECK(buf[0 * 42 + 3] == 0.0f, "encode_state plane 0 empty at opp cell");
        TEST_CHECK(buf[1 * 42 + 3] == 1.0f, "encode_state plane 1 marks opponent cell (0,3)");
        TEST_CHECK(buf[2 * 42 + 0] == 1.0f, "encode_state plane 2 is 1.0f for Player 2");

        auto cloned = enc.clone();
        TEST_CHECK(cloned->get_hash() == enc.get_hash(), "clone preserves hash");
        cloned->apply_action(2); // P2 moves on clone
        TEST_CHECK(enc.cell(0, 2) == 0, "mutating clone does not mutate original");
        TEST_CHECK(enc.current_player() == 2, "original current_player unchanged after clone move");
        enc.apply_action(4); // P2 moves on original
        enc.encode_state(buf.data()); // Now P1 to move: turn_val=0.0f, own=P1 at (0,3)
        TEST_CHECK(buf[0 * 42 + 3] == 1.0f, "encode_state plane 0 marks own cell (0,3) for P1");
        TEST_CHECK(buf[1 * 42 + 4] == 1.0f, "encode_state plane 1 marks opp cell (0,4) for P1");
        TEST_CHECK(buf[2 * 42 + 0] == 0.0f, "encode_state plane 2 is 0.0f for Player 1");
    }

    std::cout << "[PASS] test_connect4\n";
}

void test_subtree_reuse() {
    auto dummy_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        int n = g.num_actions();
        std::vector<float> policy(n, 1.0f / static_cast<float>(n));
        return {policy, 0.0f};
    };

    // 1. Config defaults verification
    zeropawn::MCTSConfig cfg_default;
    TEST_CHECK(!cfg_default.reuse_tree, "reuse_tree must be false by default");
    TEST_CHECK(cfg_default.max_nodes == 25000, "max_nodes must default to 25000");

    // 2. Disabled-mode search lifecycle: root must be cleared after search
    {
        zeropawn::MCTS mcts_off(cfg_default);
        zeropawn::ChessGame game;
        auto res = mcts_off.search(game, 50, dummy_eval);
        TEST_CHECK(res.retained_visits == 0, "Disabled mode must have 0 retained visits");
        TEST_CHECK(res.new_simulations == 50, "Disabled mode must execute 50 simulations");
        TEST_CHECK(!mcts_off.has_retained_root(), "Disabled mode must not retain root");
        TEST_CHECK(mcts_off.live_node_count() == 0, "Disabled mode live_node_count must be 0");
    }

    // 3. Enabled-mode retained root and advance_root
    zeropawn::MCTSConfig cfg_reuse;
    cfg_reuse.reuse_tree = true;
    cfg_reuse.seed = 42;
    zeropawn::MCTS mcts(cfg_reuse);
    zeropawn::ChessGame game;

    auto res1 = mcts.search(game, 200, dummy_eval);
    TEST_CHECK(res1.retained_visits == 0, "First search has 0 retained visits");
    TEST_CHECK(res1.new_simulations == 200, "First search executes 200 new simulations");
    TEST_CHECK(mcts.has_retained_root(), "Enabled mode must retain root");
    size_t live_nodes_1 = mcts.live_node_count();
    TEST_CHECK(live_nodes_1 > 1, "Live node count must be > 1");

    int my_action = res1.best_action;
    std::string my_move = game.action_to_string(my_action);
    zeropawn::ChessGame game_after_my_move;
    game_after_my_move.make_move_uci(my_move);

    // Find an opponent move explored under my_action
    auto opp_legal = game_after_my_move.legal_moves_uci();
    int chosen_opp_act = -1;
    std::string chosen_opp_move = "";
    zeropawn::ChessGame game_after_both;

    for (const auto& om : opp_legal) {
        int oact = game_after_my_move.string_to_action(om);
        zeropawn::ChessGame cand_game = game_after_my_move;
        cand_game.make_move_uci(om);

        // Try single action advance or 2-action advance
        // We test advancing from root with (my_action, oact, cand_game)
        zeropawn::MCTS probe_mcts(cfg_reuse);
        probe_mcts.search(game, 200, dummy_eval);
        if (probe_mcts.advance_root(my_action, oact, cand_game)) {
            chosen_opp_act = oact;
            chosen_opp_move = om;
            game_after_both = cand_game;
            break;
        }
    }

    TEST_CHECK(chosen_opp_act >= 0, "At least one opponent reply must be expanded in 200 sims");

    // Advance real MCTS root
    bool adv_ok = mcts.advance_root(my_action, chosen_opp_act, game_after_both);
    TEST_CHECK(adv_ok, "Advance root must succeed for valid move sequence");
    TEST_CHECK(mcts.has_retained_root(), "Root must be retained after successful advance");
    size_t live_nodes_2 = mcts.live_node_count();
    TEST_CHECK(live_nodes_2 > 0 && live_nodes_2 < live_nodes_1, "Discarded siblings must be reclaimed");

    // Subsequent search preserves retained visits and executes exactly M new simulations
    auto res2 = mcts.search(game_after_both, 100, dummy_eval);
    TEST_CHECK(res2.retained_visits > 0, "Retained visits must be > 0");
    TEST_CHECK(res2.new_simulations == 100, "Exactly M=100 new simulations executed");
    TEST_CHECK(res2.best_action >= 0, "Valid best action returned");

    // 4. Missing child fallback
    bool bad_child = mcts.advance_root(my_action, 9999, game_after_both);
    TEST_CHECK(!bad_child, "Missing child must fail advance");
    TEST_CHECK(!mcts.has_retained_root(), "Failed advance must reset root to nullptr");
    TEST_CHECK(mcts.live_node_count() == 0, "Live node count must be 0 after reset");

    // 5. Board state mismatch fallback
    mcts.search(game, 50, dummy_eval);
    TEST_CHECK(mcts.has_retained_root(), "Root retained before mismatch test");
    zeropawn::ChessGame mismatch_state("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    bool mismatch_res = mcts.advance_root(my_action, chosen_opp_act, mismatch_state);
    TEST_CHECK(!mismatch_res, "State mismatch must reject advance");
    TEST_CHECK(!mcts.has_retained_root(), "State mismatch must reset root to nullptr");

    // 6. Node limit enforcement
    zeropawn::MCTSConfig cfg_cap;
    cfg_cap.reuse_tree = true;
    cfg_cap.max_nodes = 5; // Very small cap
    zeropawn::MCTS mcts_cap(cfg_cap);
    auto res_cap = mcts_cap.search(game, 20, dummy_eval);
    TEST_CHECK(!mcts_cap.has_retained_root(), "Tree exceeding max_nodes must be reset after search");
    TEST_CHECK(mcts_cap.live_node_count() == 0, "Live nodes 0 after cap reset");

    // 7. Terminal position handling
    zeropawn::ChessGame fools_mate("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 2");
    zeropawn::MCTS mcts_term(cfg_reuse);
    auto res_term = mcts_term.search(fools_mate, 50, dummy_eval);
    TEST_CHECK(res_term.new_simulations == 0, "Terminal position must execute 0 simulations");
    TEST_CHECK(res_term.best_action == -1, "Terminal position best_action is -1");
    TEST_CHECK(res_term.root_value == -1.0f, "Terminal checkmate value must be -1.0");

    // 8. Memory leak & node count reconciliation
    zeropawn::MCTS::reset_node_alloc_stats();
    {
        zeropawn::MCTS temp_mcts(cfg_reuse);
        temp_mcts.search(game, 150, dummy_eval);
        temp_mcts.reset_root();
    }
    TEST_CHECK(zeropawn::MCTS::total_allocated_nodes() > 0, "Allocations occurred");
    TEST_CHECK(zeropawn::MCTS::total_allocated_nodes() == zeropawn::MCTS::total_freed_nodes(),
               "Total allocated nodes must match total freed nodes after teardown");

    std::cout << "[PASS] test_subtree_reuse\n";
}

void test_mcts_exception_safety() {
    auto dummy_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        int n = g.num_actions();
        std::vector<float> policy(n, 1.0f / static_cast<float>(n));
        return {policy, 0.0f};
    };

    zeropawn::ChessGame game;
    uint64_t root_hash = game.get_hash();

    // 1. Test evaluator exception after virtual losses have been applied to root
    zeropawn::MCTSConfig cfg_reuse;
    cfg_reuse.reuse_tree = true;
    cfg_reuse.seed = 42;
    zeropawn::MCTS mcts(cfg_reuse);

    int eval_calls = 0;
    auto throwing_eval = [&](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        eval_calls++;
        if (g.get_hash() == root_hash) {
            // Root node succeeds
            return dummy_eval(g);
        }
        // First child expansion throws
        throw std::runtime_error("Simulated neural net evaluator failure");
    };

    bool caught = false;
    std::string err_msg;
    try {
        mcts.search(game, 10, throwing_eval);
    } catch (const std::runtime_error& e) {
        caught = true;
        err_msg = e.what();
    } catch (...) {
        caught = true;
        err_msg = "Unknown exception";
    }

    TEST_CHECK(caught, "Original evaluator exception must propagate to caller");
    TEST_CHECK(err_msg == "Simulated neural net evaluator failure", "Original exception message preserved");
    TEST_CHECK(mcts.total_active_virtual_losses() == 0,
               "All virtual losses must be cleanly undone after exception");
    TEST_CHECK(mcts.has_retained_root(), "Retained root preserved with clean stats on reuse_tree=true");

    // 2. Subsequent search on the same MCTS instance does not inherit dirty virtual losses
    auto res = mcts.search(game, 20, dummy_eval);
    TEST_CHECK(res.new_simulations == 20, "Subsequent search executes full budget of new simulations");
    TEST_CHECK(res.best_action >= 0, "Subsequent search produces valid best action");
    TEST_CHECK(mcts.total_active_virtual_losses() == 0, "No active virtual losses after successful search");

    // 3. Disabled-mode exception safety: root must be reset on exception
    zeropawn::MCTSConfig cfg_off;
    cfg_off.reuse_tree = false;
    zeropawn::MCTS mcts_off(cfg_off);
    caught = false;
    try {
        mcts_off.search(game, 10, throwing_eval);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    TEST_CHECK(caught, "Exception propagates in disabled mode");
    TEST_CHECK(!mcts_off.has_retained_root(), "Disabled mode must reset root on exception");
    TEST_CHECK(mcts_off.live_node_count() == 0, "Live node count 0 in disabled mode after exception");

    // 4. Memory reconciliation: verify no node leaks during exception unwinding
    zeropawn::MCTS::reset_node_alloc_stats();
    {
        zeropawn::MCTS temp_mcts(cfg_reuse);
        try {
            temp_mcts.search(game, 5, throwing_eval);
        } catch (...) {}
        temp_mcts.reset_root();
    }
    TEST_CHECK(zeropawn::MCTS::total_allocated_nodes() == zeropawn::MCTS::total_freed_nodes(),
               "Allocated nodes must equal freed nodes after exception recovery");

    std::cout << "[PASS] test_mcts_exception_safety\n";
}

void test_mcts_batching() {
    auto dummy_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        int n = g.num_actions();
        std::vector<float> policy(n, 1.0f / static_cast<float>(n));
        return {policy, 0.0f};
    };

    // 1. Config default verification
    zeropawn::MCTSConfig cfg_default;
    TEST_CHECK(cfg_default.batch_size == 1, "batch_size must default to 1");

    // 2. Budget verification across batch sizes 1, 2, 4, 8 with non-multiple budget (47)
    for (int bs : {1, 2, 4, 8}) {
        zeropawn::MCTSConfig cfg;
        cfg.batch_size = bs;
        cfg.seed = 12345;
        zeropawn::MCTS mcts(cfg);
        zeropawn::ChessGame game;

        auto res = mcts.search(game, 47, dummy_eval);
        TEST_CHECK(res.new_simulations == 47, "Search budget must be exactly 47 regardless of batch size");
        TEST_CHECK(res.batch_size == bs, "SearchResult batch_size must match config batch_size");
        TEST_CHECK(res.best_action >= 0, "Valid best action must be selected");
        TEST_CHECK(mcts.total_active_virtual_losses() == 0, "No active virtual losses after search");
    }

    // 3. Batched evaluation callback invocation check
    {
        zeropawn::MCTSConfig cfg;
        cfg.batch_size = 8;
        cfg.seed = 42;
        zeropawn::MCTS mcts(cfg);
        zeropawn::ChessGame game;

        int total_batch_calls = 0;
        int max_observed_batch = 0;
        zeropawn::BatchEvaluator batch_eval = [&](const std::vector<const zeropawn::Game*>& states)
            -> std::vector<std::pair<std::vector<float>, float>> {
            total_batch_calls++;
            int sz = static_cast<int>(states.size());
            if (sz > max_observed_batch) max_observed_batch = sz;

            std::vector<std::pair<std::vector<float>, float>> out;
            out.reserve(sz);
            for (const auto* s : states) {
                out.push_back(dummy_eval(*s));
            }
            return out;
        };

        auto res = mcts.search(game, 64, dummy_eval, batch_eval);
        TEST_CHECK(res.new_simulations == 64, "Batched search must execute exactly 64 simulations");
        TEST_CHECK(total_batch_calls > 0, "Batch evaluator must be invoked");
        TEST_CHECK(max_observed_batch > 1, "Batch evaluator must receive batches of size > 1");
        TEST_CHECK(mcts.total_active_virtual_losses() == 0, "Virtual losses clean after batch search");
    }

    // 4. Subtree reuse compatibility with batching
    {
        zeropawn::MCTSConfig cfg;
        cfg.reuse_tree = true;
        cfg.batch_size = 4;
        cfg.seed = 999;
        zeropawn::MCTS mcts(cfg);
        zeropawn::ChessGame game;

        auto res1 = mcts.search(game, 60, dummy_eval);
        TEST_CHECK(res1.new_simulations == 60, "First search executes 60 simulations");
        TEST_CHECK(res1.retained_visits == 0, "First search has 0 retained visits");
        TEST_CHECK(mcts.has_retained_root(), "Retained root present with reuse_tree=true");

        int my_act = res1.best_action;
        std::string my_move = game.action_to_string(my_act);
        zeropawn::ChessGame g2;
        g2.make_move_uci(my_move);
        auto opp_moves = g2.legal_moves_uci();
        std::string opp_move = opp_moves[0];
        int opp_act = g2.string_to_action(opp_move);
        g2.make_move_uci(opp_move);

        bool advanced = mcts.advance_root(my_act, opp_act, g2);
        TEST_CHECK(advanced, "advance_root must succeed with subtree reuse under batching");

        auto res2 = mcts.search(g2, 50, dummy_eval);
        TEST_CHECK(res2.new_simulations == 50, "Second search executes exactly 50 new simulations");
        TEST_CHECK(res2.retained_visits > 0, "Second search has > 0 retained visits");
        TEST_CHECK(mcts.total_active_virtual_losses() == 0, "No active virtual losses after reuse search");
    }

    // 5. Exception safety during batched leaf evaluation
    {
        zeropawn::MCTSConfig cfg;
        cfg.reuse_tree = true;
        cfg.batch_size = 4;
        cfg.seed = 42;
        zeropawn::MCTS mcts(cfg);
        zeropawn::ChessGame game;

        int call_count = 0;
        zeropawn::BatchEvaluator throwing_batch_eval = [&](const std::vector<const zeropawn::Game*>& states)
            -> std::vector<std::pair<std::vector<float>, float>> {
            call_count++;
            if (call_count >= 2) {
                throw std::runtime_error("Simulated batched GPU OOM error");
            }
            std::vector<std::pair<std::vector<float>, float>> out;
            for (const auto* s : states) {
                out.push_back(dummy_eval(*s));
            }
            return out;
        };

        bool caught = false;
        try {
            mcts.search(game, 20, dummy_eval, throwing_batch_eval);
        } catch (const std::runtime_error& e) {
            caught = true;
            TEST_CHECK(std::string(e.what()) == "Simulated batched GPU OOM error", "Exception message intact");
        }
        TEST_CHECK(caught, "Batched evaluator exception must propagate to caller");
        TEST_CHECK(mcts.total_active_virtual_losses() == 0,
                   "All virtual losses in batch must be undone on exception");

        // Memory leak check on exception recovery
        zeropawn::MCTS::reset_node_alloc_stats();
        {
            zeropawn::MCTS temp_mcts(cfg);
            int cc = 0;
            zeropawn::BatchEvaluator err_eval = [&](const std::vector<const zeropawn::Game*>& states)
                -> std::vector<std::pair<std::vector<float>, float>> {
                cc++;
                if (cc >= 1) throw std::runtime_error("Immediate failure");
                return {};
            };
            try {
                temp_mcts.search(game, 20, dummy_eval, err_eval);
            } catch (...) {}
            temp_mcts.reset_root();
        }
        TEST_CHECK(zeropawn::MCTS::total_allocated_nodes() == zeropawn::MCTS::total_freed_nodes(),
                   "Allocated nodes must equal freed nodes after batched exception recovery");
    }

    std::cout << "[PASS] test_mcts_batching\n";
}
// A tiny deterministic game used to inject an exception from apply_action in
// the middle of batched leaf gathering (ZC-140). It is a chain of MAX_DEPTH
// states, one legal action each, and throws on a chosen global apply count.
class ThrowingGame : public zeropawn::Game {
public:
    static constexpr int MAX_DEPTH = 6;

    explicit ThrowingGame(int depth = 0, int throw_at = -1,
                          std::shared_ptr<int> calls = nullptr)
        : depth_(depth), throw_at_(throw_at),
          calls_(calls ? calls : std::make_shared<int>(0)) {}

    std::unique_ptr<zeropawn::Game> clone() const override {
        return std::make_unique<ThrowingGame>(depth_, throw_at_, calls_);
    }
    std::vector<int> legal_actions() const override {
        if (is_terminal()) return {};
        return {0};
    }
    void apply_action(int) override {
        if (throw_at_ >= 0 && ++*calls_ == throw_at_) {
            throw std::runtime_error("injected apply_action failure");
        }
        ++depth_;
    }
    bool is_terminal() const override { return depth_ >= MAX_DEPTH; }
    float terminal_value() const override { return 0.0f; }
    uint64_t get_hash() const override {
        return 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(depth_ + 1);
    }
    int num_planes() const override { return 1; }
    int state_size() const override { return 1; }
    int num_actions() const override { return 1; }
    void encode_state(float* out) const override { out[0] = static_cast<float>(depth_); }
    std::string action_to_string(int) const override { return "0"; }
    int string_to_action(const std::string&) const override { return 0; }

private:
    int depth_;
    int throw_at_;
    std::shared_ptr<int> calls_;
};


// Two commuting actions: "play 0" and "play 1". The position is identified by
// the multiset of plays (order-insensitive hash), so different action orders
// transposed into one another -- the condition that produces gather-time cache
// hits on a real board (ZC-053).
class CommutingGame : public zeropawn::Game {
public:
    static constexpr int MAX_PLAYS = 6;

    explicit CommutingGame(int a = 0, int b = 0) : a_(a), b_(b) {}

    std::unique_ptr<zeropawn::Game> clone() const override {
        return std::make_unique<CommutingGame>(a_, b_);
    }
    std::vector<int> legal_actions() const override {
        if (is_terminal()) return {};
        return {0, 1};
    }
    void apply_action(int action) override {
        if (action == 0) ++a_; else ++b_;
    }
    bool is_terminal() const override { return a_ + b_ >= MAX_PLAYS; }
    float terminal_value() const override { return 0.0f; }
    uint64_t get_hash() const override {
        return 0x100000001B3ULL * static_cast<uint64_t>(a_ + 7 * b_ + 1);
    }
    int num_planes() const override { return 1; }
    int state_size() const override { return 1; }
    int num_actions() const override { return 2; }
    void encode_state(float* out) const override {
        out[0] = static_cast<float>(a_ + 7 * b_);
    }
    std::string action_to_string(int action) const override {
        return action == 0 ? "a" : "b";
    }
    int string_to_action(const std::string& s) const override {
        return s == "a" ? 0 : (s == "b" ? 1 : -1);
    }

private:
    int a_ = 0;
    int b_ = 0;
};

void test_zc089_config_rejects_nonfinite() {
    auto expect_raise = [](const char* what, auto mutate) {
        zeropawn::MCTSConfig cfg;
        mutate(cfg);
        bool raised = false;
        try {
            zeropawn::MCTS mcts(cfg);
        } catch (const std::invalid_argument&) {
            raised = true;
        }
        TEST_CHECK(raised, what);
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    expect_raise("NZ89: NaN c_puct must raise", [nan](zeropawn::MCTSConfig& c) { c.c_puct = nan; });
    expect_raise("NZ89: +Inf c_puct must raise", [inf](zeropawn::MCTSConfig& c) { c.c_puct = inf; });
    expect_raise("NZ89: NaN dirichlet_alpha must raise",
                 [nan](zeropawn::MCTSConfig& c) { c.dirichlet_alpha = nan; });
    expect_raise("NZ89: Inf dirichlet_weight must raise",
                 [inf](zeropawn::MCTSConfig& c) { c.dirichlet_weight = inf; });
    expect_raise("NZ89: NaN fpu_reduction must raise",
                 [nan](zeropawn::MCTSConfig& c) { c.fpu_reduction = nan; });
    expect_raise("NZ89: dirichlet_weight 1.5 must raise",
                 [](zeropawn::MCTSConfig& c) { c.dirichlet_weight = 1.5f; });

    zeropawn::MCTSConfig ok;
    ok.dirichlet_weight = 1.0f;
    ok.c_puct = 0.0f;
    zeropawn::MCTS mcts(ok);
    TEST_CHECK(mcts.get_config().dirichlet_weight == 1.0f, "NZ89: boundary weight 1.0 accepted");
    std::cout << "[PASS] test_zc089_config_rejects_nonfinite\n";
}

void test_zc141_history_aliasing_rejected() {
    using zeropawn::ChessGame;
    ChessGame a;
    ChessGame b;
    const char* seq_a[] = {"g1f3", "g8f6", "f3g1", "f6g8"};
    const char* seq_b[] = {"b1c3", "b8c6", "c3b1", "c6b8"};
    for (const char* m : seq_a) TEST_CHECK(a.make_move_uci(m), "NZ141: line A move legal");
    for (const char* m : seq_b) TEST_CHECK(b.make_move_uci(m), "NZ141: line B move legal");

    TEST_CHECK(a.get_fen() == b.get_fen(), "NZ141: both lines must reach the same FEN");
    TEST_CHECK(a.get_hash() == b.get_hash(), "NZ141: board hashes are history-free");
    TEST_CHECK(a.draw_history_key() != b.draw_history_key(),
               "NZ141: draw-history keys must differ for different move histories");
    TEST_CHECK(zeropawn::MCTS::cache_key(a) != zeropawn::MCTS::cache_key(b),
               "NZ141: NN-cache keys must differ for different move histories");

    auto dummy = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()),
                                   1.0f / static_cast<float>(g.num_actions())),
                0.0f};
    };
    zeropawn::MCTSConfig cfg;
    cfg.reuse_tree = true;
    cfg.seed = 7;
    zeropawn::MCTS mcts(cfg);
    auto r1 = mcts.search(a, 40, dummy);
    TEST_CHECK(mcts.has_retained_root(), "NZ141: tree retained after first search");
    auto r2 = mcts.search(b, 20, dummy);
    TEST_CHECK(r2.retained_visits == 0,
               "NZ141: root built for a different move history must not be reused");
    TEST_CHECK(r1.new_simulations == 40 && r2.new_simulations == 20,
               "NZ141: budgets stay exact");
    std::cout << "[PASS] test_zc141_history_aliasing_rejected\n";
}

void test_zc053_cache_eviction_preserves_priors() {
    // Every state's NN policy puts 0.9 on its first legal action and spreads the
    // rest, so a node built from an evaluation always has priors[0] == 0.9. If a
    // gather-time cache hit is evicted before construction and the construction
    // re-looks the policy up (the ZC-053 bug), the node falls back to uniform
    // priors instead.
    //
    // Reaching that window by LRU luck alone is not reproducible (an earlier
    // version of this test never failed with the fix reverted). The debug switch
    // below drops every gathered hit after the gather and before any child is
    // built, which is exactly the audited ordering: the dropped keys cannot be
    // re-inserted by this batch because a state that hit the cache during the
    // gather is never a leaf of that same gather.
    zeropawn::MCTSConfig cfg;
    cfg.batch_size = 16;
    cfg.reuse_tree = true;
    cfg.seed = 11;
    cfg.nn_cache_cap = 8;  // < batch_size: a batch's own inserts can evict hits

    auto skewed = [](const zeropawn::Game& g)
        -> std::pair<std::vector<float>, float> {
        std::vector<float> policy(static_cast<size_t>(g.num_actions()), 0.0f);
        auto legal = g.legal_actions();
        if (!legal.empty()) {
            policy[legal[0]] = 0.9f;
            if (legal.size() > 1) {
                float rest = 0.1f / static_cast<float>(legal.size() - 1);
                for (size_t i = 1; i < legal.size(); ++i) policy[legal[i]] = rest;
            }
        }
        return {policy, 0.0f};
    };

    zeropawn::MCTS mcts(cfg);
    mcts.debug_set_evict_gathered_hits(true);
    CommutingGame game;

    auto res = mcts.search(game, 600, skewed);
    TEST_CHECK(res.new_simulations == 600, "NZ53: exact simulation budget under cache pressure");
    TEST_CHECK(mcts.debug_gather_cache_hits() > 0,
               "NZ53: the gather-time cache-hit path must actually be exercised");
    TEST_CHECK(mcts.debug_gather_hits_evicted() > 0,
               "NZ53: gathered hits must actually be evicted before construction");

    int checked = 0;
    for (const auto& priors : mcts.debug_all_priors()) {
        if (priors.size() < 2) continue;
        ++checked;
        TEST_CHECK(std::abs(priors[0] - 0.9f) < 1e-4f,
                   "NZ53: cached policy must survive intra-batch cache eviction");
    }
    TEST_CHECK(checked > 0, "NZ53: at least one expanded node was inspected");
    std::cout << "[PASS] test_zc053_cache_eviction_preserves_priors (hits="
              << mcts.debug_gather_cache_hits()
              << ", evicted-before-construction="
              << mcts.debug_gather_hits_evicted() << ")" << std::endl;
}

void test_zc054_no_unscored_descents() {
    auto uniform = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()),
                                   1.0f / static_cast<float>(g.num_actions())),
                0.0f};
    };
    // ZC-054 asked for dup_node to join pending_index. Instrumented sweeps show
    // the duplicate_node branch is unreachable in this checkout: a repeated state
    // inside a batch either hits the NN cache, or the rollout collides at the
    // unscored parent first. The registration is kept as a defensive invariant,
    // and this test pins both facts: the invariant holds (0 unscored descents)
    // and the branch is indeed never entered (0 duplicates).
    struct Case { const char* name; int batch; int sims; size_t cap; bool connect4; };
    const Case cases[] = {
        {"c4/b8/s30/default (audit repro)", 8, 30, 0, true},
        {"c4/b8/s300/default", 8, 300, 0, true},
        {"comm/b16/s400/cap2", 16, 400, 2, false},
    };
    for (const auto& c : cases) {
        zeropawn::MCTSConfig cfg;
        cfg.batch_size = c.batch;
        cfg.seed = 42;
        cfg.nn_cache_cap = c.cap;
        zeropawn::MCTS mcts(cfg);
        int budget = c.sims;
        if (c.connect4) {
            zeropawn::Connect4 game;
            auto res = mcts.search(game, budget, uniform);
            TEST_CHECK(res.new_simulations == budget, "NZ54: exact simulation budget");
        } else {
            CommutingGame game;
            auto res = mcts.search(game, budget, uniform);
            TEST_CHECK(res.new_simulations == budget, "NZ54: exact simulation budget");
        }
        TEST_CHECK(mcts.debug_batch_duplicates() == 0,
                   "NZ54: duplicate_node branch is not reached in this checkout");
        TEST_CHECK(mcts.debug_unscored_descents() == 0,
                   "NZ54: no rollout may descend through an unscored pending node");
        TEST_CHECK(mcts.total_active_virtual_losses() == 0, "NZ54: no leaked virtual losses");
        std::cout << "[INFO] ZC-054 " << c.name
                  << ": duplicates=" << mcts.debug_batch_duplicates()
                  << " unscored_descents=" << mcts.debug_unscored_descents() << std::endl;
    }
    std::cout << "[PASS] test_zc054_no_unscored_descents" << std::endl;
}

void test_zc140_gather_exception_reverts_virtual_loss() {
    auto dummy = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()), 1.0f), 0.0f};
    };
    // Throw on the 2nd apply_action: mid-gather, before that candidate joins the
    // batch, which is exactly the path the batch-wide guard could not cover.
    ThrowingGame game(0, 2);
    zeropawn::MCTSConfig cfg;
    cfg.batch_size = 4;
    cfg.reuse_tree = true;
    cfg.seed = 5;
    zeropawn::MCTS mcts(cfg);

    bool caught = false;
    try {
        mcts.search(game, 20, dummy);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    TEST_CHECK(caught, "NZ140: injected apply_action failure must propagate");
    TEST_CHECK(mcts.total_active_virtual_losses() == 0,
               "NZ140: virtual losses from an aborted candidate must be reverted");
    std::cout << "[PASS] test_zc140_gather_exception_reverts_virtual_loss\n";
}

void test_zc199_batched_serial_divergence_documented() {
    auto dummy = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()),
                                   1.0f / static_cast<float>(g.num_actions())),
                0.0f};
    };
    zeropawn::ChessGame game;
    zeropawn::MCTSConfig serial_cfg;
    serial_cfg.batch_size = 1;
    serial_cfg.seed = 42;
    serial_cfg.reuse_tree = true;
    zeropawn::MCTSConfig batched_cfg;
    batched_cfg.batch_size = 8;
    batched_cfg.seed = 42;
    batched_cfg.reuse_tree = true;
    zeropawn::MCTS serial_mcts(serial_cfg);
    zeropawn::MCTS batched_mcts(batched_cfg);

    auto r1 = serial_mcts.search(game, 32, dummy);
    auto r8 = batched_mcts.search(game, 32, dummy);
    TEST_CHECK(r1.new_simulations == 32 && r8.new_simulations == 32,
               "NZ199: both paths spend the exact budget");
    float sum1 = 0.0f, sum8 = 0.0f;
    for (float v : r1.action_visits) sum1 += v;
    for (float v : r8.action_visits) sum8 += v;
    TEST_CHECK(std::abs(sum1 - 1.0f) < 1e-4f, "NZ199: serial distribution normalized");
    TEST_CHECK(std::abs(sum8 - 1.0f) < 1e-4f, "NZ199: batched distribution normalized");
    TEST_CHECK(r1.best_action >= 0 && r8.best_action >= 0, "NZ199: both return a legal move");
    TEST_CHECK(serial_mcts.live_node_count() > 1 && batched_mcts.live_node_count() > 1,
               "NZ199: both paths build a tree");
    // Node counts and visit distributions are allowed to differ (virtual loss +
    // intra-batch dedup); see the documented contract in mcts.hpp.
    std::cout << "[PASS] test_zc199_batched_serial_divergence_documented (serial_nodes="
              << serial_mcts.live_node_count()
              << ", batched_nodes=" << batched_mcts.live_node_count() << ")\n";
}

void test_zc042_castling_right_dropped_for_displaced_rook() {
    // ZC-042: the vendored parser's findRookOnSide fallback binds a castling
    // right to a rook that is NOT on its home square, so movegen emits e1c1 and
    // makeMove asserts. ChessGame::set_fen drops any right whose king or rook is
    // displaced; this test pins that the displaced-rook position has no
    // castling move while the home-rank control still does.
    zeropawn::ChessGame displaced("4k3/8/8/8/8/8/8/1R2K3 w Q - 0 1");
    bool displaced_castles = false;
    for (const auto& m : displaced.legal_moves_uci()) {
        if (m == "e1c1" || m == "e1g1") displaced_castles = true;
    }
    TEST_CHECK(!displaced_castles,
               "NZ42: a displaced rook must not grant a castling move");

    zeropawn::ChessGame home("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1");
    bool home_castles = false;
    for (const auto& m : home.legal_moves_uci()) {
        if (m == "e1c1") home_castles = true;
    }
    TEST_CHECK(home_castles, "NZ42: control position must still allow e1c1");
    std::cout << "[PASS] test_zc042_castling_right_dropped_for_displaced_rook\n";
}

void test_zc043_offboard_uci_rejected() {
    // ZC-043: off-board coordinates used to wrap around (a9b1 -> negative /
    // aliased square index). move_to_index must return the -1 sentinel.
    zeropawn::ChessGame game;
    TEST_CHECK(zeropawn::move_to_index(game, "a9b1") == -1,
               "NZ43: rank 9 must be rejected");
    TEST_CHECK(zeropawn::move_to_index(game, "i1g3") == -1,
               "NZ43: file i must be rejected");
    TEST_CHECK(zeropawn::move_to_index(game, "a0a1") == -1,
               "NZ43: rank 0 must be rejected");
    TEST_CHECK(zeropawn::move_to_index(game, "e2e4") >= 0,
               "NZ43: a legal on-board move must still encode");
    std::cout << "[PASS] test_zc043_offboard_uci_rejected\n";
}

void test_zc044_dirichlet_reapplied_when_subtree_becomes_root() {
    // ZC-044: promoting a retained subtree to root with advance_root() must
    // re-apply Dirichlet noise when self-play noise is enabled -- the reused
    // root already has priors, so a "only if no priors" guard silently drops
    // exploration noise from turn 2 onward.
    auto uniform = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()),
                                   1.0f / static_cast<float>(g.num_actions())),
                0.0f};
    };
    zeropawn::MCTSConfig cfg;
    cfg.batch_size = 1;
    cfg.add_noise = true;
    cfg.dirichlet_weight = 0.25f;
    cfg.dirichlet_alpha = 1.0f;
    cfg.seed = 5;
    cfg.reuse_tree = true;
    zeropawn::MCTS mcts(cfg);
    zeropawn::Connect4 game;
    auto res = mcts.search(game, 200, uniform);
    const int my_action = res.best_action;
    TEST_CHECK(my_action >= 0, "NZ44: search must return a move");
    auto before = mcts.debug_child_priors(my_action);
    TEST_CHECK(!before.empty(), "NZ44: the promoted child must be expanded");

    zeropawn::Connect4 after_my = game;
    after_my.apply_action(my_action);
    TEST_CHECK(mcts.advance_root(my_action, after_my),
               "NZ44: advance_root must succeed");
    auto after = mcts.debug_root_priors();
    TEST_CHECK(after.size() == before.size(), "NZ44: promoted root keeps its action set");
    bool differs = false;
    for (size_t i = 0; i < after.size() && i < before.size(); ++i) {
        if (std::abs(after[i] - before[i]) > 1e-6f) differs = true;
    }
    TEST_CHECK(differs,
               "NZ44: Dirichlet noise must be re-applied to the promoted root's priors");

    // Control: with noise disabled the promoted priors are carried over unchanged.
    zeropawn::MCTSConfig quiet_cfg = cfg;
    quiet_cfg.add_noise = false;
    quiet_cfg.seed = 5;
    zeropawn::MCTS quiet(quiet_cfg);
    zeropawn::Connect4 game2;
    auto res2 = quiet.search(game2, 200, uniform);
    const int quiet_action = res2.best_action;
    auto quiet_before = quiet.debug_child_priors(quiet_action);
    zeropawn::Connect4 quiet_after_state = game2;
    quiet_after_state.apply_action(quiet_action);
    TEST_CHECK(quiet.advance_root(quiet_action, quiet_after_state),
               "NZ44: control advance_root must succeed");
    auto quiet_after = quiet.debug_root_priors();
    bool same = quiet_after.size() == quiet_before.size();
    for (size_t i = 0; same && i < quiet_after.size(); ++i) {
        same = std::abs(quiet_after[i] - quiet_before[i]) <= 1e-6f;
    }
    TEST_CHECK(same, "NZ44: without noise the priors must be carried over unchanged");
    std::cout << "[PASS] test_zc044_dirichlet_reapplied_when_subtree_becomes_root\n";
}

void test_zc045_max_nodes_cap_preserves_result() {
    // ZC-045: exceeding max_nodes must cap the RETAINED tree without destroying
    // the search result. The audited ordering reset the root before aggregation
    // and returned an uninitialized move; here the aggregate is computed first
    // and the move/visit distribution must still be valid.
    auto uniform = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(static_cast<size_t>(g.num_actions()),
                                   1.0f / static_cast<float>(g.num_actions())),
                0.0f};
    };
    zeropawn::MCTSConfig cfg;
    cfg.batch_size = 1;
    cfg.max_nodes = 5;
    cfg.reuse_tree = true;
    cfg.seed = 3;
    zeropawn::MCTS mcts(cfg);
    zeropawn::Connect4 game;
    auto res = mcts.search(game, 300, uniform);
    TEST_CHECK(res.new_simulations == 300, "NZ45: the full budget must still be spent");
    TEST_CHECK(res.best_action >= 0, "NZ45: a node-capped search must return a real move");
    auto legal = game.legal_actions();
    bool legal_best = false;
    for (int a : legal) if (a == res.best_action) legal_best = true;
    TEST_CHECK(legal_best, "NZ45: the returned move must be legal at the root");
    float total = 0.0f;
    for (float v : res.action_visits) total += v;
    TEST_CHECK(std::abs(total - 1.0f) < 1e-4f,
               "NZ45: the visit distribution must be normalized");
    TEST_CHECK(!mcts.has_retained_root(),
               "NZ45: the node cap must still be enforced on the retained tree");
    std::cout << "[PASS] test_zc045_max_nodes_cap_preserves_result\n";
}

void test_search_batched() {
    zeropawn::ChessGame game;
    zeropawn::MCTSConfig config;
    config.seed = 42;
    zeropawn::MCTS mcts(config);

    auto batch_eval = [](const std::vector<float>& flat, int n)
        -> std::pair<std::vector<float>, std::vector<float>> {
        std::vector<float> policy(static_cast<size_t>(n) * 4672, 1.0f / 4672.0f);
        std::vector<float> values(static_cast<size_t>(n), 0.0f);
        return {std::move(policy), std::move(values)};
    };

    // 1. Batch size 1
    mcts.set_seed(42);
    auto res_b1 = mcts.search_batched(game, 100, batch_eval, 1);
    float sum1 = 0.0f;
    for (float v : res_b1.action_visits) sum1 += v;
    TEST_CHECK(std::abs(sum1 - 1.0f) < 1e-4f, "Batched B=1 action visits must sum to 1.0");

    // 2. Batch size 16
    mcts.set_seed(42);
    auto res_b16 = mcts.search_batched(game, 100, batch_eval, 16);
    float sum16 = 0.0f;
    for (float v : res_b16.action_visits) sum16 += v;
    TEST_CHECK(std::abs(sum16 - 1.0f) < 1e-4f, "Batched B=16 action visits must sum to 1.0");

    // 3. Mate in 1 with batched search (B=8)
    // Scholar's mate: 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#
    zeropawn::ChessGame mate_game("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1");
    mcts.set_seed(12345);
    auto mate_res = mcts.search_batched(mate_game, 100, batch_eval, 8);
    std::string mate_move = mate_game.action_to_string(mate_res.best_action);
    TEST_CHECK(mate_move == "f3f7", "Batched MCTS must find mate in 1 (f3f7)");

    std::cout << "[PASS] test_search_batched\n";
}

void test_apply_action_invalid_raises() {
    // F-4: an undecodable action index must throw (never silently no-op).
    zeropawn::ChessGame game;
    bool raised = false;
    try {
        game.apply_action(-1);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action(-1) must raise std::invalid_argument");

    raised = false;
    try {
        game.apply_action(999999);
    } catch (const std::exception&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action(999999) must raise");

    // State must be untouched and the game still fully usable.
    TEST_CHECK(game.legal_actions().size() == 20, "startpos still has 20 legal actions");
    game.apply_action(game.legal_actions()[0]);
    TEST_CHECK(game.history_len() == 1, "valid action still applies");
    std::cout << "[PASS] test_apply_action_invalid_raises\n";
}

void test_abort_fn_stops_search() {
    // F-3: the abort predicate stops the search and reports actual sims.
    zeropawn::ChessGame game;
    zeropawn::MCTSConfig cfg;
    zeropawn::MCTS mcts(cfg);
    auto eval_fn = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
        return {std::vector<float>(g.num_actions(), 1.0f / g.num_actions()), 0.0f};
    };

    int polls = 0;
    zeropawn::AbortFn abort_fn = [&polls]() {
        polls++;
        return polls > 2;  // abort on the 3rd poll (sim 64)
    };
    auto res = mcts.search(game, 10000, eval_fn, nullptr, abort_fn);
    TEST_CHECK(res.new_simulations > 0 && res.new_simulations <= 64, "aborted search reports actual sims (<= 64)");
    TEST_CHECK(polls > 2, "abort predicate was triggered");

    auto full = mcts.search(game, 50, eval_fn);
    TEST_CHECK(full.new_simulations == 50, "unaborted search reports full budget");
    TEST_CHECK(mcts.total_active_virtual_losses() == 0, "no residual virtual loss after abort");
    std::cout << "[PASS] test_abort_fn_stops_search\n";
}

void test_perft_depth_limits() {
    // Remediation F-02: negative and excessive depths must raise instead of
    // recursing (perft(20000) previously overflowed the stack and killed the
    // process; negative depths silently returned 1).
    zeropawn::ChessGame game;
    bool raised = false;
    try {
        game.perft(-1);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "perft(-1) must raise std::invalid_argument");

    raised = false;
    try {
        game.perft(zeropawn::ChessGame::MAX_PERFT_DEPTH + 1);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "perft beyond MAX_PERFT_DEPTH must raise");

    raised = false;
    try {
        game.perft(20000);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "perft(20000) must raise instead of overflowing the stack");

    // Depth 0 is the standard convention (1 node) and the reachable workload
    // is unaffected.
    TEST_CHECK(game.perft(0) == 1ULL, "perft(0) == 1");
    TEST_CHECK(game.perft(4) == 197281ULL, "perft(4) still exact after validation");
    std::cout << "[PASS] test_perft_depth_limits\n";
}

void test_apply_action_illegal_raises() {
    // Remediation F-05: an in-range but ILLEGAL action previously mutated the
    // game silently (pawn teleported a2->a5). It must raise and leave the
    // state untouched; legal actions must still apply.
    zeropawn::ChessGame game;
    int idx = game.string_to_action("a2a5");
    TEST_CHECK(idx >= 0, "a2a5 decodes to an in-range index");
    std::string fen_before = game.get_fen();
    uint64_t hash_before = game.get_hash();
    bool raised = false;
    try {
        game.apply_action(idx);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action(a2a5) must raise on an illegal action");
    TEST_CHECK(game.get_fen() == fen_before, "FEN unchanged after illegal apply_action");
    TEST_CHECK(game.get_hash() == hash_before, "hash unchanged after illegal apply_action");
    TEST_CHECK(game.history_len() == 0, "history unchanged after illegal apply_action");

    // A legal action still applies (hot path preserved for valid callers).
    int legal_idx = game.legal_actions()[0];
    game.apply_action(legal_idx);
    TEST_CHECK(game.history_len() == 1, "legal action still applies");
    std::cout << "[PASS] test_apply_action_illegal_raises\n";
}

void test_connect4_bounds_and_validation() {
    // Remediation F-01: out-of-range cell() indices must raise, not read OOB.
    zeropawn::Connect4 c4;
    bool raised = false;
    try {
        c4.cell(6, 0);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "cell(6,0) must raise");
    raised = false;
    try {
        c4.cell(-1, 0);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "cell(-1,0) must raise");
    raised = false;
    try {
        c4.cell(0, 7);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "cell(0,7) must raise");
    TEST_CHECK(c4.cell(0, 0) == 0, "valid cell access still works");

    // Remediation REM-02: illegal apply_action must raise instead of silently
    // ignoring (out-of-range, full column, finished game).
    raised = false;
    try {
        c4.apply_action(-1);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action(-1) must raise");
    raised = false;
    try {
        c4.apply_action(7);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action(7) must raise");

    zeropawn::Connect4 full;
    // Alternating owners fill column 0 to the top without a vertical win.
    for (int i = 0; i < zeropawn::Connect4::ROWS; ++i) {
        full.apply_action(0);
    }
    TEST_CHECK(!full.is_terminal(), "alternating column fill does not end the game");
    // Column 0 now holds ROWS pieces: applying again must raise.
    raised = false;
    try {
        full.apply_action(0);
    } catch (const std::invalid_argument&) {
        raised = true;
    }
    TEST_CHECK(raised, "apply_action on a full column must raise");
    TEST_CHECK(full.cell(zeropawn::Connect4::ROWS - 1, 0) == 2, "full column top cell unchanged");

    // Remediation REM-01: string_to_action accepts only column digits.
    TEST_CHECK(full.string_to_action("0") == 0, "\"0\" decodes to 0");
    TEST_CHECK(full.string_to_action("6") == 6, "\"6\" decodes to 6");
    TEST_CHECK(full.string_to_action("9") == -1, "\"9\" is undecodable");
    TEST_CHECK(full.string_to_action("abc") == -1, "\"abc\" is undecodable");
    TEST_CHECK(full.string_to_action("") == -1, "\"\" is undecodable");
    TEST_CHECK(full.string_to_action("10") == -1, "multi-char strings are undecodable");
    std::cout << "[PASS] test_connect4_bounds_and_validation\n";
}

void test_mcts_config_validation() {
    // Remediation F-11: semantically invalid configurations must be rejected
    // at MCTS construction instead of silently degrading search.
    using Mutator = void (*)(zeropawn::MCTSConfig&);
    auto expect_raise = [](const char* what, Mutator mutate) {
        zeropawn::MCTSConfig cfg;
        mutate(cfg);
        bool raised = false;
        try {
            zeropawn::MCTS mcts(cfg);
        } catch (const std::invalid_argument&) {
            raised = true;
        }
        TEST_CHECK(raised, what);
    };
    expect_raise("negative c_puct must raise", [](zeropawn::MCTSConfig& c) { c.c_puct = -1.0f; });
    expect_raise("zero dirichlet_alpha must raise", [](zeropawn::MCTSConfig& c) { c.dirichlet_alpha = 0.0f; });
    expect_raise("negative dirichlet_weight must raise", [](zeropawn::MCTSConfig& c) { c.dirichlet_weight = -0.1f; });
    expect_raise("negative fpu_reduction must raise", [](zeropawn::MCTSConfig& c) { c.fpu_reduction = -1.0f; });
    expect_raise("negative virtual_loss must raise", [](zeropawn::MCTSConfig& c) { c.virtual_loss = -2; });
    expect_raise("batch_size 0 must raise", [](zeropawn::MCTSConfig& c) { c.batch_size = 0; });
    expect_raise("max_nodes 0 must raise", [](zeropawn::MCTSConfig& c) { c.max_nodes = 0; });

    // The documented defaults and every legitimate configuration still work.
    zeropawn::MCTSConfig valid;
    valid.c_puct = 0.0f;      // 0 is allowed (pure exploitation)
    valid.batch_size = 64;
    valid.max_nodes = 1;
    zeropawn::MCTS mcts(valid);
    TEST_CHECK(mcts.get_config().batch_size == 64, "valid config constructed");
    std::cout << "[PASS] test_mcts_config_validation\n";
}

void test_chess_rules_remediation() {
    using zeropawn::ChessGame;

    // ------------------------------------------------------------------
    // CR-01: en-passant position identity must not depend on the path.
    // The audit repro: after 1.d4 the black e4 pawn's EP capture is
    // pseudo-legal but illegal (exd3 e.p. opens the Qh4-a4 rank against the
    // a4 king). Play path and FEN path must produce identical state.
    // ------------------------------------------------------------------
    ChessGame play("8/8/8/8/k3p2Q/8/3P4/3K4 w - - 0 1");
    TEST_CHECK(play.make_move_uci("d2d4"), "d2d4 legal");
    ChessGame load(play.get_fen());
    TEST_CHECK(play.get_hash() == load.get_hash(), "CR-01: play/FEN hashes must match (white)");
    TEST_CHECK(play.get_fen() == load.get_fen(), "CR-01: play/FEN FENs must match (white)");
    TEST_CHECK(load.get_fen().find(" d3 ") == std::string::npos,
               "CR-01: illegal EP square must not be serialized");

    // Black-side mirror of the same horizontal-pin family.
    ChessGame play_b("3k4/3p4/8/8/K2pP2q/8/8/8 b - - 0 1");
    TEST_CHECK(play_b.make_move_uci("d7d5"), "d7d5 legal");
    ChessGame load_b(play_b.get_fen());
    TEST_CHECK(play_b.get_hash() == load_b.get_hash(), "CR-01: play/FEN hashes must match (black)");
    TEST_CHECK(play_b.get_fen() == load_b.get_fen(), "CR-01: play/FEN FENs must match (black)");

    // Fully legal EP must still be recorded after a double push.
    ChessGame legal_ep("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
    TEST_CHECK(legal_ep.make_move_uci("e2e4"), "e2e4 legal");
    TEST_CHECK(legal_ep.get_fen().find(" e3 ") != std::string::npos,
               "legal EP square is serialized");
    ChessGame legal_ep_load(legal_ep.get_fen());
    TEST_CHECK(legal_ep.get_hash() == legal_ep_load.get_hash(), "legal EP identity across paths");

    // EP state must remain hash-distinguishable when it is legal.
    ChessGame with_ep("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");
    ChessGame without_ep("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1");
    TEST_CHECK(with_ep.get_hash() != without_ep.get_hash(),
               "legal-EP and no-EP positions must hash differently");

    // FEN round-trip idempotence on the repro family.
    for (const char* fen : {"8/8/8/8/k2Pp2Q/8/8/3K4 b - - 0 1",
                            "3k4/8/8/K2pP2q/8/8/8/8 w - - 0 1",
                            "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
                            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}) {
        ChessGame g(fen);
        TEST_CHECK(g.get_fen() == fen, "loaded FEN serializes unchanged");
    }

    // ------------------------------------------------------------------
    // CR-02: structurally malformed board layouts are rejected instead of
    // being silently transformed; every rejection preserves prior state.
    // ------------------------------------------------------------------
    ChessGame g;
    g.make_move_uci("e2e4");
    const std::string pre_fen = g.get_fen();
    const uint64_t pre_hash = g.get_hash();
    const char* bad_fens[] = {
        "4k3/8/8/8/8/8/8/qqqqqqqqK w - - 0 1",  // the audit's rank-overflow repro
        "4k3/8/8/8/8/8/8/9q w - - 0 1",          // compression digit 9
        "4k3/8/8/8/8/8/8/0q w - - 0 1",          // compression digit 0
        "4k3/8/8/8/8/8/8/4K2 w - - 0 1",         // short final rank
        "4k3/8/8/8/8/8/4K/8 w - - 0 1",          // short rank mid-board (7 squares)
        "4k3/8/8/8/8/8/8/4K3/8 w - - 0 1",       // 9 ranks
        "4k3/8/8/8/8/8/8 w - - 0 1",             // 7 ranks
        "4k3/8/8/8/8/8/8//4K3 w - - 0 1",        // empty rank
        "4k3/8/8/8/8/8/8/4K3/ w - - 0 1",        // trailing separator
        "4k3/8/8/8/8/8/8/4K3X w - - 0 1",        // invalid piece char
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",   // trailing garbage field
        "4k3  8/8/8/8/8/8/8/4K3 w - - 0 1",      // consecutive separators
    };
    for (const char* bad : bad_fens) {
        TEST_CHECK(!g.set_fen(bad), "malformed FEN must be rejected");
        TEST_CHECK(g.get_fen() == pre_fen && g.get_hash() == pre_hash,
                   "rejected FEN must not mutate state");
    }
    // Valid structural variants still load (44 == 8 squares of compression).
    TEST_CHECK(g.set_fen("4k3/8/8/8/8/8/44/4K3 w - - 0 1"), "valid compression accepted");
    TEST_CHECK(g.set_fen(pre_fen), "valid FEN re-loads after rejections");

    // ------------------------------------------------------------------
    // REM-CR-08 (found during this remediation): a king-less FEN carrying
    // castling rights for the king-less side made the vendored setFen
    // dereference a missing king (undefined lsb of an empty bitboard) while
    // initializing the castling-path table -- flaky out-of-bounds access
    // and segfault (~70% per attempt on the pre-remediation build). The
    // structural gate must reject king-less and multi-king placements
    // BEFORE the vendored parser runs. The first FEN is the fuzz killer:
    // Kiwipete with the black king replaced by a white king.
    // ------------------------------------------------------------------
    const char* king_faults[] = {
        "r3K2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/8 w KQkq - 0 1",
        "8/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/K3K3 w - - 0 1",
        "8/8/8/8/8/8/8/8 w - - 0 1",
    };
    for (const char* bad : king_faults) {
        ChessGame k;
        TEST_CHECK(!k.set_fen(bad), "king-less/multi-king FEN must be rejected pre-parse");
        TEST_CHECK(k.get_hash() == ChessGame().get_hash(), "rejected FEN must not mutate state");
    }

    // ------------------------------------------------------------------
    // CR-03: negative, malformed, or out-of-range counters are rejected;
    // representable boundaries are accepted.
    // ------------------------------------------------------------------
    const char* bad_counters[] = {
        "4k3/8/8/8/8/8/8/4K3 w - - -5 1",
        "4k3/8/8/8/8/8/8/4K3 b - - 0 -3",
        "4k3/8/8/8/8/8/8/4K3 w - - 256 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 32769",
        "4k3/8/8/8/8/8/8/4K3 w - - 1x 1",
        "4k3/8/8/8/8/8/8/4K3 w - - x1 1",
        "4k3/8/8/8/8/8/8/4K3 w - - +5 1",
        "4k3/8/8/8/8/8/8/4K3 w - -  1",  // empty halfmove field (double space)
    };
    TEST_CHECK(g.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), "clean FEN loads");
    const std::string counter_pre_fen = g.get_fen();
    for (const char* bad : bad_counters) {
        TEST_CHECK(!g.set_fen(bad), "invalid counter must be rejected");
        TEST_CHECK(g.get_fen() == counter_pre_fen, "rejected counter must not mutate state");
    }
    TEST_CHECK(g.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), "halfmove 0 accepted");
    // ZC-217: fullmove 32768 overflowed the 16-bit ply counter on the next move,
    // so 32767 is the largest accepted value.
    TEST_CHECK(!g.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 255 32768"),
               "fullmove 32768 must be rejected");
    TEST_CHECK(g.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 255 32767"), "counter upper bounds accepted");
    TEST_CHECK(g.half_move_clock() == 255 && g.full_move_number() == 32767,
               "boundary counters stored exactly");

    // ------------------------------------------------------------------
    // CR-04: insufficient material must classify the multi-bishop dead
    // positions correctly without false positives on playable material.
    // ------------------------------------------------------------------
    const struct {
        const char* fen;
        bool insufficient;
    } material_cases[] = {
        {"8/8/8/4k3/2b5/8/8/4KB1B w - - 0 1", true},   // audit repro: K+2 light B vs K+light B
        {"8/8/8/4k3/8/8/8/4KB1B w - - 0 1", true},     // K+2 light bishops vs K
        {"8/8/8/4k3/2b5/8/8/4KB2 w - - 0 1", true},    // KB vs KB same color
        {"8/8/8/4k3/2b5/8/8/4K1B1 w - - 0 1", false},  // KB vs KB opposite color
        {"8/8/8/4k3/2n5/8/8/4K1N1 w - - 0 1", false},  // KN vs KN (selfmate material)
        {"8/8/8/4k3/8/8/8/4KN2 w - - 0 1", true},      // KN vs K
        {"8/8/8/4k3/8/8/8/4KNN1 w - - 0 1", false},    // true KNN vs K (helpmate exists)
        {"8/8/8/4k3/2n5/8/8/4KB1B w - - 0 1", false},  // KBB vs KN (knight can selfmate)
        {"8/8/8/4k3/8/8/8/4KBB1 w - - 0 1", false},    // opposite-colored bishop pair
        {"8/8/8/4k3/2q5/8/8/4K1N1 w - - 0 1", false},  // KN vs KQ
        {"8/8/8/4k3/2r5/8/8/4K1N1 w - - 0 1", false},  // KN vs KR
        {"8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", false},    // KP vs K
        {"8/8/8/4k3/8/8/8/4KR2 w - - 0 1", false},     // KR vs K
        {"8/8/8/4k3/8/8/8/4KBN1 w - - 0 1", false},    // KBN vs K
        {"8/8/8/4k3/8/8/8/4K3 w - - 0 1", true},       // K vs K
    };
    for (const auto& mc : material_cases) {
        ChessGame m(mc.fen);
        TEST_CHECK(m.is_insufficient_material() == mc.insufficient,
                   mc.fen);
    }
    std::cout << "[PASS] test_chess_rules_remediation\n";
}

void test_zc052() {
    // Guards chess_game.cpp / encoder.cpp (move_to_index, uciToMove) which
    // rely on chess::Square::NO_SQ reporting !is_valid().
    chess::Square sq(chess::Square::underlying::NO_SQ);
    TEST_CHECK(!sq.is_valid(), "NO_SQ must not be valid");
    std::cout << "[PASS] test_zc052\n";
}

void test_wp_m01_cpp_rules() {
    // ZC-165: Halfmove clock >= 256 plies does not overflow uint8 during move execution
    zeropawn::ChessGame g("4k3/8/8/8/8/8/8/4K3 w - - 255 1");
    TEST_CHECK(g.half_move_clock() == 255, "halfmove 255 loaded");
    TEST_CHECK(g.make_move_uci("e1e2"), "make move e1e2");
    TEST_CHECK(g.half_move_clock() == 256, "halfmove clock increments to 256 without uint8 overflow");
    TEST_CHECK(g.is_50_move_rule(), "50-move rule true at 256 halfmoves");
    TEST_CHECK(g.make_move_uci("e8e7"), "make move e8e7");
    TEST_CHECK(g.half_move_clock() == 257, "halfmove clock increments to 257");
    TEST_CHECK(g.is_50_move_rule(), "50-move rule true at 257 halfmoves");

    // ZC-167: index_to_move validates friendly piece color on source square
    zeropawn::ChessGame start;
    // In startpos, e3 (index where from_sq is e3) is empty
    int empty_from_action = (2 * 8 + 4) * 73 + 0; // e3 to e4 (dir_id 0, dist 1)
    TEST_CHECK(zeropawn::index_to_move(start, empty_from_action) == "", "index_to_move on empty square must return empty");
    // Enemy piece on source square: e7 has black pawn, white is to move
    int black_from_action = (6 * 8 + 4) * 73 + 0; // e7 square from white perspective
    TEST_CHECK(zeropawn::index_to_move(start, black_from_action) == "", "index_to_move on enemy piece must return empty");

    // ZC-171: is_repetition(0) must return false on non-repeated states
    zeropawn::ChessGame rep_game;
    TEST_CHECK(!rep_game.is_repetition(0), "startpos is_repetition(0) is false");
    rep_game.make_move_uci("e2e4");
    rep_game.make_move_uci("e7e5");
    rep_game.make_move_uci("g1f3");
    TEST_CHECK(!rep_game.is_repetition(0), "g1f3 is_repetition(0) is false");

    // ZC-173: legal_moves_uci is deterministically sorted
    auto legal_uci = start.legal_moves_uci();
    TEST_CHECK(std::is_sorted(legal_uci.begin(), legal_uci.end()), "legal_moves_uci must be sorted");

    std::cout << "[PASS] test_wp_m01_cpp_rules\n";
}

void test_wp_l01_remediation() {
    // ZC-263: UCI uppercase underpromotion alias check
    // Position: White pawn on e7, can promote to Q, R, B, N
    {
        zeropawn::ChessGame g;
        TEST_CHECK(g.set_fen("8/4P3/8/8/8/8/8/k6K w - - 0 1"), "set_fen promotion position");

        // Verify case-insensitive legality
        TEST_CHECK(g.is_legal("e7e8q") && g.is_legal("e7e8Q"), "e7e8q / e7e8Q is legal");
        TEST_CHECK(g.is_legal("e7e8r") && g.is_legal("e7e8R"), "e7e8r / e7e8R is legal");
        TEST_CHECK(g.is_legal("e7e8b") && g.is_legal("e7e8B"), "e7e8b / e7e8B is legal");
        TEST_CHECK(g.is_legal("e7e8n") && g.is_legal("e7e8N"), "e7e8n / e7e8N is legal");

        // Illegal king promotion
        TEST_CHECK(!g.is_legal("e7e8k") && !g.is_legal("e7e8K"), "e7e8k / e7e8K is illegal");

        // Test make_move_uci with uppercase 'N'
        zeropawn::ChessGame gn = g;
        TEST_CHECK(gn.make_move_uci("e7e8N"), "make_move_uci e7e8N succeeds");
        TEST_CHECK(gn.raw_board().at(chess::Square("e8")).type() == chess::PieceType::KNIGHT,
                   "e7e8N must promote to KNIGHT, not QUEEN");

        // Test make_move_uci with uppercase 'R'
        zeropawn::ChessGame gr = g;
        TEST_CHECK(gr.make_move_uci("e7e8R"), "make_move_uci e7e8R succeeds");
        TEST_CHECK(gr.raw_board().at(chess::Square("e8")).type() == chess::PieceType::ROOK,
                   "e7e8R must promote to ROOK, not QUEEN");

        // Test make_move_uci with uppercase 'B'
        zeropawn::ChessGame gb = g;
        TEST_CHECK(gb.make_move_uci("e7e8B"), "make_move_uci e7e8B succeeds");
        TEST_CHECK(gb.raw_board().at(chess::Square("e8")).type() == chess::PieceType::BISHOP,
                   "e7e8B must promote to BISHOP, not QUEEN");

        // Test make_move_uci with uppercase 'Q'
        zeropawn::ChessGame gq = g;
        TEST_CHECK(gq.make_move_uci("e7e8Q"), "make_move_uci e7e8Q succeeds");
        TEST_CHECK(gq.raw_board().at(chess::Square("e8")).type() == chess::PieceType::QUEEN,
                   "e7e8Q promotes to QUEEN");
    }

    // Black uppercase promotion
    {
        zeropawn::ChessGame gb;
        TEST_CHECK(gb.set_fen("8/8/8/8/8/8/4p3/k6K b - - 0 1"), "black pawn on e2");
        TEST_CHECK(gb.is_legal("e2e1N"), "e2e1N is legal for black");
        TEST_CHECK(gb.make_move_uci("e2e1N"), "make_move_uci e2e1N succeeds");
        TEST_CHECK(gb.raw_board().at(chess::Square("e1")).type() == chess::PieceType::KNIGHT,
                   "e2e1N promotes to black KNIGHT");
    }

    // ZC-264: Unified root aggregation in search() delegating to aggregate()
    {
        zeropawn::ChessGame game;
        zeropawn::MCTSConfig cfg;
        cfg.batch_size = 1;
        cfg.reuse_tree = false;
        zeropawn::MCTS mcts(cfg);

        auto dummy_eval = [](const zeropawn::Game& g) -> std::pair<std::vector<float>, float> {
            std::vector<float> p(g.num_actions(), 0.0f);
            auto legals = g.legal_actions();
            for (int a : legals) {
                p[a] = 1.0f / legals.size();
            }
            return {p, 0.05f};
        };

        zeropawn::SearchResult res = mcts.search(game, 30, dummy_eval);
        TEST_CHECK(res.best_action >= 0, "res.best_action is valid");
        TEST_CHECK(res.new_simulations == 30, "res.new_simulations matches simulation budget");
        TEST_CHECK(res.action_visits.size() == static_cast<size_t>(game.num_actions()),
                   "action_visits matches num_actions");

        float sum_v = 0.0f;
        for (float v : res.action_visits) sum_v += v;
        TEST_CHECK(std::abs(sum_v - 1.0f) < 1e-4f, "action_visits sums to 1.0");
    }

    std::cout << "[PASS] test_wp_l01_remediation\n";
}

void test_move_to_index_promo_sentinel() {
    // Audit 2026-11-28 NB-1: promotion strings whose 5th char is outside
    // [qrbn] (case-insensitive) must be rejected with the -1 undecodable
    // sentinel (REM-01 contract) instead of falling into the queen-ray branch
    // where a promotion-shaped delta silently resolved to the queen plane
    // ("e7e8k" used to return the e7e8q index 3796).
    zeropawn::ChessGame game;
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8k") == -1, "'k' promo must be rejected with -1");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8K") == -1, "uppercase 'K' promo must be rejected");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8x") == -1, "arbitrary 5th char must be rejected");
    // Valid promotion chars keep their mapping (case-insensitive).
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8q") == 52 * 73 + 0,
               "queen promo maps to plane 0 (index 3796 from e7)");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8Q") == 52 * 73 + 0,
               "uppercase 'Q' promo is accepted case-insensitively");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8n") == 52 * 73 + 65,
               "knight underpromotion maps to plane 65");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8b") == 52 * 73 + 68,
               "bishop underpromotion (straight) maps to plane 68");
    TEST_CHECK(zeropawn::move_to_index(game, "e7e8r") == 52 * 73 + 71,
               "rook underpromotion (straight) maps to plane 71");
    std::cout << "[PASS] test_move_to_index_promo_sentinel\n";
}

void test_aggregate_zero_visits_reports_no_action() {
    // Audit 2026-11-28 NB-2: with zero accumulated visits the old aggregate()
    // elected legal_actions[0] with an all-zero distribution (max-scan
    // initialized at -1). It must report the -1 "no action" sentinel instead.
    zeropawn::ChessGame game;
    zeropawn::MCTSConfig config;
    config.seed = 42;
    zeropawn::MCTS mcts(config);

    auto batch_eval = [](const std::vector<float>&, int n)
        -> std::pair<std::vector<float>, std::vector<float>> {
        return {std::vector<float>(static_cast<size_t>(n) * 4672, 1.0f / 4672.0f),
                std::vector<float>(static_cast<size_t>(n), 0.0f)};
    };

    auto res = mcts.search_batched(game, 0, batch_eval, 8);
    TEST_CHECK(res.best_action == -1,
               "zero-visit aggregate must report best_action = -1, not the first legal action");
    float sum = 0.0f;
    for (float v : res.action_visits) sum += v;
    TEST_CHECK(std::abs(sum) < 1e-6f, "visit distribution must stay all-zero on zero simulations");
    std::cout << "[PASS] test_aggregate_zero_visits_reports_no_action\n";
}

// Note (S02-F02): pybind11 bindings contracts (evaluator shapes, dtypes,
// GIL release, arg dispatch) are owned by the Python test suite.
void test_wp_wave2a_cpp_fixes() {
    // S02-F05: Connect4::action_to_string returns "" for out-of-range actions
    {
        zeropawn::Connect4 c4;
        TEST_CHECK(c4.action_to_string(-1) == "", "Connect4 action_to_string(-1) == \"\"");
        TEST_CHECK(c4.action_to_string(c4.num_actions()) == "", "Connect4 action_to_string(7) == \"\"");
        TEST_CHECK(c4.action_to_string(0) == "0", "Connect4 action_to_string(0) == \"0\"");
    }

    // S01-F02: max_depth_reached updated in internal-batched search() and search_batched()
    {
        zeropawn::ChessGame game;
        zeropawn::MCTSConfig cfg;
        cfg.batch_size = 4;
        cfg.add_noise = false;
        cfg.seed = 42;
        zeropawn::MCTS mcts(cfg);
        auto eval_fn = [](const zeropawn::Game& g) -> zeropawn::EvalOut {
            zeropawn::EvalOut out;
            out.policy.assign(g.num_actions(), 1.0f / static_cast<float>(g.num_actions()));
            out.value = 0.0f;
            return out;
        };
        auto res_ib = mcts.search(game, 32, eval_fn);
        TEST_CHECK(res_ib.max_depth_reached >= 1,
                   "internal-batched search() must update max_depth_reached");

        auto raw_eval = [](const std::vector<float>&, int n)
            -> std::pair<std::vector<float>, std::vector<float>> {
            return {std::vector<float>(static_cast<size_t>(n) * 4672, 1.0f / 4672.0f),
                    std::vector<float>(static_cast<size_t>(n), 0.0f)};
        };
        auto res_sb = mcts.search_batched(game, 32, raw_eval, 4);
        TEST_CHECK(res_sb.max_depth_reached >= 1,
                   "search_batched() must update max_depth_reached");
    }

    // S01-F05: terminal-root early returns size action_values to num_actions()
    {
        // Fool's mate position (terminal checkmate)
        zeropawn::ChessGame mate_pos("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
        TEST_CHECK(mate_pos.is_terminal(), "mate_pos must be terminal");
        zeropawn::MCTSConfig cfg;
        zeropawn::MCTS mcts(cfg);
        auto eval_fn = [](const zeropawn::Game& g) -> zeropawn::EvalOut {
            zeropawn::EvalOut out;
            out.policy.assign(g.num_actions(), 1.0f / static_cast<float>(g.num_actions()));
            return out;
        };
        auto res_s = mcts.search(mate_pos, 10, eval_fn);
        TEST_CHECK(static_cast<int>(res_s.action_values.size()) == mate_pos.num_actions(),
                   "search() terminal early return must size action_values");

        auto raw_eval = [](const std::vector<float>&, int n)
            -> std::pair<std::vector<float>, std::vector<float>> {
            return {std::vector<float>(static_cast<size_t>(n) * 4672, 0.0f),
                    std::vector<float>(static_cast<size_t>(n), 0.0f)};
        };
        auto res_sb = mcts.search_batched(mate_pos, 10, raw_eval, 4);
        TEST_CHECK(static_cast<int>(res_sb.action_values.size()) == mate_pos.num_actions(),
                   "search_batched() terminal early return must size action_values");
    }

    // S01-F06: search_batched() rejects re-entrancy
    {
        zeropawn::Connect4 c4;
        zeropawn::MCTSConfig cfg;
        zeropawn::MCTS mcts(cfg);
        bool reentered_threw = false;
        zeropawn::RawBatchEvaluator reentrant_eval;
        reentrant_eval = [&](const std::vector<float>&, int n)
            -> std::pair<std::vector<float>, std::vector<float>> {
            try {
                mcts.search_batched(c4, 1, reentrant_eval, 1);
            } catch (const std::runtime_error&) {
                reentered_threw = true;
            }
            return {std::vector<float>(static_cast<size_t>(n) * c4.num_actions(),
                                       1.0f / static_cast<float>(c4.num_actions())),
                    std::vector<float>(static_cast<size_t>(n), 0.0f)};
        };
        mcts.search_batched(c4, 4, reentrant_eval, 2);
        TEST_CHECK(reentered_threw, "search_batched() must throw on re-entrancy");
    }

    // S02-F02: search_batched() over Connect4 (state_size=126, num_actions=7)
    {
        zeropawn::Connect4 c4;
        zeropawn::MCTSConfig cfg;
        cfg.seed = 7;
        zeropawn::MCTS mcts(cfg);
        auto c4_batch_eval = [&](const std::vector<float>& flat, int n)
            -> std::pair<std::vector<float>, std::vector<float>> {
            TEST_CHECK(static_cast<int>(flat.size()) == n * c4.state_size(),
                       "Connect4 flat batch size must equal n * state_size");
            return {std::vector<float>(static_cast<size_t>(n) * c4.num_actions(),
                                       1.0f / static_cast<float>(c4.num_actions())),
                    std::vector<float>(static_cast<size_t>(n), 0.0f)};
        };
        auto res = mcts.search_batched(c4, 16, c4_batch_eval, 4);
        TEST_CHECK(static_cast<int>(res.action_visits.size()) == c4.num_actions(),
                   "Connect4 search_batched action_visits size == 7");
        TEST_CHECK(res.best_action >= 0 && res.best_action < c4.num_actions(),
                   "Connect4 search_batched best_action in [0, 7)");
    }

    std::cout << "[PASS] test_wp_wave2a_cpp_fixes\n";
}

int main() {
    test_stub();
    test_board_basics();
    test_perft();
    test_perft_depth_limits();
    test_terminal();
    test_encoder();
    test_mcts();
    test_subtree_reuse();
    test_mcts_exception_safety();
    test_mcts_batching();
    test_connect4();
    test_connect4_bounds_and_validation();
    test_search_batched();
    test_apply_action_invalid_raises();
    test_apply_action_illegal_raises();
    test_abort_fn_stops_search();
    test_mcts_config_validation();
    test_chess_rules_remediation();
    test_zc052();
    test_wp_m01_cpp_rules();
    test_wp_l01_remediation();
    test_move_to_index_promo_sentinel();
    test_aggregate_zero_visits_reports_no_action();
    test_zc089_config_rejects_nonfinite();
    test_zc141_history_aliasing_rejected();
    test_zc053_cache_eviction_preserves_priors();
    test_zc054_no_unscored_descents();
    test_zc140_gather_exception_reverts_virtual_loss();
    test_zc199_batched_serial_divergence_documented();
    test_zc042_castling_right_dropped_for_displaced_rook();
    test_zc043_offboard_uci_rejected();
    test_zc044_dirichlet_reapplied_when_subtree_becomes_root();
    test_zc045_max_nodes_cap_preserves_result();
    test_wp_wave2a_cpp_fixes();
    std::cout << "\nAll C++ tests passed successfully.\n";
    return 0;
}
