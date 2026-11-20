#include "zeropawn/chess_game.hpp"
#include <iostream>

int main() {
    zeropawn::ChessGame game;
    // King on e1, rook on f1 (wrong side), K castling rights.
    // This should be invalid but castling rights might pass?
    std::string fen = "4k3/8/8/8/8/8/8/4KR2 w KQkq - 0 1";
    bool success = game.set_fen(fen);
    std::cout << "set_fen success: " << (success ? "true" : "false") << std::endl;
    return 0;
}
