#include "zeropawn/chess_game.hpp"
#include "zeropawn/encoder.hpp"
#include <iostream>

int main() {
    zeropawn::ChessGame game;
    // a9b1 is invalid because rank 9 is out of bounds
    int idx = zeropawn::move_to_index(game, "a9b1");
    std::cout << "Index for a9b1: " << idx << std::endl;
    return 0;
}
