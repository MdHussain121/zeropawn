import zeropawn_cpp
import pytest

def test_zc051():
    engine = zeropawn_cpp.MCTS()
    game = zeropawn_cpp.ChessGame()
    # ZC-051: Should raise exception for <= 0 simulations
    try:
        engine.search(game, 0, lambda g: ([0.0] * g.num_actions(), 0.0))
        print("ZC-051 NOT REPRODUCED: search(0) did not raise Exception")
    except Exception as e:
        print(f"ZC-051 REPRODUCED: search(0) raised {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_zc051()
