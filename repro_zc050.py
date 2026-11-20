import zeropawn_cpp
import pytest

def test_zc050():
    engine = zeropawn_cpp.MCTS()
    game = zeropawn_cpp.ChessGame()

    def eval_fn(g):
        # Nested search attempt
        try:
            print("Attempting nested search...")
            engine.search(game, 1, lambda g2: ([0.0] * g2.num_actions(), 0.0))
            print("Nested search succeeded (Should NOT happen)")
        except Exception as e:
            print(f"Nested search raised {type(e).__name__}: {e}")
        return ([0.0] * g.num_actions(), 0.0)

    try:
        print("Starting outer search...")
        engine.search(game, 1, eval_fn)
        print("Outer search succeeded (Should NOT happen)")
    except Exception as e:
        print(f"Outer search raised {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_zc050()
