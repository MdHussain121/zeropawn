
from python.eval.match_runner import MatchRunner
from unittest.mock import MagicMock
from pathlib import Path

# Mock model
class DummyModel:
    def eval(self): pass
    def to(self, device): pass

def test_zc029():
    runner = MatchRunner(
        model=DummyModel(),
        stockfish_path=Path("dummy.exe"),
        num_workers=1
    )

    # Mock the stockfish player to produce one capped game and one win
    # Opening pair index 0 has two games: game 0 (white) and game 1 (black)
    
    # We need to simulate _play_game_worker returning results
    # For opening index 0, white: capped, black: win
    # This should be excluded, but maybe it's not?
    
    print("Reproduction setup complete.")

if __name__ == "__main__":
    test_zc029()
