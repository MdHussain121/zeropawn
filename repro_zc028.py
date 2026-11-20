
from python.eval.match_runner import MatchRunner
from unittest.mock import patch, MagicMock
from pathlib import Path
import sys

class DummyModel:
    def eval(self): pass
    def to(self, device): pass

def test_fix():
    runner = MatchRunner(
        model=DummyModel(),
        stockfish_path=Path("dummy.exe"),
        num_workers=1
    )

    with patch('python.eval.match_runner.MatchWorkerContext') as mock_context_class:
        mock_ctx = MagicMock()
        mock_sf = MagicMock()
        # Simulate crash
        mock_sf.get_move.side_effect = RuntimeError("Stockfish crashed")
        mock_ctx.stockfish = mock_sf
        mock_context_class.return_value = mock_ctx
        
        try:
            result = runner.run_match(num_openings=1)
            print(f"Match result: {result}")
        except RuntimeError as e:
            print(f"Caught expected error: {e}")

if __name__ == "__main__":
    test_fix()
