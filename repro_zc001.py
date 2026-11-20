import os
import ctypes
ctypes.windll.kernel32.SetDllDirectoryW('c:\\Users\\moham\\Music\\chess\\chess-rl\\build\\cpp')

from zeropawn_cpp import ChessGame

def reproduce_zc001():
    # Setup: White rook a1 moved to b1, but queenside castling rights remain.
    # The FEN: rnbqkbnr/pppppppp/8/8/8/1R6/PPPPPPPP/2K1QBNR w Kkq - 0 1
    # Maybe queenside castling right is 'Q'. Let's check castling rights.
    # The king is at e1.
    
    fen = "rnbqkbnr/pppppppp/8/8/8/1R6/PPPPPPPP/2K1QBNR w Kkq - 0 1"
    game = ChessGame(fen)
    
    print("Attempting to reproduce ZC-001...")
    
    # FEN: '4k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1'
    # R at a1, K at e1, Q castling rights.
    # The issue says "White has moved their a1-rook to b1".
    
    fen = "4k2r/8/8/8/8/8/8/1R2K3 w Q - 0 1"
    game = ChessGame(fen)
    
    print("Attempting to reproduce ZC-001...")
    
    # FEN: '4k2r/8/8/8/8/8/8/1R2K3 w Q - 0 1'
    # R at b1, K at e1, Q castling rights.
    fen = "4k2r/8/8/8/8/8/8/1R2K3 w Q - 0 1"
    game = ChessGame(fen)
    
    print("Attempting to reproduce ZC-001...")
    
    # Try all actions.
    # The game has `string_to_action`?
    
    try:
        action = game.string_to_action("e1c1")
        print(f"Found e1c1 at index {action}")
        game.apply_action(action)
        print("Applied successfully")
    except Exception as e:
        print(f"Exception: {e}")
    
    print("Done")

if __name__ == "__main__":
    reproduce_zc001()
