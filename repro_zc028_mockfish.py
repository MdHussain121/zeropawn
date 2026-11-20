
import sys
import time

# Simulate Stockfish-like UCI communication for a bit
def main():
    try:
        for line in sys.stdin:
            line = line.strip()
            if line == "uci":
                print("id name Mockfish")
                print("uciok")
            elif line == "isready":
                print("readyok")
            elif line == "ucinewgame":
                pass
            elif line.startswith("position"):
                pass
            elif line.startswith("go"):
                # Simulate a crash after a few moves
                sys.exit(1)
            elif line == "quit":
                break
            sys.stdout.flush()
    except Exception:
        sys.exit(1)

if __name__ == "__main__":
    main()
