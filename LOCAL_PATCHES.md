# Local Patches to the Vendored chess-library

This directory vendors Disservin's chess-library. Despite the "AUTO GENERATED
DO NOT CHANGE MANUALLY" banner in `chess.hpp`, the vendored copy carries
**local functional patches** relative to upstream. This file is the authoritative
record of them (audit findings S1-01, ZC-266, ZC-267).

## Vendored base

- Upstream repository: https://github.com/Disservin/chess-library
- Version: **0.9.4** (the project uses no git tags; identified by the
  "bump to 0.9.4" commit of 2026-03-29)
- Vendored at upstream commit **`61e0a694`** (the last 0.9.4-era commit,
  before the 0.9.5 bump of 2026-10-22).

## Patch 1 — `Square::is_valid()` total bounds check `[0, 64)`

Location: `chess.hpp` lines 417-419, inside `class Square`.

```cpp
// vendored (chess.hpp:417-419)                        // upstream 0.9.4 (61e0a694)
[[nodiscard]] constexpr bool is_valid() const noexcept {
    return static_cast<std::int8_t>(sq) >= 0 &&        return static_cast<std::int8_t>(sq) < 64;
           static_cast<std::int8_t>(sq) < 64;
}
```

The vendored version adds the `>= 0` lower bound; upstream only checked `< 64`.

### Square::NO_SQ Representation and Semantics

In `chess.hpp`, `Square::underlying` is an enum where `SQ_A1 = 0 ... SQ_H8 = 63`,
and `Square::NO_SQ = underlying::NO_SQ = 64`. Thus, `Square::NO_SQ` is explicitly
represented as `64` (the 65th enum value), not `-1`.

Upstream's check `static_cast<std::int8_t>(sq) < 64` already rejected `Square::NO_SQ`
(`64 < 64` evaluates to `false`). However, without a lower bound, any negative
underlying value (e.g. `-1` resulting from invalid square casts, sentinel values,
or coordinate arithmetic underflows) would evaluate as valid under upstream's check
(`-1 < 64` is `true`).

The patch ensures `is_valid()` forms a total bounds check:
`0 <= static_cast<std::int8_t>(sq) < 64`.

## Patch 2 — Halfmove clock counter widening (`uint8_t` -> `uint16_t`)

Location: `chess.hpp` lines 1898, 1901, and 3131, inside `Board::State` and `Board`.

```cpp
// vendored                                             // upstream 0.9.4
std::uint16_t half_moves;                               std::uint8_t half_moves;
std::uint16_t hfm_ = 0;                                 std::uint8_t hfm_ = 0;
```

Widening the halfmove clock counter from `uint8_t` to `uint16_t` prevents 8-bit integer
overflow and wraparound (which would corrupt 50-move rule draw calculations and FEN
counters after 255 consecutive plies without pawn move or capture).

## Patch 3 — Repetition detection safety hardening (`Board::isRepetition`)

Location: `chess.hpp` lines 2510-2525, inside `Board::isRepetition`.

```cpp
// vendored                                             // upstream 0.9.4
if (count <= 0) return false;                           // (no check on non-positive count)
int c = 0;                                              std::uint8_t c = 0;
...
if (c >= count) return true;                            if (c == count) return true;
```

Guards against non-positive repetition arguments, avoids `uint8_t` counter overflow,
and triggers repetition when `c >= count`.

### Consequences for maintenance

- The file's own banner ("THIS FILE IS AUTO GENERATED DO NOT CHANGE
  MANUALLY") is **not literally true** for these hunks: do not blindly
  overwrite `chess.hpp` with a fresh upstream copy. When bumping the vendor
  version, re-apply or re-verify these hunks.
