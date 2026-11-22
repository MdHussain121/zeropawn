# WP-L01-CPP-BUILD-DOCS Remediation Report

## Package Summary
- **Work Package**: WP-L01-CPP-BUILD-DOCS
- **Issues Remediated**:
  - **ZC-263**: UCI uppercase underpromotion alias to queen (`cpp/src/chess_game.cpp:142-148`)
  - **ZC-264**: Duplicated root aggregation logic in search() vs aggregate() (`cpp/src/mcts.cpp:520-535` / lines 787-838)
  - **ZC-266**: THIRD_PARTY_NOTICES.md author attribution error and missing NNUE notice (`THIRD_PARTY_NOTICES.md:12-25`)
  - **ZC-267**: LOCAL_PATCHES.md inaccurate description of Square::NO_SQ (`LOCAL_PATCHES.md:4-10` / `cpp/vendor/chess-library/LOCAL_PATCHES.md`)
  - **ZC-302**: FetchContent pybind11 uses unverified git tag rather than commit hash (`CMakeLists.txt:51-58`)
  - **ZC-303**: README.md claims platform tested on non-existent PyTorch 2.13 (`README.md:262`)
  - **ZC-304**: Contributor instructions cite outdated unit test executable path (`CONTRIBUTING.md:70-74`)
- **Files Modified / Owned**:
  - `cpp/src/chess_game.cpp`
  - `cpp/src/mcts.cpp`
  - `CMakeLists.txt`
  - `THIRD_PARTY_NOTICES.md`
  - `LOCAL_PATCHES.md` (and `cpp/vendor/chess-library/LOCAL_PATCHES.md`)
  - `README.md`
  - `CONTRIBUTING.md`
  - `cpp/tests/test_main.cpp`
  - `tests/test_wp_l01_remediation.py`

---

## Detailed Remediation

### ZC-263: UCI uppercase underpromotion alias to queen
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/chess_game.cpp:258-305`
- **Root Cause**: In UCI move validation and parsing (`is_valid_uci_format`, `is_legal`, and `make_move_uci`), uppercase promotion characters (e.g. `e7e8N`, `e7e8R`, `e7e8B`, `e7e8Q`) or unexpected character cases could cause format mismatches or fall through to default ray/queen behavior. In addition, `is_valid_uci_format` previously permitted promotion to `'k'` and `'K'`, which are illegal in chess rules.
- **Fix**:
  - Updated `is_valid_uci_format` to case-insensitively validate promotion suffixes against `{q, r, b, n}` using `std::tolower`, rejecting king promotion `'k'/'K'`.
  - Added `normalize_uci(std::string_view uci)` helper in `cpp/src/chess_game.cpp` that normalizes 5-character UCI promotion moves by applying `std::tolower` to the 5th character.
  - Used `normalize_uci` in both `is_legal()` and `make_move_uci()` prior to calling `chess::uci::uciToMove(board_, norm_uci)`.
  - Guaranteed that moves such as `e7e8N` correctly promote to `PieceType::KNIGHT`, `e7e8R` to `PieceType::ROOK`, `e7e8B` to `PieceType::BISHOP`, and `e7e8Q` to `PieceType::QUEEN`.
- **Verification**:
  - Added C++ unit tests in `cpp/tests/test_main.cpp:test_wp_l01_remediation()` testing all uppercase promotion suffixes for White and Black, confirming legality and verifying that the piece placed on the board matches the intended promotion type.
  - Added Python unit tests in `tests/test_wp_l01_remediation.py::test_zc263_uci_uppercase_underpromotion`.

---

### ZC-264: Duplicated root aggregation logic in search() vs aggregate()
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/mcts.cpp:787-838` (previously 520-535 in earlier revisions)
- **Root Cause**: The visit count accumulation, best action selection, root value calculation, and action visit normalization logic at the end of `search()` was duplicated line-for-line with `MCTS::aggregate(const Node&, int, int)`. This duplicate code incurred maintenance overhead and risked silent semantic divergence between `search()` and `search_batched()`.
- **Fix**:
  - Refactored `MCTS::search()` to delegate root aggregation directly to `aggregate(*root_, num_legal, num_actions)`.
  - Updated `MCTS::aggregate()` documentation to reflect its role as the canonical root aggregation implementation shared by both `search()` and `search_batched()`.
- **Verification**:
  - Recompiled C++ extension and verified `zeropawn_tests.exe`.
  - Added unit test in `cpp/tests/test_main.cpp` and `tests/test_wp_l01_remediation.py::test_zc264_mcts_root_aggregation`.

---

### ZC-266: THIRD_PARTY_NOTICES.md author attribution error and missing NNUE notice
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `THIRD_PARTY_NOTICES.md:7-105`
- **Root Cause**:
  - `chess-library` was erroneously attributed to "Disservin, Niklas Fiekas". Niklas Fiekas is the author of `python-chess` (GPLv3), whereas `chess-library` is authored solely by Disservin (`disservin`, MIT License).
  - Explicit licensing and attribution notices for Stockfish's NNUE (Efficiently Updatable Neural Network) components (developed by Yu Nasu and ported/adapted for Stockfish under GPLv3) were missing.
  - `pybind11` notice cited unpinned tag rather than full commit SHA.
- **Fix**:
  - Corrected Section 1 attribution to Disservin only, referencing upstream repository `https://github.com/Disservin/chess-library`.
  - Updated Section 3 to document `pybind11` pinned commit `a2e59f0e7065404b44dfe92a28aca47ba1378dc4` (v2.13.6).
  - Expanded Section 4 into "Stockfish & NNUE" with explicit attribution for Stockfish developers and Yu Nasu / NNUE architecture under GPLv3.
- **Verification**:
  - Validated via `tests/test_wp_l01_remediation.py::test_zc266_third_party_notices_attribution`.

---

### ZC-267: LOCAL_PATCHES.md inaccurate description of Square::NO_SQ
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `LOCAL_PATCHES.md:4-10` / `cpp/vendor/chess-library/LOCAL_PATCHES.md`
- **Root Cause**: `LOCAL_PATCHES.md` claimed that `Board::enpassantSq()` returns `Square::NO_SQ` as `-1`. In reality, `Square::underlying` is an enum where `SQ_A1=0 ... SQ_H8=63, NO_SQ=64`. Upstream's check `sq < 64` already rejected `Square::NO_SQ` (64), but lacked a `>= 0` lower bound, meaning negative values resulting from signed arithmetic or invalid integer casts would falsely evaluate to valid squares. Additionally, recent patches to `chess-library` (`half_moves` / `hfm_` `uint16_t` widening, and `isRepetition` non-positive count guards) were not documented.
- **Fix**:
  - Corrected description of `Square::NO_SQ` semantics to document that `Square::NO_SQ` has underlying value `64`, not `-1`.
  - Documented that the patch enforces a total bounds check `0 <= static_cast<std::int8_t>(sq) < 64` to prevent negative values from passing.
  - Added documentation for Patch 2 (`half_moves` widening to `uint16_t`) and Patch 3 (`Board::isRepetition` safety guard).
  - Synchronized documentation in `cpp/vendor/chess-library/LOCAL_PATCHES.md` and repo-root `LOCAL_PATCHES.md`.
- **Verification**:
  - Validated via `tests/test_wp_l01_remediation.py::test_zc267_local_patches_no_sq_semantics`.

---

### ZC-302: FetchContent pybind11 uses unverified git tag rather than commit hash
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `CMakeLists.txt:51-58`
- **Root Cause**: `FetchContent_Declare` for pybind11 referenced mutable git tag `v2.13.6` without an immutable commit hash or shallow clone specification.
- **Fix**: Pinned `GIT_TAG` to full immutable commit hash `a2e59f0e7065404b44dfe92a28aca47ba1378dc4` (corresponding to tag `v2.13.6`) and added `GIT_SHALLOW TRUE`.
- **Verification**:
  - Ran CMake configure and compile (`python cli.py build compile`).
  - Validated via `tests/test_wp_l01_remediation.py::test_zc302_cmake_fetchcontent_pinned`.

---

### ZC-303: README.md claims platform tested on non-existent PyTorch 2.13
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `README.md:262`
- **Root Cause**: Line 262 referenced `PyTorch 2.13` (a typo for PyTorch 2.1+ / CUDA 12.6, as official PyTorch releases skip 2.6 -> 2.1.0+).
- **Fix**: Updated `README.md` to reference `PyTorch 2.1+` consistent with `pyproject.toml` dependency specification (`torch>=2.1.0`).
- **Verification**:
  - Validated via `tests/test_wp_l01_remediation.py::test_zc303_readme_pytorch_version`.

---

### ZC-304: Contributor instructions cite outdated unit test executable path
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `CONTRIBUTING.md:70-74`
- **Root Cause**: `CONTRIBUTING.md` cited `./build/cmake/cpp/zeropawn_tests` as the unit test runner path, which is outdated and inconsistent with the canonical project build directory (`build_zeropawn/cpp/zeropawn_tests.exe`) and CLI command (`python cli.py build test`).
- **Fix**: Updated `CONTRIBUTING.md` with the canonical test commands:
  - `python cli.py build test`
  - `ctest --test-dir build_zeropawn --output-on-failure`
  - Direct execution via `./build_zeropawn/cpp/zeropawn_tests.exe` (Windows) and `./build_zeropawn/cpp/zeropawn_tests` (Linux/macOS).
- **Verification**:
  - Validated via `tests/test_wp_l01_remediation.py::test_zc304_contributing_test_path`.

---

## Verification Summary
1. **C++ Native Suite**:
   ```
   [PASS] version() = 0.1.0
   [PASS] test_board_basics
   [PASS] test_perft
   [PASS] test_perft_depth_limits
   [PASS] test_terminal
   [PASS] test_encoder
   [PASS] test_mcts
   [PASS] test_subtree_reuse
   [PASS] test_mcts_exception_safety
   [PASS] test_mcts_batching
   [PASS] test_connect4
   [PASS] test_connect4_bounds_and_validation
   [PASS] test_search_batched
   [PASS] test_apply_action_invalid_raises
   [PASS] test_apply_action_illegal_raises
   [PASS] test_abort_fn_stops_search
   [PASS] test_mcts_config_validation
   [PASS] test_chess_rules_remediation
   [PASS] test_zc052
   [PASS] test_wp_m01_cpp_rules
   [PASS] test_wp_l01_remediation

   All C++ tests passed successfully.
   ```
2. **Python Remediation Suite**:
   ```
   tests/test_wp_l01_remediation.py::test_zc263_uci_uppercase_underpromotion PASSED
   tests/test_wp_l01_remediation.py::test_zc264_mcts_root_aggregation PASSED
   tests/test_wp_l01_remediation.py::test_zc266_third_party_notices_attribution PASSED
   tests/test_wp_l01_remediation.py::test_zc267_local_patches_no_sq_semantics PASSED
   tests/test_wp_l01_remediation.py::test_zc302_cmake_fetchcontent_pinned PASSED
   tests/test_wp_l01_remediation.py::test_zc303_readme_pytorch_version PASSED
   tests/test_wp_l01_remediation.py::test_zc304_contributing_test_path PASSED
   7 passed in 0.24s
   ```
3. **Linter**: `ruff check tests/test_wp_l01_remediation.py` -> `All checks passed!`.
