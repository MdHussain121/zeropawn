# Brief for WP-L01-CPP-BUILD-DOCS

## ZC-263
- **Title**: UCI uppercase underpromotion alias to queen (e7e8N parsed as queen)
- **Location**: `cpp/src/chess_game.cpp:142-148`
- **Subsystem**: RULES (RULES-04)
- **Issue Description**: In apply_action_uci / move parsing, uppercase promotion suffixes (e.g. e7e8N or e7e8R) or casing mismatch could fall through or alias incorrectly.
- **Actionable Fix**: Ensure underpromotion characters (q, r, b, n) are parsed case-insensitively (using std::tolower) so that e7e8N correctly parses as knight promotion, e7e8R as rook, e7e8B as bishop, and e7e8Q as queen.

## ZC-264
- **Title**: Duplicated root aggregation logic in search() vs aggregate()
- **Location**: `cpp/src/mcts.cpp:520-535`
- **Subsystem**: MCTS (MCTS-04)
- **Issue Description**: Root visit count and policy aggregation logic is duplicated between search() and aggregate() in cpp/src/mcts.cpp.
- **Actionable Fix**: Refactor root aggregation to eliminate duplicate code or ensure search() delegates cleanly to aggregate() without divergent visit/Q-value calculations.

## ZC-266
- **Title**: THIRD_PARTY_NOTICES.md author attribution error and missing NNUE notice
- **Location**: `THIRD_PARTY_NOTICES.md:12-25`
- **Subsystem**: VEND (VEND-04)
- **Issue Description**: Author attribution for third-party dependencies in THIRD_PARTY_NOTICES.md has inaccuracies and is missing explicit attribution for Stockfish / NNUE components.
- **Actionable Fix**: Update THIRD_PARTY_NOTICES.md to accurately attribute chess-library and include notices for Stockfish/NNUE licensing.

## ZC-267
- **Title**: LOCAL_PATCHES.md inaccurate description of Square::NO_SQ
- **Location**: `LOCAL_PATCHES.md:4-10`
- **Subsystem**: VEND (VEND-05)
- **Issue Description**: LOCAL_PATCHES.md contains an inaccurate description regarding Square::NO_SQ representation or semantics.
- **Actionable Fix**: Correct the description in LOCAL_PATCHES.md to accurately document Square::NO_SQ and the exact modifications made to chess-library.

## ZC-302
- **Title**: FetchContent pybind11 uses unverified git tag rather than commit hash
- **Location**: `CMakeLists.txt:51-58`
- **Subsystem**: DOCS (DOCS-10)
- **Issue Description**: CMakeLists.txt uses GIT_TAG v2.13.6 without pinning a specific immutable git commit hash for pybind11 FetchContent.
- **Actionable Fix**: Pin GIT_TAG to an immutable full git commit hash (e.g. GIT_TAG v2.13.6 or full SHA) or add GIT_SHALLOW TRUE with comment.

## ZC-303
- **Title**: README.md claims platform tested on non-existent PyTorch 2.13
- **Location**: `README.md:262`
- **Subsystem**: DOCS (DOCS-11)
- **Issue Description**: README.md references PyTorch 2.13, which is a typo or non-existent version (actual version is PyTorch 2.5 or 2.6 / 2.1.2).
- **Actionable Fix**: Update README.md to reference the correct supported PyTorch version (e.g. PyTorch 2.1+ or 2.5+).

## ZC-304
- **Title**: Contributor instructions cite outdated unit test executable path
- **Location**: `CONTRIBUTING.md:70-74`
- **Subsystem**: DOCS (DOCS-12)
- **Issue Description**: CONTRIBUTING.md references an outdated path for the C++ unit test binary (e.g. build/tests instead of build_zeropawn/cpp/zeropawn_tests.exe or ctest).
- **Actionable Fix**: Update CONTRIBUTING.md with the canonical C++ test commands and executable path.
