# Brief for WP-M14-TESTS

## ZC-248
- **Title**: Parity tests skip silently on every checkout due to uncommitted scratch files
- **Location**: ``tests/test_subtree_reuse.py:38-41``
- **Subsystem**: TESTS
- **Details & Fix**: Parity tests skip silently on every checkout due to uncommitted scratch files. *Fix*: Check in hermetic JSON test fixtures.

## ZC-249
- **Title**: Reference MCTS lacks transposition caching, causing parity divergence
- **Location**: ``tests/reference/ref_mcts.py:202-337``
- **Subsystem**: TESTS
- **Details & Fix**: Reference MCTS lacks transposition caching, causing parity divergence. *Fix*: Add an LRU evaluation cache to reference search.

## ZC-250
- **Title**: Test asserts Python dict built-in get() on local literal without parser
- **Location**: ``tests/test_performance_hardware_remediation.py:123-154``
- **Subsystem**: TESTS
- **Details & Fix**: Test asserts Python dict built-in get() on local literal without parser. *Fix*: Invoke target script parser on JSON payloads.

## ZC-251
- **Title**: Tautological assertion `name in stray or not exists()` can never fail
- **Location**: ``tests/test_repository_test_layout.py:46-59``
- **Subsystem**: TESTS
- **Details & Fix**: Tautological assertion `name in stray or not exists()` can never fail. *Fix*: Assert `_root_level_tests() == list(KNOWN_ROOT_TESTS)`.
