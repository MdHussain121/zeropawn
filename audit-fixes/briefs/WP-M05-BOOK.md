# Brief for WP-M05-BOOK

## ZC-191
- **Title**: `data build-openings` crashes on move-less EPD
- **Location**: ``scripts/build_book.py:65-74``
- **Subsystem**: BOOK
- **Details & Fix**: `data build-openings` crashes on move-less EPD records. *Fix*: Skip records with empty move lists gracefully.

## ZC-192
- **Title**: `_select_move` prefers un-evaluated moves over evaluated negative moves
- **Location**: ``python/data/opening_book.py:195-208``
- **Subsystem**: BOOK
- **Details & Fix**: `_select_move` prefers un-evaluated moves over evaluated negative moves. *Fix*: Assign un-evaluated moves a neutral prior.

## ZC-193
- **Title**: `build_book.py` prefers short dead-ends over long mainlines
- **Location**: ``scripts/build_book.py:130-142``
- **Subsystem**: BOOK
- **Details & Fix**: `build_book.py` prefers short dead-ends over long mainlines. *Fix*: Weight book branch selection by game frequency and mainline depth.

## ZC-194
- **Title**: Data mixing drops 30% of opening batches
- **Location**: ``python/train/train_opening_policy.py:310-322``
- **Subsystem**: BOOK
- **Details & Fix**: Data mixing drops 30% of opening batches on uneven loader lengths. *Fix*: Use cycle iterators on secondary data sources.

## ZC-210
- **Title**: Opening trainer blocks resuming from its own best checkpoint in same dir
- **Location**: ``python/train/train_opening_policy.py:570-582``
- **Subsystem**: AUX
- **Details & Fix**: Opening trainer blocks resuming from its own best checkpoint in same dir. *Fix*: Allow overwriting or checkpointing in active directory.

## ZC-212
- **Title**: `clip_grad_norm_` non-finite return not checked before `optimizer.step()`
- **Location**: ``python/train/train_opening_policy.py:640-652``
- **Subsystem**: AUX
- **Details & Fix**: `clip_grad_norm_` non-finite return not checked before `optimizer.step()`. *Fix*: Skip optimizer step if norm is non-finite.

## ZC-244
- **Title**: Secondary and primary loaders share loader_generator, perturbing draws
- **Location**: ``python/train/train_opening_policy.py:450-454``
- **Subsystem**: DET
- **Details & Fix**: Secondary and primary loaders share loader_generator, perturbing draws. *Fix*: Instantiate independent generators with deterministic offsets.
