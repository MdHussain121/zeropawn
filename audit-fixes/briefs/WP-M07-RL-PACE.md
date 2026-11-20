# Brief for WP-M07-RL-PACE

## ZC-201
- **Title**: Policy loss normalized by $1/N_{\text{full}}$ causing stochastic gradient scaling
- **Location**: ``python/train/train_rl.py:680-692``
- **Subsystem**: RL
- **Details & Fix**: Policy loss normalized by $1/N_{\text{full}}$ causing stochastic gradient scaling. *Fix*: Normalize loss by batch size $B$.

## ZC-202
- **Title**: Non-finite loss skip resets consecutive failure counter, causing spin
- **Location**: ``python/train/train_rl.py:730-742``
- **Subsystem**: RL
- **Details & Fix**: Non-finite loss skip resets consecutive failure counter, causing infinite spin. *Fix*: Preserve failure counter across non-finite skips.

## ZC-204
- **Title**: Baseline eval detection in CSV checks hardcoded 100 games
- **Location**: ``scripts/run_phase4_rl.py:880-892``
- **Subsystem**: PACE
- **Details & Fix**: Baseline eval detection in CSV checks hardcoded 100 games. *Fix*: Parse game count dynamically from match summary JSON.

## ZC-205
- **Title**: 0.0% GPU utilization resets stall counter
- **Location**: ``scripts/run_phase4_rl.py:930-940``
- **Subsystem**: PACE
- **Details & Fix**: 0.0% GPU utilization resets stall counter. *Fix*: Advance stall counter on zero GPU activity.

## ZC-208
- **Title**: `RLTrainer.save_checkpoint` omits `parent_checkpoint` identity
- **Location**: ``python/train/train_rl.py:840-852``
- **Subsystem**: CKPT
- **Details & Fix**: `RLTrainer.save_checkpoint` omits `parent_checkpoint` identity on warm start. *Fix*: Record parent checkpoint SHA in metadata.
