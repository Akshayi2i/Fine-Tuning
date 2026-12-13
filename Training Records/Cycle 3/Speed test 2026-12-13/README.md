# Training speed test, 13 Dec 2026

## What was tested and why

We measured how fast one training step runs under several speed settings, to cut the cost of the cycle-3 full run. None of these settings changes what the model learns; they change only how fast it trains.

- **Machine:** dedicated VM, 1 × NVIDIA H200 NVL (143,771 MiB, driver 580.196.07). See `gpu.txt`.
- **Code:** commit `8adbf60` (`commit.txt`), with only the setting under test changed in `configs/training/unified.yaml`. The config was restored after each part.
- **Data:** corpus v0.5 (the smoke corpus), tenant `vmsmoke3`.
- **Method:** `python -m training.train --benchmark-steps 30`, 30 real training steps per run.
- **Keep rule** (from the config): keep a setting only if the median step time falls by more than the previous kept run's spread (p90 − median), and peak memory stays under 90% of the card.

## Results

Step times come from each run's own step log (`runs/<run>/logging.jsonl`). The first step includes start-up and is excluded.

| Run | Settings | Median s/step | p90 | Spread | Peak memory | Verdict |
|---|---|---|---|---|---|---|
| r1 | baseline | 27.73 | 31.27 | 3.54 | 52.25 GiB | reference |
| r2 | vision checkpointing off | 24.48 | 28.03 | 3.55 | 50.49 GiB | 3.25 s faster; under the 3.54 s bar on its own |
| r3 | batch 2 | — | — | — | — | refused at start (see Problems) |
| r4 | 4 loader workers | 23.35 | 26.47 | 3.11 | 52.25 GiB | **kept**: 4.38 s faster |
| r5 | 8 loader workers | 23.37 | 26.51 | 3.14 | 52.25 GiB | no gain over 4 |
| r6 | 4 workers + vision checkpointing off | **20.28** | 23.14 | 2.86 | 50.49 GiB | 3.07 s faster than r4; just under r4's 3.11 s bar |
| r7 | 4 workers + batch 2 (accumulation 4) | 22.95 | 25.99 | 3.04 | 65.49 GiB | 0.40 s faster than r4; not worth 13 GiB more |

Full numbers: `per_run_summary.csv` (one row per run) and `per_step_seconds.csv` (every step of every run).

**In short:**
- 4 loader workers is a clear win: 16% faster than baseline.
- Turning vision checkpointing off as well reaches 20.28 s per step, 27% faster than baseline. It misses the keep rule by 0.04 s, so a second measurement would settle it.
- 8 workers and batch 2 bring nothing worth having.

## What it means for the full run, on 1 H200

The step count is the smoke study's estimate of 32,700–48,700 steps. It assumes 0.73–1.09 training rows per page, which has not been measured yet; the corpus build will measure it.

| Settings | Low | High |
|---|---|---|
| 4 workers (23.35 s) | 32,700 × 23.35 s = 212 h | 48,700 × 23.35 s = 316 h |
| 4 workers + vision off (20.28 s) | 184 h | 274 h |

The full run will be on 4 × H200, and that time is **not measured**: these settings were never run on 4 GPUs. A 30-step benchmark on the 4-GPU machine (about 15 minutes) will measure it.

## Problems found during the test

1. **The timing tool timed no steps.** This ms-swift version logs `train_speed(s/it)`, but the code read only `train_speed(iter/s)`. So `benchmark.json` shows `timed_steps: 0`, `p90: null`, and its "median" is the whole run's time divided by 30. The code is fixed in `training/train.py` `step_timings`, with a test; this fix is not yet on the VM. The table above was computed from the step logs instead.
2. **The test script stopped on that empty p90.** Run 2 was undone instead of being compared. Part 2 (`vm_bench2.sh`) then ran the stacked runs r6 and r7.
3. **Batch 2 was refused.** The config check requires per-device batch × accumulation × GPUs to equal the effective batch of 8, so accumulation must be set to 4 by hand (`runs/r3-batch2/console_tail.log`). The config comment and the tool's suggestion are corrected.

## Files

| File | Contents |
|---|---|
| `vm_bench.sh`, `vm_bench2.sh` | the scripts that ran the test |
| `driver_part1.log`, `driver_part2.log` | their output |
| `runs/<run>/benchmark.json` | what the benchmark tool wrote; its step times are the faulty ones (Problem 1) |
| `runs/<run>/logging.jsonl` | ms-swift's per-step log: the source of the tables above |
| `runs/<run>/console_tail.log` | the last 40 lines of each run's console |
