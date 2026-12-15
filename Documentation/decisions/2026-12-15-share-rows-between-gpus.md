# Share each step's rows evenly between the GPUs

- **Date:** 2026-12-15
- **Decided by:** the user
- **Where it is written:** training/row_order.py; `batch.balance_rows_across_gpus` in configs/training/unified.yaml

## The decision

On several GPUs a training step ends when the slowest GPU is done, and the others wait. Each step's rows are
now divided so that long rows go with short ones. The rows of a step stay the ones the random shuffle gave it;
only which GPU reads which row changes, and the loss is averaged over the whole step's answer tokens, so what
the model learns from does not change.

Calculated on the lean plan's 81,061 rows (three passes), 4 GPUs, 8 rows a step: steps 17.3% longer than
evenly shared ones without it, 5.6% with it, so about 10% less time a step. On 2 GPUs 6.8% and 1.4%. Nothing
to gain on one GPU. A row's time is taken as its tokens; no GPU has measured it yet.

It ships off. It is turned on after `--benchmark-steps` shows the gain on the 4-GPU pod
(POD_SESSION_CYCLE3_COMMANDS.md, section 3).

## Options refused

- **ms-swift's `group_by_length`:** it puts rows of similar length in one step, which changes the random mix
  the model learns from, and it encodes every row before step 1.
- **Choosing each step's rows by length ourselves:** less waiting still, with the same change to the mix.

## What would reopen it

The benchmark showing no gain, or an ms-swift version that deals rows to the GPUs another way. The run checks
that before it starts and refuses (checked with 3.12.6).
