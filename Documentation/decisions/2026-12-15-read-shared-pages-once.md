# Read each window's pages once, for all its questions

- **Date:** 2026-12-15
- **Decided by:** the user
- **Where it is written:** training/shared_pages.py, training/swift_plugins/fideon_shared_pages.py;
  `batch.share_page_reading` and `batch.windows_per_step` in configs/training/unified.yaml

## The decision

A window is asked up to three questions (decl, arrays, forms), each a training row that starts with the same
rules and pages. The trainer now can read that start once, followed by the questions, none of which sees another.
The prompts, the answers, the corpus and serving do not change.

It uses the flash attention the run already uses: each question is a sequence whose attended side is the pages
plus itself, and it keeps the positions it has when read alone. No attention mask is built.

It shipped off. **2026-12-17: turned on in the config by the user's decision** (all 16 time changes adopted,
2026-12-17-adopt-all-16-time-changes.md). scripts/check_shared_pages.py must still say PASS on the GPU, and the
benchmark show the time, before the full run (POD_SESSION_CYCLE3_COMMANDS.md, section 3); FAIL = set it back
to false.

## What is known

- **Same result, without a GPU:** on a small random Qwen3-VL, every answer token's scores agree to nine digits
  and the gradients to five (tests/test_shared_pages_model.py). ms-swift 3.12.6 itself, three steps on nine rows
  of real prompts, gave the same loss and gradient size both ways to at least six digits.
- **Time, calculated from tokens on the lean plan's 81,061 questions:** 66% of the tokens; 41-45 h on 1 H200
  instead of 62-68, 13-15 h on 4 (one window a GPU each step, so GPUs wait for the longest: 30%).
- **Damaged-text windows gain nothing:** in the noisy mode (10% of the mix) the text is damaged differently for
  each question, so the pages are not the same and each question is read alone, as today. Counted above. One
  damage pattern per window would share them too, but that changes the corpus, so it was not done.
- **Not known until a GPU runs it:** the real kernel's agreement, the speed and the peak memory.

## What does change

A step holds 4 whole windows, about 8 questions on average, instead of 8 questions drawn one by one: questions on the same
pages are learned from in the same step. Validation, selection and the final test read as before.

## Options refused

- **One long question for all three groups:** the model would have to learn another way of answering, and serving
  would have to change with it.
- **An attention mask instead:** flash attention takes none, so it means a slower attention and a mask that grows
  with the square of the length.
- **Windows of similar length in one step:** the GPUs would hardly wait, but the steps are then no longer a
  random mix.

## What would reopen it

The GPU check failing, no time saved, or an ms-swift other than 3.12 changing the template or dataset steps the
plugin builds on.
