# Diary

Newest last. Write the prediction before the run. Copy this form:

```
## <date> <picker name>
Idea: ...
Prediction (before running): ...        Drop if: ...
Result: tokens per round ..., acceptance ..., gain ... (95% ... to ...), over champion ... (95% ... to ...)
Kept or dropped, and why: ...           Spent: $0
```

Experiments since fresh prompts: **5** (stop at 15).

## 2026-12-09 Five free ideas, before the loop
No prediction was written for these; they were a first look.
1. **Choose from 32 options, or add the word table's and the chat's own suggestions** (`judge_32`, `judge_more`). Dropped: under half
   a point. The extra options hold 58% of the tokens missing from the top 16, but the judge rarely picks them.
2. **Look at neighbouring slots** (`judge_look`). Kept: +1.03% over `judge_chat` (+0.54 to +1.55), three seeds.
3. **A longer look ahead** (`judge_ahead`). Dropped: no better than `judge_look`.
4. **A wider network** (`judge_wide`, `judge_look_wide`). Dropped: +0.03 points on top of `judge_look` and tree size.
5. **Let the tree size vary** (`--rows 64 --stop`). Kept: with `judge_look` +1.49% over `judge_chat` (+0.82 to +2.18); with
   `squeezed_1b` +1.38% over itself at 24 rows (+0.77 to +2.04).
   Neighbouring slots did not help `squeezed_1b`, which already knows more.
