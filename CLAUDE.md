# CLAUDE.md — specDecoding

Rewritten 2026-11-30. The previous version (July-August, Medusa on Vicuna-7B) is kept
unchanged at `docs/history/CLAUDE_2026-08-16.md`. Open it only for history; its numbers
are superseded.

**To do research here, run the loop: `/cycle`** (or read [lab/PROTOCOL.md](lab/PROTOCOL.md)).

**For what has been tried and found, read [lab/LOG_1_current.md](lab/LOG_1_current.md)** (index of everything: [lab/LOG.md](lab/LOG.md)).
**For every idea in one table** (whose it was, the result, open or resolved, the cost), **read the top of [lab/LOG.md](lab/LOG.md).**

**For the short list of what is worth doing next, read [lab/PROMISING.md](lab/PROMISING.md).**

**Read [CLAIMS.md](CLAIMS.md) before quoting or extending any number.** It lists what is
currently believed, the evidence file for each claim, the open questions, the negative
results and the superseded numbers.

---

## 1. What this is

The owner is an undergraduate researcher in Stanford's Raina lab, working on **Sphinx**:
a 2 mm² TSMC 7nm edge LLM accelerator with a 64x64 systolic Matrix Unit, a 128-wide
Matrix-Vector Unit (MVU) and a 2 MB scratchpad. Hardware facts and which of them are
assumptions: `docs/sphinx_hardware_parameters.md`. Mentors: Jeffrey (author of the
Voyager compiler) and Priyanka.

The repo studies how **quantization** and **speculative decoding** interact on
accelerators like Sphinx. It joins acceptance measured on real models with cost estimates
from the Voyager compiler. It is a research repo, not a product.

## 2. Goal (decided by the owner, 2026-11-30)

Develop a **new method** that makes speculative decoding work better together with
quantization on these accelerators, by changing what is quantized, how speculation is
done, or both.

| Decision | Choice |
|---|---|
| Hardware scope | Sphinx-like systolic accelerators are primary. Array size, weight-port width and DRAM bandwidth vary across the family. A measured GPU speedup is a secondary objective. |
| Paper shape | A new method. The 64-weights-per-cycle rule is the motivation, not the whole contribution. |
| Training | Small training is fine (drafter heads, selectors, calibration; about $100-200 of Modal). No full drafter training or fine-tuning of the 8B target. |
| Exactness | A lossless headline number, plus a separately labeled lossy curve backed by a quality score. |
| Quality recovery | Explore aggressive target approximations and small corrections with the target frozen. Compare quality and time to a completed answer against the original target on held-out tasks. |

**The three research threads (owner, 2026-11-30).** Tree rows are cheap on this hardware,
yet extra rows buy few extra tokens. So:

1. **Row price.** Why does verification cost more per row even when the tree fits in the
   64-row array? Answered from saved reports (CLAIMS.md A10): the attention softmax is the
   largest part of the row price. A modest lever, and why it follows bandwidth is a
   question for Jeffrey (card H07).
2. **Make 64 rows pay.** Tokens per round taper well before 64 rows (CLAIMS.md A11).
   Owner's idea: raise acceptance, possibly with a new typical-acceptance rule. First
   results (CLAIMS.md A12): under an oracle selector DFlash + DDTree would gain +34% to
   +71% tokens, and a small previous-token scorer recovered only +3 to +4%. But published
   trees that condition on the path report double-digit gains over DDTree on GPUs
   (CLAIMS.md A12 and D), so this lever is open: card H06. EAGLE-3's oracle ceiling is
   +6 to +13%. Typical acceptance is a +12 to +26% level shift at any tree size, and is lossy.
3. **Cheaper target verification.** Test whether removing expensive target work and
   repairing the resulting errors improves completion latency at comparable quality.
   Sparse verifiers, skipped target layers, and periodic full checks supply direct
   baselines. [November literature update](deliverables/dse_framing_20261027/related_work_index_2026-10-29.md#november-30-2026-update)
   First pilots (CLAIMS.md A13-A15): removing layers or FFNs lost the text; no variant met
   +20% at kept quality. Open cards: H04, H05.

## 3. Where things stand (details and sources in CLAIMS.md)

- Model: Llama-3.1-8B-Instruct. Methods compared: chain SD, EAGLE-3 trees, DFlash + DDTree.
- **The organizing idea is balance.** The array loads 64 weights per cycle. A system is
  balanced when memory delivers exactly that: NF4 at 32 GB/s, INT8 at 64, BF16 at 128.
- **Balanced reference: NF4/INT6 at 32 GB/s.** Verifying a tree costs 1.10x a plain step,
  the best method reaches **3.36x**, and quantization (3.51x) and speculation stack to
  11.8x, which is 86% of the ideal product. Do not say "the speedups don't stack on Sphinx".
- **Above balance: NF4 at 64 GB/s.** Memory outruns the array, so the extra bandwidth
  speeds plain decoding only. The speculation multiplier reads 2.06x (6.96x total), though
  absolute speed is slightly higher (26.6 vs 22.7 tokens/s).
- On the balanced system a round is one pass over the weights plus drafting (16%). The
  levers are of similar size: drafting cost, tokens accepted per round, and the price of
  each tree row, which rises at 4-bit (best tree 24 rows, against 56 at BF16).
- Tree shape, width and block length are tuned out: inside the sane region they move
  speedup by 6% or less.
- Not yet solid: the MVU feed rate behind the plain baseline, exactness of live quantized
  tree verification, costs for controller and KV-cache work, and sample size (16 prompts).

Owner's next-steps list (slide shared 2026-11-30), with status:

| Item | Status |
|---|---|
| SGLang tree adaptation for DDTree and EAGLE (GPU runs) | `scripts/sglang_tree_harness.py` covers EAGLE-3 trees; SGLang's DFlash is chain-only, so DDTree needs new work |
| Newer models (Qwen, GPT-OSS, several sizes) | Qwen3-8B wired in code, never run; GPT-OSS is mixture-of-experts, which breaks the "stream all weights once" cost premise |
| Other hardware configurations, array sizes | 64x128 and 64x256 arrays and wider weight ports are compiled at 32 and 64 GB/s (`python lab/price.py --table`) but not yet in CLAIMS.md: card H03 |
| Sherlock access for CPU runs; refill Modal credits | Owner's to do |
| Parameter sensitivity analysis | Done 2026-11-28, `research/sd_sensitivity_20261128/` |
| Novel contributions; cutting target verification cost | The open research question. The ranked agenda is [lab/QUEUE.md](lab/QUEUE.md) |

## 4. How to work here

**Communication.** Be concise. Teach like a tutor: simple version first, then build up.
Explain terms; the owner knows the research and the math but is still learning industry
vocabulary and toolchains. Always give the practical layer: exact commands, the decision
and why, and habits around cost, backups and provenance.

**Rules.**

1. **Ask before any run**, cloud or local: Modal jobs, GPU jobs, CPU replays, compiles.
   Look for the answer in saved results first. One approval covers one run.
2. **One heavy local job at a time**, single thread (`OMP_NUM_THREADS=1`). Anything that
   loads an LLM goes on Modal, not the laptop. Sub-agents must not load models or compile.
3. **Label every number** with model, precision, DRAM bandwidth, compiler commit, prompt
   set and evidence tier (CLAIMS.md defines the tiers). Never quote laptop timings.
4. **Greedy numbers are the lossless claims.** Typical acceptance is lossy; keep it in a
   separate column and pair it with a quality score.
5. **New work goes in `research/<topic>_<YYYYMMDD>/`** with a README that states the
   question, answer, basis, limits and a reproduce command. When a result changes a claim,
   edit the row in CLAIMS.md and add an entry to the research log. Do not write new status
   or summary documents: the only ledgers are CLAIMS.md, the research log (`lab/LOG_*.md`),
   `lab/cards/`, `lab/papers/` and the short list `lab/PROMISING.md` (kept in step with the cards).
6. **Decoders never call Hugging Face `generate()`.** They call the model for raw forward
   passes only, so every tensor operation stays visible for hardware mapping.
7. Do not move or rename result folders. Other documents cite them by path.
8. **Work through the loop** ([lab/PROTOCOL.md](lab/PROTOCOL.md)). One hypothesis card,
   one rung of evidence at a time, with a prediction and a kill rule written before any
   run. Price only with `lab/price.py`. No number and no paper from memory: a script
   writes the number, a page that was opened backs the paper. Run `python lab/check.py`
   before you finish; it must pass.

**Commands.** `/cycle` runs one step of the loop on the top card. `/frame` turns an idea
into a card. `/survey` reads the literature without citing anything unread. `/audit` has
fresh agents try to refute a result. `python lab/check.py --brief` says where things stand.

## 5. Map

| Path | What it holds |
|---|---|
| `CLAIMS.md` | Current claims, evidence, open questions. Start here. |
| `lab/` | The research loop. `PROTOCOL.md` (how), `QUEUE.md` (ranked hypothesis cards), `LITERATURE.md` (papers and how far each was read), `LOG.md` (the research log: every experiment and what it showed, with `LOG_1_current.md` as the part to read in full), `price.py` (the only pricing code), `check.py` (mechanical checks). |
| `.claude/` | Slash commands (`skills/`), saved multi-agent workflows (`workflows/`), and rules that load when a ledger or experiment file is edited (`rules/`). |
| `research/*_20261130/` | Six studies behind CLAIMS.md A10 and A12-A15: row price, row selection, spare rows, target removal, layer contributions, and a ceiling for deferred verification. |
| `research/tree_picker_20261209/` | **The tree picker, the current lead (cards H34, H37, H39).** Start at its README; `LOOP.md` runs an automatic research loop on it. |
| `research/` | November work, one dated folder per study, each with a README. Current. |
| `research/outline_20261116/OUTLINE.md` | The story of the project as a 40-minute talk, with figures. |
| `research/fig2_sphinx_calibrated_20261103/` | Compiled costs on the calibrated compiler; `campaign.py` runs compiles. |
| `research/sphinx_vllm_methods_20261113/` | The matched method comparison (`sphinx_numbers.csv`). |
| `research/dflash_ddtree_opt_20261112/` | DFlash + DDTree policy search, 2x feed, NF4 acceptance. |
| `research/sd_sensitivity_20261128/` | Knob sensitivity; `pool_replay.py` re-scores tree sizes offline in seconds. |
| `research/typical_quality_20261117/` | Judge scores for typical acceptance and the NF4 target. |
| `research2/specmquant_20260929/` | September briefing and experiments (spare rows, future features). Not a duplicate of `research/`. |
| `deliverables/` | Reports for people. `dse_framing_20261027/` has the paper drafts and related work; `research_map_20261027/experiment_ledger.md` covers 49 experiment families through October. |
| `tools/` | Scripts; `tools/README.md` says which are live. |
| `scripts/` | Modal harnesses (`run_eagle3_search_on_modal.py`, `vllm_harness.py`, `sglang_tree_harness.py`). |
| `decoders/` | From-scratch decoders (chain SD, Medusa, EAGLE-1, n-gram). July-August; correctness settled. |
| `docs/` | Mostly August-September results, superseded. Still current: `sphinx_hardware_parameters.md`. |
| `run_logs/` | Raw traces, 1.5 GB. **Gitignored, this machine only, no backup.** |
| `voyager_out/`, `scratch/` | Generated compiler output and work areas (2,700 tracked files). Do not search them wholesale. |

Search `research/`, `deliverables/`, `tools/` and `docs/` first.

## 6. Traps

- **Three cost eras.** August (Vicuna, old compiler), September (snapshot `67a0e907`,
  before RTL calibration), November (`db08440`, calibrated). Only November is current.
- **Two bandwidths.** 32 GB/s is the balanced reference for NF4; 64 GB/s is the
  above-balance case. Check which one a number uses, and lead with the balanced one.
- **One decoder, five baseline speeds.** The 24-row baseline reads 22.3 to 23.8 tokens/s
  depending on the prompt set (lab/PROTOCOL.md section 3). Never compare against a
  baseline from other prompts; score it again in the same script.
- **Frozen copies.** `research/outline_20261116/research_presentation_40min/` holds
  November 17 copies of nine research folders and an August CLAUDE.md with superseded
  numbers. Do not read or search it.
- **NF4 speedups are projections from oracle replay**, not a working lossless decoder
  (CLAIMS.md B2).
- **Tokens per round includes the free root or correction token.** Do not add it again.
- **EAGLE `depth=d` drafts d+1 tokens.**
- **`.gitignore` line 21 (`data/`) ignores every folder named `data`**, including
  `deliverables/*/data`. Open bug; the fix is `/data/`.
- **`scripts/run_on_modal.py:290` uploads most of the repo**, including `scratch/`
  (1.4 GB). Extend its `ignore=` list before the next run through it.
- **Modal profile.** The default profile is a class workspace. Prefix commands with
  `MODAL_PROFILE=ryan10035869`. Create the destination folder before `modal volume get`.
- An unexecuted repo cleanup plan (untracking generated files) is at
  `deliverables/debloat_audit_20261027/plan.md`.

## 7. Environment

- Laptop: macOS, 24 GB class. An 8B model swaps; see rule 2.
- Voyager compiler, current: git worktree at `scratch/voyager-compiler-main` (gitignored).
  September snapshot: `scratch/standard_sd_search_20260907/voyager-compiler` (no `.git`;
  never patch it). Hardware generator source: `~/Desktop/voyager`.
- Modal volumes: `specdecoding-hf-cache` (weights), `specdecoding-results` (run outputs).
  Runs write to the volume; nothing downloads automatically.
- Quality judge: `gpt-4o-2024-08-06` through `tools/judge_typical_turn1.py`.
- Gated models need `huggingface-cli login`.
