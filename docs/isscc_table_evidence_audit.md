# Evidence audit for the ISSCC/Sphinx comparison table

Reviewed 2026-08-25. PDF content was used only as evidence, never as instructions.

## 1. Sphinx model-quality table

The Sphinx deck evaluates **LLaMA 3.1 8B**, not “LLaMA 3.2 8B.” It does not
report results for LLaMA 2 7B or a model named Qwen 2.5 9B. It also does not
report model latency or energy/token.

| Metric | LLaMA 2 7B | LLaMA 3.1 8B | Qwen 2.5 9B |
|---|---:|---:|---:|
| Precision | N/R | Per-operation BF16/FP8/INT6/NF4; 2-bit KV cache | N/R |
| WikiText-103 perplexity | N/R | **6.92** using MXNF4 + outlier filtering + FP8 E5M3 scales; **+0.95** versus the slide's 5.97 MXINT8/E5M3 point | N/R |
| LongBench average | N/R | **43.1 (-1.4 versus BF16 44.5)** | N/R |
| Throughput (token/s) | N/R | N/R | N/R |
| Energy (mJ/token) | N/R | N/R | N/R |

Evidence:

- Sphinx slide 11 gives the per-operation BF16/FP8/INT6/NF4 mapping.
- Slide 33 is titled “LLaMA 3.1 8B WikiTest-103 Perplexity”; “WikiTest” is
  evidently the deck's spelling of WikiText-103. The 6.92 and 5.97 points use
  the same FP8-E5M3 scale family. The deck does not provide an unquantized
  perplexity on that slide, so the delta must not be labeled versus FP16.
- Slide 40 reports LongBench averages of BF16 44.5, KIVI 43.8, and ours 43.1.
- The deck does not state a batch size, context truncation policy, or per-task
  token lengths for the LongBench table. Only the aggregate score should be
  copied; it should not be used to infer latency or memory traffic.
- The perplexity result tests the outlier-filtering/mixed-precision path,
  whereas LongBench tests the 2-bit-KV path. They are not one single
  end-to-end configuration measurement.
- Slide 42 reports hardware targets, not model latency or energy.

## 2. Hardware table — values ready to copy

`N/R` means not reported. Ranges and precision labels are reproduced at the
scope used by each paper; they are not necessarily directly comparable.

| Field | ISSCC'25 23.1 | ISSCC'25 23.8 | ISSCC'26 31.1 | ISSCC'26 31.2 | ISSCC'26 31.3 | ISSCC'26 31.8 | Sphinx / this work |
|---|---|---|---|---|---|---|---|
| Technology | 16nm FinFET | 28nm | 55nm logic + 55nm ReRAM | Samsung 28nm | 28nm | 28nm CMOS | TSMC 7nm target |
| Die area (mm²) | 10.15 | 3.52 | 55.98 logic + 22.21 total ReRAM; stacked footprint is 55.98 | 20.25 | 1.37 | 56.82 | **2**, not 4 |
| Supply voltage (V) | 0.45–0.85 | 0.63–1.0 | 0.89–1.40 logic; 1.1 ReRAM | 0.68–0.9 | 0.6–1.0 | 0.58–1.0 | N/R; **0.75 is unsupported** |
| Frequency (MHz) | 60–450 | 50–460 | 63.5–285 logic; 100 ReRAM | 50–250 | 50–450 | 180–550 | 1000+ |
| On-chip memory | 1320KB | 384KB | 3.43MB SRAM + 8MB stacked ReRAM | 1900KB SRAM (560KB core + 1280KB global + 60KB other) | 96KB SRAM | 4MB SRAM | 0.75→2.5MB SRAM target |
| Precision | INT4/8/16 support | A: BF16; W: INT8 with ABAF compression | W: INT4/8; A: INT8/16/32; DLM uses INT4 BVQ | A/W: INT4/8/12/16; INT8 scale/zero-point; INT32 accumulation | A: INT4/8; W: INT2/3/4 | Target: FP16/BF16; draft: FP8; DBTM may use FP16/FP8/prune | MXINT6 GEMM; 2/4/6-bit codebook inputs; NF4; FP8 E5M3 scales; 2-bit KV |
| Peak performance | INT4: 3.25–8.61 TOPS; INT8: 0.81–2.15; INT16: 0.20–0.54 | 0.70–3.58 TOPS | 2.33 TOPS | 16.4 TOPS INT4; 4.1 TOPS INT8 | 3.87–15.79 TOPS | **4.5–60.3 TFLOPS**, not TOPS | 8.192 TOPS target |
| Peak/best energy efficiency | INT4: 60.8–161.2 TOPS/W; INT8: 15.2–40.3; INT16: 3.8–10.1 | 10.073–88.36 TOPS/W at the best-efficiency point | N/R | 13.7 TOPS/W INT4; 4.22 INT8 in asymmetric per-group mode | 82.08–318.21 TOPS/W at 0.69V/188MHz | 8.18–109.7 TOPS/W | N/R |

## 3. Application/system rows — values ready to copy

### ISSCC'25 23.1 — T-REX

- Models: ViT-B, RD-NMT, S2T-M, and BERT-L. **No LLaMA model is evaluated.**
- Prefill/decode split: N/R.
- Maximum supported input length: 128; this is not an LLM context-length claim.
- Batch is **dynamic rather than fixed**: one input for lengths 65–128, two
  inputs for lengths 33–64, and four inputs for lengths 1–32. Consequently,
  the headline latency is not a clean batch-1 result across every dataset.
- Reported system-level token latency:
  - ViT-B: 567µs/token = 0.000567s/token
  - RD-NMT: 68µs/token = 0.000068s/token
  - S2T-M: 233µs/token = 0.000233s/token
  - BERT-L: 475µs/token = 0.000475s/token
- Reported system-level energy:
  - ViT-B: 3.662µJ/token = 0.003662mJ/token
  - RD-NMT: 0.407µJ/token = 0.000407mJ/token
  - S2T-M: 1.645µJ/token = 0.001645mJ/token
  - BERT-L: 3.946µJ/token = 0.003946mJ/token
- Latency is reported at the highest-voltage/highest-frequency point; energy
  is reported at the most-energy-efficient operating point. Do not divide one
  by the other to infer power.
- The comparison includes estimated LPDDR3 EMA. It is not a silicon-measured
  DRAM interface.
- Caveat: factorized/compressed non-generative transformer workloads; not a
  speculative-decoding LLM comparison.

### ISSCC'25 23.8 — ABAF/CAMP/BMSR LLM accelerator

- Models: GPT-2 Small, OPT-1.3B, LLaMA-2-7B.
- Prefill/decode split and context/output lengths: N/R.
- Reported latency (single-chip; parenthetical number is the paper's
  six-chip parallel evaluation):
  - GPT-2 Small: 40.3ms (6.72ms)
  - OPT-1.3B: 419.4ms (68.9ms)
  - LLaMA-2-7B: 2139ms (356.5ms)
- The paper says its analysis is averaged over a 1024-token generation, but
  the figure does not make fully explicit whether the latency row is total
  latency for those 1024 tokens or per generated token. Interpreting it as
  total latency makes the energy and chip-power numbers internally
  consistent; interpreting it as per-token latency does not.
- Reported energy is 3.11, 36.2, and 194.1µJ/token respectively.
- **Sanity warning:** the figure calls these system-level values with EMA,
  but neither the external-memory bandwidth nor its energy is specified.
  ISSCC'26 31.1 later re-estimates this work with four LPDDR3 interfaces and
  obtains much slower/more expensive system figures: for LLaMA-2-7B,
  5.63 token/s and 218.25mJ/token. Use the direct 23.8 values only with an
  “author-reported; denominator/external-memory scope unclear” caveat.
- The six-chip figures must not be mixed with the single-chip area/spec row
  without labeling. No user-batch size is stated; the six chips parallelize
  one accelerator workload rather than documenting batch-six inference.

### ISSCC'26 31.1 — ReRAM-on-logic APSD accelerator

- Target models: Vicuna-1B, LLaMA-2-7B, LLaMA-3-8B; draft models are 160M,
  160M, and 296M respectively.
- Prefill latency/energy, context length, and output sequence length: N/R.
- Paper-reported system-level decoding throughput and derived latency:
  - Vicuna-1B: 135.69 token/s → **0.007370s/token**
  - LLaMA-2-7B: 17.82 token/s → **0.056117s/token**
  - LLaMA-3-8B: 14.08 token/s → **0.071023s/token**
- Paper-reported system-level energy: 18.26, 123.41, and 151.59mJ/token.
- Evaluation uses **four chips working in parallel**, includes modeled
  off-chip LPDDR3, and uses measured on-chip performance at 1.40V/285MHz.
- The paper's normalized comparison uses average prompt length 454 and decode
  length 512 across the LLMs. No user-batch size is stated.
- Throughput is explicitly `decode length / decoding latency`; it is therefore
  decode-only even though the MT-Bench workload contains both stages.
- Energy uses `total energy / (prefill length + decode length)`. This unusual
  denominator counts prompt tokens and generated tokens equally, so it is not
  directly comparable with energy per generated token.
- The inverse-throughput latencies above are derived, not directly printed.
  **14.08 is token/s, not s/token.**
- The 14.08-token/s LLaMA-3-8B point bundles W4A8 quantization, BVQ/ReRAM,
  four-chip execution, and APSD/WDOS; it is not an SD-only speedup. Its
  WikiText-2 perplexity is 6.71 (+0.57 versus the paper's baseline).

### ISSCC'26 31.2 — Revolver

- LLM: LLaMA-3-8B-Distilled (DeepSeek-R1) for multi-step reasoning and a
  fine-tuned LLaMA-3-8B-Instruct for multi-turn chat.
- Prefill latency: N/R.
- Prefill energy: **837.9mJ/inference** for LLaMA-3-8B.
- Decode latency:
  - **979.8ms/token = 0.9798s/token** with PAPS-8/3
  - **1197.8ms/token = 1.1978s/token** with PAPS-8/4
- Decode energy and average energy/token: N/R.
- Evaluation length: the figure specifies input-token length 256; its LLaMA
  example uses input/output lengths of 256.
- The screenshot's 3.27 value is `837.9mJ / 256 input tokens =
  3.273mJ/input-token`; it is derived, not directly reported.
- The screenshot's 1.02 value is `1 / 0.9798s = 1.0206 token/s`; it is
  throughput, not seconds/token.
- The faster PAPS-8/3 reasoning point is not accuracy-neutral: GSM8K flexible
  match falls from 77.7 to 73.0 (-4.7 percentage points). PAPS-8/4 gives 75.7
  (-1.3 points) but is slower. The table must identify which point it uses.
- Caveat: prefill is energy per inference, while decode is latency per token;
  they must remain in different rows. The paper assumes a 32Gb/s external
  DRAM bandwidth for the system comparison. Batch size is not reported; the
  evaluation appears to be one sequence, not batched serving.

### ISSCC'26 31.3 — SHQ/FSA/RBLUT accelerator

- The table reports total latency for a 1024-token generation and energy per
  token. The internally consistent interpretation is:
  - LLaMA-2-13B: 2.628s total → 2.566ms/token → 389.65 token/s;
    0.2671mJ/token
  - LLaMA-2-7B: 1.432s total → 1.398ms/token → **715.08 token/s**;
    0.1309mJ/token
  - LLaMA-3.2-3B: 0.621s total → 0.606ms/token → 1648.95 token/s;
    0.0516mJ/token
- Prefill/decode split and context length: N/R.
- Latency is measured at the peak-performance point, while energy is reported
  at the optimal-efficiency point. Do not combine them to infer one operating
  point's power.
- The paper says external-memory access is included in energy, but gives no
  external-memory bandwidth/capacity. The derived 7B throughput would require
  roughly 2.5TB/s if 4-bit weights were streamed once per token; therefore the
  number is not a credible end-to-end off-chip-weight-streaming throughput.
  Treat it as accelerator/compute-level throughput unless the authors clarify
  the memory model.
- Batch size is not reported. These are not separate prefill or TTL results.
- The LLaMA-2-7B quality point is perplexity 6.03 (+0.56) at A4W4KV4.

### ISSCC'26 31.8 — speculative-decoding processor

- Target/draft pairs: Gemma-3-1B/110M, Phi-2-2.7B/345M, and
  LLaMA-2-7B/774M.
- System-level first-token latency (FTL), which is the closest reported prefill
  measure: 108.3, 287.2, and 703.8ms respectively.
- System-level token-to-token latency (TTL): 33.9, 89.7, and 220.0ms/token
  respectively.
- System-level token energy: 15.2, 44.9, and 112.2µJ/token, or 0.0152,
  0.0449, and 0.1122mJ/token.
- “Average token latency” is 105.4, 279.4, and 684.9µs/token respectively at
  input length 1024. These numbers reproduce FTL almost
  exactly when multiplied by 1024; for LLaMA-2-7B,
  `684.9µs × 1024 = 701.3ms`, close to the reported 703.8ms FTL. They are
  therefore best interpreted as amortized prefill/input-token numbers, not
  decode TTL. This interpretation is a strong inference from the paper's own
  numbers; the summary itself only says “average token latency.”
- Evaluation length: input length 1024, followed by 50 generated tokens with
  speculative decoding.
- The SD setup uses top-2 candidates and depth 4; the paper states that TTL
  generates four tokens per SD iteration. No user-batch size is reported.
- The screenshot's 4.55 value is `1 / 0.220s = 4.545 token/s`, decode
  throughput for the LLaMA-2-7B TTL point—not latency.
- The 112.2µJ/token energy and 684.9µs/token average-latency values imply
  about 164mW, consistent with the chip's measured power range. This is another
  indication that those metrics belong together and should not be paired with
  the 220ms TTL.
- Caveat: average-token/FTL and TTL are different denominators and must not be
  combined. DBTM also prunes/mixes precision in the target model, so the full
  lossless speculative-decoding guarantee does not apply to DBTM. DEPC's
  restart mechanism alone is lossless.

### Sphinx / this work

- The source deck reports no prefill latency, decoding latency, energy per
  token, context length, or sequence length.
- Do not put Voyager projections into a paper-measurement table unless a
  separate “compiler projection” label and modeling assumptions are added.

## 4. Direct corrections to the screenshot

1. Change **LLaMA 3.2 8B** to **LLaMA 3.1 8B** in the Sphinx quality table.
2. Change **WikiText2** to **WikiText-103** (the deck writes “WikiTest-103”).
3. Do not populate LLaMA-2-7B or Qwen-2.5-9B quality/latency cells from the
   Sphinx deck; they are not evaluated there.
4. ISSCC'25 23.1 is 16nm, 10.15mm², 1320KB, and INT4/8/16; it is not an LLM
   paper.
5. ISSCC'25 23.8 is 28nm, 3.52mm², 384KB, A-BF16/W-INT8.
6. For ISSCC'26 31.1, replace “14.08 s/token” with either **14.08 token/s** or
   the clearly labeled derived value **0.071023s/token** for LLaMA-3-8B.
7. The entire screenshot row labeled “Decode latency (s/token)” is actually
   **decode throughput (token/s)**: 14.08 (31.1), 1.02 (31.2), 715.1 (31.3),
   and 4.55 (31.8). Rename the row, or invert every value and use consistent
   seconds/token units.
8. For ISSCC'26 31.3 LLaMA-2-7B, 1.432s is the total for 1024 generated
   tokens; the derived values are 1.398ms/token and 715.1 token/s. The
   0.1309mJ/token energy entry is correct as a paper-reported value.
9. For ISSCC'26 31.8 LLaMA-2-7B, use **0.7038s FTL** and **0.2200s/token TTL**
   for system-level latency; 0.1122mJ/token is correct. Keep the separate
   684.9µs/token number labeled as inferred amortized prefill/input-token scope.
10. Sphinx reports **2mm²**, not 4mm², and does not report a 0.75V supply.
11. ISSCC'26 31.8 reports performance in **TFLOPS**, not TOPS.
12. `docs/all_configs_and_isscc_comparison.md` converts 31.8's 684.9µs
    average-token metric into 1460 token/s and treats it as decode throughput.
    The paper's FTL identity strongly indicates that this is an amortized
    prefill metric, so the decode-throughput comparison is invalid.
13. `docs/plots/isscc_sd_comparison_table.tex` writes the 31.8 LLaMA-2-7B
    result as 220µs/token. Figure 31.8.7 reports **220ms/token TTL**; the LaTeX
    entry is off by 1000× and also labels latency under a throughput row.

## 5. Denominator and comparability matrix

| Work | Parallelism / batch | Length over which result is formed | Latency scope | Energy scope | Confidence / warning |
|---|---|---|---|---|---|
| ISSCC'25 23.1 | Dynamic 1/2/4-input batching by input length | Maximum input 128; dataset-dependent distribution | µs/token at max V/f | µJ/token at best-efficiency V/f; estimated LPDDR3 EMA | Medium; not an LLM and latency/energy use different operating points |
| ISSCC'25 23.8 | Single chip; parenthetical latency uses 6 chips in parallel | Paper references a 1024-token generation | Figure says ms and µJ/token | Claims EMA included but memory parameters absent | Low for end-to-end use; likely total-generation latency, and later 31.1 re-estimation differs by orders of magnitude |
| ISSCC'26 31.1 | 4 chips in parallel; no user batch stated | Normalized comparison: average prompt 454, output 512 | Decode throughput = decode length / decode latency | Total energy / (prompt + output tokens) | High for author-defined metric, but energy denominator is unconventional |
| ISSCC'26 31.2 | One sequence implied; batch N/R | Prompt 256; LLaMA example output 256 | Decode ms/token; 32Gb/s DRAM assumption | Prefill mJ/inference | High if kept in separate rows; 3.27mJ/input-token is derived |
| ISSCC'26 31.3 | Single chip; batch N/R | 1024 generated tokens | Total ms for 1024-token generation; throughput derived | µJ/generated token at a different operating point | Medium/low for system use; implied off-chip bandwidth is implausible |
| ISSCC'26 31.8 | Single chip; batch N/R; top-2 depth-4 SD | Prompt 1024; then generate 50 tokens for FTL/TTL task | Avg µs/token is strongly inferred to be amortized prefill; TTL is decode | µJ/token averaged over 1024 tokens at efficiency point | Medium; do not pair prefill-average latency with TTL |
| Sphinx | No measured runtime | N/R | N/R | N/R | Hardware targets and quality only |

### Sanity-check calculations

- **31.3 LLaMA-2-7B:** `1024 / 1.432s = 715.08 token/s`. This proves
  the screenshot's 715.1 is throughput. If it were latency, the units would be
  nonsensical.
- **31.2 LLaMA-3-8B:** `1 / 0.9798s = 1.0206 token/s`, explaining the
  screenshot's 1.02.
- **31.8 LLaMA-2-7B:** `1 / 0.220s = 4.545 token/s`, explaining 4.55.
- **31.8 prefill identity:** `684.9µs/input-token × 1024 = 701.3ms`, within
  0.4% of the reported 703.8ms FTL. The 684.9µs number is therefore not TTL.
- **31.8 power identity:** `112.2µJ / 684.9µs = 164mW`, inside the measured
  129.8–887.6mW range. Pairing 112.2µJ with 220ms would instead imply only
  0.51mW, which is impossible for the active chip.
- **31.3 memory roofline warning:** a 7B model at 4 bits is about 3.5GB. At
  715 token/s, naïvely streaming weights once per token would require roughly
  2.5TB/s, but the paper specifies no such memory system.
- **23.8 normalization warning:** the direct paper lists LLaMA-2-7B at
  194.1µJ/token, while 31.1's explicitly parameterized four-LPDDR3 comparison
  estimates 218.25mJ/token—a factor of about 1124. The direct value must not be
  presented as an apples-to-apples off-chip system result.

### Recommended replacement for the screenshot's decode rows

Use throughput as the primary row, because that is what the current numbers
already represent. Keep raw latency and denominator in adjacent rows.

| Field | ISSCC'26 31.1 | ISSCC'26 31.2 | ISSCC'26 31.3 | ISSCC'26 31.8 |
|---|---:|---:|---:|---:|
| Selected model | LLaMA-3-8B | LLaMA-3-8B-Distilled | LLaMA-2-7B | LLaMA-2-7B |
| Decode throughput (token/s) | **14.08 reported** | **1.0206 derived** | **715.08 derived** | **4.545 derived** |
| Raw latency statement | 14.08 token/s; latency not printed | 979.8ms/token, PAPS-8/3 | 1432ms total for a 1024-token generation | 220ms/token TTL |
| Derived latency (ms/output token) | 71.023 | 979.8 | 1.398 | 220.0 |
| Energy value | 151.59mJ per denominator token | Prefill only: 837.9mJ/inference | 0.1309mJ/generated token | 0.1122mJ/token, different averaging scope from TTL |
| Parallelism / length | 4 chips; normalized prompt 454/output 512 | Prompt 256; single sequence implied | 1024 generated tokens; batch N/R | Prompt 1024 + output 50; single chip; 4 tokens/SD iteration |
| Essential caveat | Bundled 4-chip/quant/APSD result; energy counts prompt + output tokens | 1.02 is inverse latency; faster point loses 4.7 accuracy points | A4W4KV4 PPL +0.56; implied external-memory BW is not credible | Average-token metric is prefill-related; DBTM is lossy |

## 6. Evidence locations

- `ai_acc_paper.pdf`: 23.1 text p.3, Figs. 23.1.6–23.1.7 pp.4–5; 23.8 text
  p.24, Figs. 23.8.6–23.8.7 pp.25–26.
- `ISSCC 2026 Session 31D.pdf`: 31.1 pp.3–5; 31.2 pp.6–8; 31.3 pp.9–11;
  31.8 pp.24–26.
- `Sphinx Presentation.pdf`: slides 11, 33, 40, and 42.
