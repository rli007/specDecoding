# Review of the formal introduction (`formal_intro_latex/main.tex`, commit 58f59db) and obsolescence scan, 2026-11-03

Scope: the LaTeX introduction written on 2026-10-29 (mirroring the lab's JSSC benchmarking survey), its bibliography, and the
two companions (`paper_intro_methods_readable_2026-10-29.md`, `related_work_index_2026-10-29.md`). Method: three reviewers
(IEEE editor, technical PC, citation checker), one consolidator, two adversarial refuters on the edits; one full read of the
lab survey (`~/Downloads/Benchmarking_LLM_Accelerators (1).pdf`, 28 pp.), five literature scanners over Sept 1 to Nov 3 2026,
one synthesizer, and primary-source verification of the top five threats. Every edit below survived the refuters or was
corrected by them. Upstream Voyager (hardware and compiler) has no commits since the Oct 28 pull; the repo's newest work is
the Oct 29 cloud-session commits.

> **Applied 2026-11-03:** must-1 through must-10 and should-1 (needed for consistency with must-4) are now in `formal_intro_latex/main.tex`; the bibliography field fixes and the six new entries (SMoLPU, SPEQ, SMART, SpecPIM, GenZ, LLMCompass) are in `references.bib`, with the lab-survey entry commented out. `main.pdf` is stale: no TeX toolchain is installed on this machine, so it was not recompiled. Not applied: should-2 through should-6 and the nice items; the companion-draft changes in section 3; the title. Later on 2026-11-03: the EAGLE-4 citation from the section 4 C2 row was added to the tree-sizer sentence of paragraph 4 (bib key `eagle2026eagle4`, a repository-hosted preprint with no arXiv identifier), and that sentence now also says these methods size the number of verified tokens.

## 0. Verdict in four lines

1. Nothing found scoops the paper. No work prices verification by decoded rows per cycle through a fixed port on a
   weight-stationary array, sweeps N x precision x port, joins measured acceptance, or compares ingest remedies at equal
   weight bytes per cycle.
2. The intro's main problems are honesty and attribution, not novelty: it never says what is modeled versus measured, it
   reuses the survey's abstract sentences verbatim, it states one sentence of our own inference as SpecMQuant's finding, and
   one technical sentence ("quantization reduces the first transfer but not the second") is wrong as written.
3. The biggest new input is the lab's own survey: its reference accelerator shows single-token decode becoming bound by the
   vector unit's fixed throughput at 4 bits (W8A8 to W4A8 cuts DRAM traffic 1.94x but latency only 1.06x; 64 to 256 GB/s
   buys 6.4%). That corroborates our two-path premise, duplicates the N=1 column of our regime map, and makes branch B of the
   M0 decision tree (the ratio shrinking once the MVU channel is priced) more plausible. It is unpublished; citing it is the
   mentor's call.
4. Every latency in every draft is still a pre-calibration estimate. M0 has not run. Section III, not the intro, is the part
   currently at risk of being obsolete.

## 1. Edits to `main.tex`

Severity: **must** = a reviewer would block or a statement is false; **should** = positioning or scope; **nice** = style.
Replacement text is LaTeX. "Keep number-free" is deliberate: the two refuters agreed the intro should not quote 1.09/1.99
until M0 reproduces or replaces them.

### must-1. Abstract: remove verbatim survey text, state modeled versus measured, name the new axes
Issue: "Using a configurable reference accelerator, we perform a sensitivity analysis to quantify" and "This work provides a
systematic basis for" are the survey's abstract sentences (CrossCheck will flag same-lab reuse); nothing says latencies are
cost-model estimates while acceptance is measured; the swept axes omit the two that are new relative to the survey (number of
verified tokens, weight-port width); "evaluate modifications" and "preserves" over-claim.
Replace sentences 4 to the end with:
```latex
This paper presents a characterization of speculative verification on quantized weight-stationary accelerators, anchored on a
taped-out 7\,nm edge accelerator and its compiler. We identify the weight-transfer costs that determine verification latency,
where weights move from DRAM in bytes but into the processing-element (PE) array in rows, and combine compiler cost-model
estimates of these costs, calibrated against the accelerator's register-transfer-level design, with acceptance statistics
measured on GPUs. We quantify how verification cost and the resulting SD speedup vary with the number of verified tokens,
weight precision, DRAM bandwidth, weight-port width, and PE array dimensions. We further model modifications to the
weight-loading path at equal weight bytes per cycle, and specify a verification procedure intended to preserve the lossless
property of SD under block-scaled quantization. The results indicate in which precision, bandwidth, and array regimes the
quantization and SD speedups compose, and which change to the weight-loading path restores composition at the lowest cost.
```
Use "taped-out", never "fabricated" or "silicon-validated", until the lab confirms silicon is back.

### must-2. Paragraph 3 ("Hence"): attribute our inference correctly
Issue: the last sentence ("In this regime, the bottleneck of verification shifts from DRAM bandwidth to resources that
quantization does not reduce") is our roofline inference presented as SpecMQuant's finding; SpecMQuant attributes the loss
only to "computational load". "Generally do not compose" is broader than one GPU paper supports.
Replace the first and last sentences:
```latex
Hence, speedups reported for each technique in isolation need not compose, and on GPUs they have been measured not to.
...
The authors attribute the added verification cost to its computational load~\cite{zhang2025specmquant}; a roofline in bytes
and operations already predicts the shift on a GPU, since quartering the weight bytes at unchanged arithmetic throughput
quarters the number of verified tokens that the weight stream can absorb.
```

### must-3. Paragraph 4 ("prior approaches"): fix two false generalizations, add the missing chips, keep it short
Issue: "these approaches treat the underlying hardware as fixed" is over-broad (SpecPIM, GenZ, and LLMCompass explore
hardware); SPECTRA is a 20-tile FPGA prototype listed with three silicon chips; SMoLPU (ISSCC 2026, in the survey's own list)
and SPEQ are missing; the roofline sentence never states its consequence.
Replace sentences 4 to 6 with:
```latex
Hardware-aware methods select the size of the speculation tree from the measured verification cost of a given
platform~\cite{chen2024sequoia, wang2026smart}, and design-space tools model speculation analytically in bytes and
operations~\cite{li2024specpim, bambhaniya2025genz} or omit it~\cite{zhang2024llmcompass}; none exposes a cost that is paid
once per weight row regardless of the row's width in bytes, which the roofline models commonly used to reason about
accelerator performance likewise omit~\cite{williams2009roofline}. Several recent accelerators support SD directly, in
silicon~\cite{mun2026spectra, wang2026sd28nm, dong2026reram, ha2026smolpu} and in reconfigurable
architectures~\cite{tombesi2026spectra, zhao2025speq}, but each is evaluated at a fixed design point and therefore does not
isolate how weight precision and hardware resources jointly determine verification cost.
```

### must-4. Paragraph 5, sentences 2-3: the second transfer is byte-priced down to a floor
Issue: "Quantization reduces the cost of the first transfer but not of the second" is false as stated. The scratchpad-to-array
stream is priced in whole 32-byte beats per row (RTL-calibrated compiler: 128/96/64 beats per 64-row block for BF16/INT6/NF4),
so quantization does shorten it; what it cannot shorten is the array fill of one decoded row per cycle. The property also
holds only when the storage format is decoded before the array.
Replace with:
```latex
In such architectures, each weight is transferred twice: from DRAM into an on-chip buffer, and subsequently from that buffer
into the processing-element (PE) array~\cite{jouppi2017tpu, prabhu2025voyager}. Quantization reduces the cost of the first
transfer directly. It reduces the cost of the second only down to a floor set by the array itself: when the storage format is
decoded before the array, as in the accelerator we study, the array accepts one decoded row of weights per cycle regardless
of storage precision, so once a row of weights fits in a single memory beat, further reductions in weight width no longer
shorten the time to fill a tile. Datapaths whose multiplier throughput scales with the stored bit width remove this floor by
construction and are outside our scope.
```

### must-5. Paragraph 5, sentence 4: name the unit correctly, keep "commonly"
Issue: Sphinx's one-token path is a 128-lane matrix-vector unit distinct from its vector unit; the survey's reference design
uses its vector unit. "Commonly" is supported (survey reference design, Sphinx, SPECTRA), so do not scope it to Voyager.
Replace with:
```latex
Moreover, a single-token pass is commonly dispatched to a narrower vector or matrix-vector unit, whereas any pass of two or
more tokens, including verification, is executed on the systolic array.
```

### must-6. Paragraph 5, sentence 5: hedge, and name the open term without lab-notebook language
Issue: stated as hardware fact; the evidence is a pre-calibration estimate, and the HLS source gives the matrix-vector unit a
single 32-byte weight channel under which the single-token path is port-bound too. Do not write "step" as fact (the campaign
has no N=2 point).
Replace with:
```latex
Quantization can therefore accelerate the two phases by different factors, and for the few-token verification passes typical
of SD, the rate at which weights are loaded into the array, rather than DRAM bandwidth, can determine latency. Whether the
single-token path is itself limited by its unit's weight channel rather than by DRAM depends on the width of that channel in
the taped-out configuration, which we establish before any comparison.
```

### must-7. Paragraph 5, sentence 6: define losslessness, do not assert the scale-group mechanism
Issue: the shared-scale mechanism rests on 6 of 6 divergent runs in a PyTorch emulation that may be an artifact (gate G2), and
non-exactness of quantized greedy SD is now widely documented with other causes (batch-shape kernel selection, accumulation
order: llama.cpp issue 25618; Koziev et al. arXiv:2609.15504; Li arXiv:2610.03228). Replace with:
```latex
Exact equivalence between speculative and sequential decoding is also fragile under finite precision: the single-token and
multi-token passes may take different kernels, and under block-scaled activation quantization a rejected candidate can alter
the rounding of an accepted one when the two share a scaling group. A verification procedure for quantized targets therefore
has to be specified and checked for token identity against sequential decoding of the same quantized model.
```

### must-8. Paragraph 6 ("This paper presents"): name the anchor, the metric, and modeled versus measured in two sentences
Issue: the anchor hardware, model, workload, metric, and what is modeled versus measured are never stated, so the
contributions are not evaluable; "a configurable reference accelerator" is the survey's phrase for a different design.
Insert after the first sentence:
```latex
Our anchor is Sphinx, a 2\,mm$^2$ 7\,nm edge accelerator generated with the Voyager framework~\cite{prabhu2025voyager} that
pairs a $64\times64$ weight-stationary systolic array with a 128-lane matrix-vector unit and executes 4-bit weights decoded to
block-scaled 6-bit integers, running Llama-3.1-8B at a batch size of one under greedy, lossless SD; the metric is decode
latency per committed token. Latencies are compiler cost-model estimates calibrated against the design's RTL; acceptance is
measured on GPUs against the 16-bit target, and acceptance against the quantized target is replayed against a sequential
quantized reference until the verification procedure of Section~V passes.
```
and change "using a configurable reference accelerator generated with the Voyager framework" to "on accelerator
configurations generated by the same framework and swept around this anchor over a 32--64\,GB/s DRAM range and beyond", and
"we evaluate modifications" to "we model modifications ... at equal weight bytes per cycle".

### must-9. Contributions: state the delta, drop the survey's phrasing, do not over-claim
Replace the four items with:
```latex
  \item We separate the two weight-transfer paths of a weight-stationary accelerator, one priced in bytes and one in rows,
        and show how their interaction with sub-8-bit weights and with the single-token-to-multi-token dispatch determines
        speculative verification latency, grounded in the hardware description of a taped-out accelerator and in a cost
        model calibrated against its RTL.
  \item We establish a cost model that combines calibrated verification and drafting latencies with measured acceptance
        statistics to predict decode latency per committed token under SD on quantized hardware.
  \item We quantify how verification cost and SD speedup vary with the number of verified tokens, weight precision, DRAM
        bandwidth, weight-port width, and PE array dimensions, extending one-factor-at-a-time sensitivity analysis from
        single-token decode to multi-token verification, and identify the regimes in which the two speedups compose.
  \item We model modifications to the weight-loading path at equal weight bytes per cycle, including a matrix-vector unit that
        multicasts each weight word to several activation vectors, and specify a verification procedure for packed trees
        under block-scaled quantization, based on token-local scale groups and deterministic tie-breaking, that is checked
        for token identity against sequential decoding of the same quantized model.
```
The "known property, not claimed as new" disclaimer for the row-priced fill belongs in paragraph 5's prose (it is there via
the TPU and Voyager citations), not inside a contribution bullet.

### must-10. Organization paragraph (line 47)
"Section~V evaluates hardware modifications" contradicts "model" everywhere else after the edits above. Replace with
"Section~V models hardware modifications to the weight-loading path and evaluates the verification procedure".

### should-1. Paragraph 2, last sentence
"while leaving the remaining costs of verification unchanged" is unsupported as written and, after must-4, would contradict
paragraph 5. Replace the clause with: "while the costs that are not priced in weight bytes, such as arithmetic, activation
movement, and the row-by-row delivery of weights into the array, are left unchanged".

### should-2. The lab survey citation (mentor's decision)
The LaTeX dropped it; both companions cite it nine times as [1]; three documents now disagree. IEEE style accepts
"unpublished" and "submitted for publication". If the mentor agrees, add to `references.bib`:
```bibtex
@unpublished{yu2026benchmarking,
  author = {J. Yu and F. Conti and P. N. Whatmough and J.-S. Park and R. Rao and P. Raina},
  title  = {Benchmarking edge {LLM} inference accelerators: Methodology and survey},
  note   = {unpublished manuscript},
  year   = {2026}
}
```
and insert after must-6's sentence:
```latex
A related observation has been made for single-token decode on a Voyager-generated reference accelerator, where reducing
weights from 8 to 4 bits cut DRAM traffic by $1.94\times$ but decode latency by only $1.06\times$ because decode became bound
by the fixed throughput of its 64-lane vector unit rather than by DRAM~\cite{yu2026benchmarking}.
```
If the mentor declines, mark [1] in both companions as "unpublished manuscript (internal)" and remove the readable draft's
"4-bit decode hits a vector-unit limit" claim until M0/M5 produce our own number. Either way, never call the survey's
reference chip Sphinx (it is MXINT8 with a 64-lane BF16 vector unit and 512 KB L1 + 2 MB L2).

### should-3. "Same shape, different cause" sentence beside SpecMQuant (cite-only, low threat)
After must-2's sentences:
```latex
The same shape has since been reported on consumer runtimes, where verification cost jumps when the backend switches from
per-position matrix-vector kernels to a matrix-matrix kernel~\cite{chordiya2026lossless, lee2026cast}; the ratio is set by
which execution path a pass is dispatched to, which differs by platform.
```

### should-4. Adjacent systolic work to cite (DynaCore)
In the "additional challenges" paragraph or Section II: "A shape-adaptive output-stationary design for datacenter serving
makes a related observation, that small-batch decode on a systolic array is bound by weight delivery into the array rather
than by DRAM bytes, and reshapes tiles to issue several weight streams~\cite{guo2026dynacore}; our mechanism differs (a
weight-stationary fill priced in decoded rows through a fixed port, and the vector-to-array dispatch) and we compare
remedies at equal weight bytes per cycle."

### should-5. Do not add a scope sentence to the intro
The consolidator proposed "We study a batch size of one, do not model energy..."; both refuters rejected it (an invitation to
reject in a circuits venue; internal jargon). Scope and non-goals go in Section III.

### should-6. Title (author's call)
"Quantized LLM Accelerators" misplaces the adjective (the model is quantized). If changed, keep "Speculative Decoding" in the
title because that is what readers search for, e.g. "Speculative Decoding on Weight-Stationary Accelerators with Quantized
LLMs: Characterization and Design Implications".

### nice
- Paragraph 1: "a lightweight drafter, either a separate small model~\cite{leviathan2023fast, chen2023accelerating} or
  auxiliary heads attached to the target~\cite{cai2024medusa, li2025eagle3}, proposes several candidate tokens ... under
  greedy or rejection-sampling verification the output distribution is unchanged."
- Organization: "Section~II ... and reviews related work on their combination."
- Before submission, verify by primary text what [6] (Jouppi 2017: four-tile weight FIFO, 256-cycle shift-in) and [9]
  (Voyager Sec. 5.5: one cycle per array row, double-buffered PE weights; Sec. 3.1 says triple) actually state; do not state a
  buffer depth.
- Structural mirroring of the survey ("Unfortunately, despite the widespread adoption", "to first order", "presents additional
  challenges beyond those of", "The remainder of this paper is organized as follows") is fine inside the lab; if the survey
  publishes first with a common author, vary the openers.
- Do not add "at 16-bit weights, decoding is memory-bound" (under branch A our NF4 anchor is still DRAM-bound) and do not add
  the "acceptance saturates at a few tens of candidates" sentence before M4 (six tuning questions are not enough).

## 2. `references.bib` fixes

- `frantar2022gptq`: either keep the arXiv @article (what most papers do) or cite ICLR 2023 with the proceedings title
  "OPTQ: Accurate Quantization for Generative Pre-trained Transformers"; do not combine the GPTQ title with the ICLR venue.
- `lin2024awq`: add `volume = {6}`. `leviathan2023fast`: `series = {PMLR}, volume = {202}`. `cai2024medusa`: `series = {PMLR},
  volume = {235}`. `zhao2025qspec`: `doi = {10.18653/v1/2025.emnlp-main.240}`. `whatmough2025edge`: `doi =
  {10.1109/MSSC.2025.3579704}`. `wang2026sd28nm`: `doi = {10.1109/ISSCC49663.2026.11408953}`. `dong2026reram`: `doi =
  {10.1109/ISSCC49663.2026.11409211}`. `jouppi2017tpu`: `booktitle = {Proc. 44th Annu. Int. Symp. Computer Architecture
  (ISCA)}, pages = {1--12}`. `tombesi2026spectra`: keep ICCAD 2026 (confirmed), add `note = {arXiv:2609.24847}`.
- `mun2026spectra`: the survey (ref [20]) cites "H. Mun, J. Meng, C.-T. Chen, H. J. Byun, Y. He, X. Hu, S. Park, J.-s. Seo",
  VLSI Technology and Circuits, Jun. 2026, pp. 1-3; one scanner's VLSI table-of-contents fetch listed a different author order
  (He first). Resolve on IEEE Xplore before submission; use booktitle "IEEE Symposium on VLSI Technology and Circuits".
- Add: `ha2026smolpu` (S. Ha et al., ISSCC 2026, pp. 312-314), `zhao2025speq` (Y. Zhao, Y. Qin, Y. Wang, X. Yang, H. Han, S.
  Wei, Y. Hu, S. Yin; arXiv:2510.18525), `wang2026smart` (L. Wang, P. Zhou; arXiv:2604.09731), `li2024specpim` (ASPLOS 2024;
  DOI to resolve by hand), `bambhaniya2025genz` (arXiv:2406.01698, v1 2024, current title "Demystifying AI Platform Design for
  Distributed Inference of Next-Generation LLM models"), `zhang2024llmcompass` (ISCA 2024), `huang2026quasar` (G. Huang, Z.
  Wen; arXiv:2603.01399), `chordiya2026lossless` (P. Chordiya; arXiv:2607.17283), `lee2026cast` (CAST; arXiv:2610.00321),
  `guo2026dynacore` (DynaCore; arXiv:2610.07443), optionally `koziev2026losslessness` (arXiv:2609.15504).
- Commented-out until the mentor decides: `yu2026benchmarking` (above).

## 3. Companion drafts (`paper_intro_methods_readable_2026-10-29.md`, `related_work_index_2026-10-29.md`)

- Rename "Vector unit | 128 lanes, INT6" (Table 1), the §II-B diagram label, and §I-C to "matrix-vector unit (MVU)"; say the
  chip also has a separate vector unit for nonlinear work.
- §I-D and §II-B: add that the scratchpad-to-array stream is byte-priced in 32-byte beats per row (NF4 1, INT6 2, BF16 4) and
  only the one-decoded-row-per-cycle fill is count-priced; add that the MVU has a single 32-byte weight channel (2 beats per
  128-lane NF4 pack), which is the "one open issue" §II-C already names.
- Abstract and Table 2 caption: "pre-RTL-calibration compiler estimates (snapshot 67a0e907; Llama-3.1-8B, 64 GB/s, 1K-token
  context)". The BF16 N=7 cell is 257.1 ms (profile_report.md), not TBD.
- §I-E "SD hardware": at least three ISSCC 2026 chips (add SMoLPU); label SPECTRA an FPGA architecture prototype; add Quasar,
  Chordiya, SMART, CAST, DynaCore where the index's §3-§5 tables apply.
- §I-F item 3: "modeled in the compiler cost model at equal weight bytes per cycle, not evaluated in silicon"; item 4:
  "intended to make SD output match", with the batch-shape and accumulation-order causes named beside the scale-group one.
- Reference [1] in both: "unpublished manuscript, 2026 (internal)"; never quote "84 chips / 35 LLM chips" in `main.tex` until
  the survey is citable. Reference [2]: resolve the OPTQ parenthetical as above.

## 4. Obsolescence scan (Sept 1 to Nov 3, 2026), after primary-source verification

| Contribution | Verdict | What changed and what to do |
|---|---|---|
| C1 two-path characterization (bytes vs rows; dispatch step; port-bound tie) | **Intact**, framing narrowed | Nothing prices verification by decoded rows through a fixed port or evaluates the vector-to-array dispatch. Must cite as adjacent: DynaCore (arXiv:2610.07443, Oct 5; output-stationary, PE-row occupancy, HBM serving; a different mechanism, verified), CAST (arXiv:2610.00321) and "Lossless but Not Free" (arXiv:2607.17283) as GPU/Apple kernel-boundary steps (cite-only), and the lab survey's N=1 finding once citable. Scope the fill law to datapaths that decode storage before the PEs (bit-serial and LUT designs such as FIGFLEX arXiv:2610.30480, FlexPosit MICRO 2026 remove it). |
| C2 regime map with acceptance | **Weakened in framing, content intact** | The N=1 column duplicates the survey's one-knob sweeps (precision, lanes, array, SRAM, DRAM, same toolchain, Llama-3.1-8B). Our delta is the N axis, the port axis, the count-priced term, and the acceptance join. Position against the survey's p.11 sentence that "the precise compute architecture is less important, as long as it can fully utilize the available DRAM bandwidth": true at N=1, our map shows where it stops being true. Tree sizers that consume a measured t(N) now also include EAGLE-4 (repo PDF, Oct 20; also sizes the verify count), CAST, Bastion. |
| C3 matched-resource remedies | **Weakened (most crowded)**, not preempted | Array-reshaping remedies for small-M weight delivery exist (DynaCore; LizTail arXiv:2610.16159; SISA arXiv:2603.29913); precision-split drafting exists on GPUs and non-systolic datapaths (BS-Spec arXiv:2610.22877, an HPCA 2027 submission draft; BitNest arXiv:2610.02800). None compares remedies at equal weight bytes per cycle or models an M-vector multicast MVU as the verification engine. SPECTRA reportedly models the weight load as an amortized charge; verify its text before writing "does not model fill cost". Frame remedy (c), INT8 on the array for verify rows, as ingest-motivated, not as precision-by-role. |
| C4 lossless contract | **Narrowed, conditional on M2** | Non-exactness of quantized greedy SD is now widely documented with causes other than scale groups: llama.cpp issue 25618 (open since July; maintainer CUDA diagnosis Oct 27: batch-width-dependent kernels, ~1 ULP), Koziev et al. (arXiv:2609.15504: a lossless-by-construction method matches its sequential BF16 trajectory on only ~45% of prompts, 100% in FP32), Li (arXiv:2610.03228), vLLM RFC 54506. C4 is claimable only if M2 adds a batch-shape control (route the N-row verify through the N=1 kernel path) and a fixed-order accumulation control and still shows the scale-group mechanism. Define lossless as token identity against sequential decoding at the same precision. Read the kernel section of arXiv:2610.39761 (WebGPU SD, Oct 29), which claims exact multi-token integer-kernel verification. |

Threats the scanners raised that verification downgraded: "the fill law is now published as a step on GPUs" (CAST shows one
unexplained +24% jump at n=128 on one GPU, BF16 only: cite-only); "precision-by-role is now published on accelerators" (the
statement it would remove does not exist in `main.tex`; BS-Spec and BitNest are GPU or non-systolic); the survey's
vector-unit limiter "transfers to Sphinx" (its 128-lane floor is about 61 Mcycles for Llama-3.1-8B, below the pinned 77 ms,
so it does not by itself push N=1 toward 125 ms; branch B still depends on the 32-byte MVU channel).

Internal items that are obsolete or at risk:
- Every latency in every draft is a pre-calibration cost-model estimate; M0 (rerun on upstream main db08440) has not run.
- Upstream commit 8f62613d (causal masked-tile skip in flash attention) may break the "chain costs the same as a tree"
  control; M0 must recheck it.
- The EAGLE-1 figures still in `CLAUDE.md` section 10 over-charge the drafter (5 forwards vs the official 4; corrected 2.74x
  BF16 / 1.63x quantized).
- The Sept 23 "both knobs or nothing" ingest probe was lost with its session scratchpad and is not reproducible evidence until
  M7 re-commits it.
- The related-work lists are stale as of this week: MICRO 2026 (Nov 2-4) has three fixed-design-point SD accelerators
  (EdgeXpert arXiv:2608.05303; CrossSpec; ResSpec, titles only), and ISSCC 2026 SMoLPU is missing.

Baselines: EAGLE-3 remains the Llama-3.1-8B tree baseline (no drafter released Sept 1 to Nov 3 ships a Llama-3.1-8B
checkpoint; EAGLE-4 covers Qwen3.8-27B, Nemotron-3.5, Gemma-4-E2B). Independent EAGLE-3 re-measurements on public
checkpoints reach 3.1-3.5 accepted tokens on MT-Bench (arXiv:2602.23881), consistent with ours. Quantized-target acceptance
is unmeasured on every platform found; M4's quantized arm stays oracle replay until M2 passes.

## 5. Decisions only you and the mentor can make

1. Cite the unpublished survey (IEEE "unpublished" form) or keep it out and hedge paragraph 2 as a hypothesis?
2. Venue: `main.tex` is a JSSC-style journal intro; the plan targets ISLPED 2027, MICRO 2027, or HPCA 2028, where a
   motivating figure and a one-sentence insight are expected instead of the survey's methodology template. Decide before
   polishing further.
3. Title: keep, or rename keeping "Speculative Decoding".
4. Apply the must-fix edits now, or after M0 (several sentences will be rewritten once the calibrated numbers exist either way).
