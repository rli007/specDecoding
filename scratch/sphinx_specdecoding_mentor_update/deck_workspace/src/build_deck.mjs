import {
  Presentation,
  PresentationFile,
  row,
  column,
  grid,
  panel,
  text,
  image,
  shape,
  chart,
  rule,
  fill,
  hug,
  fixed,
  wrap,
  grow,
  fr,
  auto,
} from "@oai/artifact-tool";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const W = 1920;
const H = 1080;

const C = {
  canvas: "#F7F3ED",
  paper: "#FFFDF9",
  ink: "#261C1A",
  muted: "#6E625E",
  faint: "#A89D95",
  rule: "#D8CFC5",
  red: "#981918",
  redDeep: "#641112",
  redPale: "#F1D9D4",
  teal: "#1D7A78",
  tealPale: "#D7E9E5",
  terra: "#C75A43",
  terraPale: "#F1DAD2",
  gold: "#D6A53A",
  violet: "#6C5AA7",
  violetPale: "#E5E0F1",
  white: "#FFFFFF",
  charcoal: "#2C2A29",
};

const F = {
  display: "Georgia",
  body: "Helvetica Neue",
  mono: "Menlo",
};

const A = {
  accelerator: "scratch/assets/sphinx_specdecoding_mentor_update/sphinx_accelerator.jpg",
  quant: "scratch/assets/sphinx_specdecoding_mentor_update/nf4_codebook.jpg",
  kv: "scratch/assets/sphinx_specdecoding_mentor_update/kv_cache_distribution.jpg",
};

const p = Presentation.create({ slideSize: { width: W, height: H } });

function tx(value, name, size = 26, color = C.ink, options = {}) {
  return text(value, {
    name,
    width: options.width ?? fill,
    height: options.height ?? hug,
    style: {
      fontFamily: options.fontFamily ?? F.body,
      fontSize: size,
      color,
      bold: options.bold ?? false,
      italic: options.italic ?? false,
      alignment: options.alignment ?? "left",
      verticalAlignment: options.verticalAlignment ?? "middle",
      lineSpacing: options.lineSpacing,
    },
    columnSpan: options.columnSpan,
    rowSpan: options.rowSpan,
  });
}

function rich(parts, name, size = 26, options = {}) {
  return text([parts.map((part) => ({
    run: part.text,
    textStyle: {
      fontFamily: part.fontFamily ?? options.fontFamily ?? F.body,
      color: part.color ?? options.color ?? C.ink,
      bold: part.bold ?? false,
      italic: part.italic ?? false,
    },
  }))], {
    name,
    width: options.width ?? fill,
    height: options.height ?? hug,
    style: {
      fontFamily: options.fontFamily ?? F.body,
      fontSize: size,
      color: options.color ?? C.ink,
      alignment: options.alignment ?? "left",
      verticalAlignment: options.verticalAlignment ?? "middle",
    },
    columnSpan: options.columnSpan,
    rowSpan: options.rowSpan,
  });
}

function sourceFooter(source, pageNo) {
  return row({ name: `footer-${pageNo}`, width: fill, height: hug, justify: "between", align: "end", gap: 30 }, [
    tx(source, `source-${pageNo}`, 12, C.muted, { width: wrap(1420) }),
    tx(String(pageNo).padStart(2, "0"), `page-${pageNo}`, 14, C.red, { width: fixed(50), fontFamily: F.mono, alignment: "right" }),
  ]);
}

function titleStack(title, subtitle, evidence, pageNo) {
  return column({ name: `title-stack-${pageNo}`, width: fill, height: hug, gap: 12 }, [
    tx(evidence.toUpperCase(), `evidence-${pageNo}`, 15, C.red, { fontFamily: F.mono, bold: true }),
    tx(title, `slide-title-${pageNo}`, 50, C.ink, { fontFamily: F.display, bold: true }),
    tx(subtitle, `slide-subtitle-${pageNo}`, 23, C.muted, { width: wrap(1500) }),
  ]);
}

function addContentSlide({ title, subtitle, evidence, body, source, notes, background = C.canvas }) {
  const slide = p.slides.add();
  slide.background.fill = background;
  const pageNo = slide.index + 1;
  slide.compose(
    grid({
      name: `slide-root-${pageNo}`,
      width: fill,
      height: fill,
      columns: [fixed(10), fr(1)],
      rows: [auto, fr(1), auto],
      columnGap: 36,
      rowGap: 30,
      padding: { x: 86, y: 58 },
    }, [
      shape({ name: `red-spine-${pageNo}`, width: fill, height: fill, rowSpan: 3, fill: C.red }),
      titleStack(title, subtitle, evidence, pageNo),
      body,
      sourceFooter(source, pageNo),
    ]),
    { frame: { left: 0, top: 0, width: W, height: H }, baseUnit: 8 },
  );
  slide.speakerNotes.setText(notes);
  return slide;
}

function metric(value, label, name, color = C.ink, note = "") {
  return column({ name, width: fill, height: hug, gap: 4 }, [
    tx(value, `${name}-value`, 50, color, { fontFamily: F.display, bold: true }),
    tx(label, `${name}-label`, 18, C.ink, { bold: true }),
    ...(note ? [tx(note, `${name}-note`, 15, C.muted)] : []),
  ]);
}

function arrow(name) {
  return tx("→", name, 34, C.red, { width: fixed(42), alignment: "center", fontFamily: F.display });
}

function experimentCell(title, status, detail, name, fillColor, titleColor) {
  return panel({ name, width: fill, height: fill, padding: { x: 24, y: 20 }, fill: fillColor, line: { color: C.rule, width: 1 } },
    column({ width: fill, height: fill, gap: 9, justify: "center" }, [
      tx(title, `${name}-title`, 25, titleColor, { bold: true }),
      tx(status.toUpperCase(), `${name}-status`, 13, titleColor, { fontFamily: F.mono, bold: true }),
      tx(detail, `${name}-detail`, 17, C.muted),
    ]),
  );
}

function flowStage(n, title, detail, name, accent = C.red) {
  return column({ name, width: grow(1), height: fill, gap: 12, justify: "center" }, [
    tx(String(n).padStart(2, "0"), `${name}-number`, 18, accent, { fontFamily: F.mono, bold: true }),
    rule({ name: `${name}-rule`, width: fill, stroke: accent, weight: 3 }),
    tx(title, `${name}-title`, 26, C.ink, { bold: true }),
    tx(detail, `${name}-detail`, 17, C.muted),
  ]);
}

// Slide 1 — dedicated cover.
{
  const slide = p.slides.add();
  slide.background.fill = C.redDeep;
  slide.compose(
    grid({
      name: "cover-root",
      width: fill,
      height: fill,
      columns: [fr(1.2), fr(0.8)],
      rows: [fr(1), auto],
      columnGap: 70,
      padding: { x: 100, y: 82 },
    }, [
      column({ name: "cover-type-lockup", width: fill, height: fill, gap: 22, justify: "center" }, [
        tx("SPHINX × SPECULATIVE DECODING", "cover-eyebrow", 17, C.gold, { fontFamily: F.mono, bold: true }),
        tx("Where the\nspeedup comes from", "cover-title", 72, C.white, { fontFamily: F.display, bold: true }),
        tx("Vicuna + Medusa, then matched-scope Llama target + draft", "cover-promise", 27, "#F3DCD7", { width: wrap(850) }),
      ]),
      column({ name: "cover-number", width: fill, height: fill, gap: 8, justify: "center", align: "end" }, [
        tx("2.61×", "cover-metric", 112, C.white, { fontFamily: F.display, bold: true, alignment: "right" }),
        tx("modeled BF16 speedup", "cover-metric-label", 25, C.gold, { fontFamily: F.mono, bold: true, alignment: "right" }),
        tx("Llama-3.1-8B + 1B draft · K=5", "cover-metric-context", 20, "#F3DCD7", { alignment: "right" }),
      ]),
      row({ name: "cover-meta", width: fill, height: hug, justify: "between", align: "end", columnSpan: 2 }, [
        tx("Mentor update", "cover-meta-left", 16, "#F3DCD7", { fontFamily: F.mono }),
        tx("14 AUG 2026", "cover-date", 16, "#F3DCD7", { fontFamily: F.mono, alignment: "right" }),
      ]),
    ]),
    { frame: { left: 0, top: 0, width: W, height: H }, baseUnit: 8 },
  );
  slide.speakerNotes.setText(
    "Open with the strongest relative result, not the largest raw throughput. The 2.61x BF16 speedup is standard speculative decoding for Meta-Llama-3.1-8B with a Llama-3.2-1B draft at K=5. It combines affine Voyager target and draft schedules with FP16 GPU-measured greedy acceptance. It is not RTL or chip timing. The deck separates directly compiled graphs, affine estimates, GPU measurements, and projections.",
  );
}

// Slide 2 — experiment matrix.
addContentSlide({
  title: "Four paths, four evidence levels",
  subtitle: "The comparison is only useful if each cell carries its provenance.",
  evidence: "Experiment matrix",
  body: grid({
    name: "experiment-matrix",
    width: fill,
    height: fill,
    columns: [fixed(190), fr(1), fr(1)],
    rows: [fixed(64), fr(1), fr(1)],
    columnGap: 12,
    rowGap: 12,
  }, [
    tx("", "matrix-corner", 16),
    tx("BF16", "matrix-bf16-header", 22, C.terra, { fontFamily: F.mono, bold: true, alignment: "center" }),
    tx("SPHINX QUANT", "matrix-quant-header", 22, C.teal, { fontFamily: F.mono, bold: true, alignment: "center" }),
    tx("NORMAL", "matrix-normal-row", 18, C.muted, { fontFamily: F.mono, bold: true }),
    experimentCell("Vicuna normal", "Directly compiled", "Complete 32-layer HF decode graph", "cell-normal-bf16", C.terraPale, C.terra),
    experimentCell("Vicuna normal", "Affine estimate", "1-/2-layer wrapper; scope mismatch vs BF16", "cell-normal-quant", C.tealPale, C.teal),
    tx("MEDUSA", "matrix-medusa-row", 18, C.muted, { fontFamily: F.mono, bold: true }),
    experimentCell("Vicuna + 5 heads", "Projected throughput", "Affine target + direct heads + measured acceptance", "cell-medusa-bf16", "#F6E9E4", C.terra),
    experimentCell("Vicuna + 5 heads", "Projected throughput", "Affine target + direct heads + FP16 acceptance", "cell-medusa-quant", "#E6F1EE", C.teal),
  ]),
  source: "Sources: Voyager artifacts; FP16 greedy MT-Bench acceptance on Modal GPU.",
  notes: "Walk left to right, top to bottom. The BF16 normal baseline is the only complete 32-layer target graph directly compiled as one unit. Medusa target points and all quantized targets use the affine one-/two-layer method. The five-head stack is directly compiled as a component. Throughput always combines a static schedule with measured acceptance; quantized throughput is projected because quantized acceptance has not been measured.",
});

// Slide 3 — hardware.
addContentSlide({
  title: "Why width matters on Sphinx",
  subtitle: "Batch-one decode uses the vector path; multi-node verification can reuse weights across the 64×64 array.",
  evidence: "Presentation-stated hardware + mapped assumptions",
  body: grid({
    name: "hardware-body",
    width: fill,
    height: fill,
    columns: [fr(1.45), fr(0.55)],
    rows: [fr(1)],
    columnGap: 46,
  }, [
    image({ name: "sphinx-architecture", path: A.accelerator, width: fill, height: fill, fit: "contain", alt: "Sphinx accelerator architecture block diagram" }),
    column({ name: "hardware-metrics", width: fill, height: fill, gap: 22, justify: "center" }, [
      metric("64×64", "MXINT6 systolic array", "hw-array", C.red),
      rule({ name: "hw-rule-1", width: fill, stroke: C.rule, weight: 2 }),
      metric("128", "vector MAC lanes", "hw-vector", C.teal),
      rule({ name: "hw-rule-2", width: fill, stroke: C.rule, weight: 2 }),
      metric("2 MiB", "general scratchpad", "hw-scratch", C.ink),
      rule({ name: "hw-rule-3", width: fill, stroke: C.rule, weight: 2 }),
      metric("1 GHz", "modeled clock", "hw-clock", C.gold, "1 cycle = 1 ns"),
    ]),
  ]),
  source: "Source figure: Sphinx Presentation, slide 7. DRAM 64 GB/s and 100 ns are modeling assumptions.",
  notes: "Use the architecture image as the physical anchor. N=1 has all leading dimensions equal to one, so Voyager classifies the large linears as GEMV and uses the 128-lane vector path. Any N greater than one is matrix-shaped and can use the 64×64 array; N=4 is simply the first sampled point, not a hardware threshold. At N=64, a position tile can fill 64 rows and reuse streamed weights across candidates.",
});

// Slide 4 — compiler pipeline.
addContentSlide({
  title: "How Voyager builds a clock",
  subtitle: "It schedules a fixed-shape graph on modeled matrix, vector, DRAM, and control resources—it does not time PyTorch on the Mac.",
  evidence: "Verified code path · Voyager 2fc1428b",
  body: column({ name: "pipeline-body", width: fill, height: fill, gap: 40, justify: "center" }, [
    row({ name: "pipeline-stages", width: fill, height: fixed(260), gap: 18, align: "center" }, [
      flowStage(1, "Define", "HF + PyTorch fixed decode step", "flow-define"), arrow("arrow-1"),
      flowStage(2, "Export", "torch.export → ATen FX graph", "flow-export"), arrow("arrow-2"),
      flowStage(3, "Quantize", "PT2E observers, scales, packed formats", "flow-quant", C.teal), arrow("arrow-3"),
      flowStage(4, "Transform", "pad, layout, fuse, deduplicate", "flow-transform"), arrow("arrow-4"),
      flowStage(5, "Tile", "Interstellar + GEMV search", "flow-tile"), arrow("arrow-5"),
      flowStage(6, "Schedule", "DMA, waits, compute, stores", "flow-schedule"),
    ]),
    rule({ name: "pipeline-separator", width: fill, stroke: C.rule, weight: 2 }),
    rich([
      { text: "Critical path = ", bold: true, color: C.ink },
      { text: "latest resource completion", bold: true, color: C.red },
      { text: " — not the sum of every operation and transfer.", color: C.muted },
    ], "critical-path-callout", 30),
    row({ name: "physical-flow", width: fill, height: hug, gap: 14, align: "center" }, [
      tx("DRAM", "physical-dram", 21, C.ink, { fontFamily: F.mono, bold: true, width: fixed(120) }), arrow("physical-arrow-1"),
      tx("2 MiB scratchpad", "physical-l2", 21, C.ink, { fontFamily: F.mono, bold: true, width: fixed(260) }), arrow("physical-arrow-2"),
      tx("local buffers", "physical-local", 21, C.ink, { fontFamily: F.mono, bold: true, width: fixed(210) }), arrow("physical-arrow-3"),
      tx("64×64 MU / 128-lane MVU", "physical-compute", 21, C.red, { fontFamily: F.mono, bold: true, width: fixed(400) }), arrow("physical-arrow-4"),
      tx("store", "physical-store", 21, C.ink, { fontFamily: F.mono, bold: true, width: fixed(110) }),
    ]),
  ]),
  source: "Code: export_utils.py → transform/tiler.py → bufferize → reporting/scheduler.py.",
  notes: "Explain the software packages in order. Hugging Face and ordinary PyTorch define one fixed step. torch.export lowers module calls to ATen operations and specializes shapes. PT2E inserts the requested Sphinx formats. Voyager transforms the graph and Interstellar searches legal tilings. Bufferization makes asynchronous loads, waits, compute, and stores explicit. The scheduler tracks four resource timelines, so DMA can overlap compute; the last finishing event is the reported cycle count.",
});

// Slide 5 — arithmetic and efficiency.
addContentSlide({
  title: "From cycles to latency",
  subtitle: "At 1 GHz, one million scheduled cycles is one millisecond; Medusa adds components, then divides by accepted tokens.",
  evidence: "Worked examples",
  body: grid({
    name: "arithmetic-body",
    width: fill,
    height: fill,
    columns: [fr(1), fr(1)],
    rows: [fr(1)],
    columnGap: 70,
  }, [
    column({ name: "arith-quant", width: fill, height: fill, gap: 18, justify: "center" }, [
      tx("QUANTIZED MEDUSA · N=64", "arith-quant-label", 17, C.teal, { fontFamily: F.mono, bold: true }),
      tx("6.652 + 31 × (11.182 − 6.652)", "arith-formula", 28, C.ink, { fontFamily: F.mono, bold: true }),
      rich([{ text: "= 147.071 ms", bold: true, color: C.teal }, { text: " target", color: C.muted }], "arith-target-result", 30),
      rich([{ text: "+ 6.281 ms", bold: true, color: C.teal }, { text: " five P=1 heads", color: C.muted }], "arith-head-result", 30),
      rule({ name: "arith-sum-rule", width: fill, stroke: C.teal, weight: 3 }),
      tx("153.352 ms / 2.4039 = 63.792 ms/token", "arith-token", 26, C.ink, { fontFamily: F.mono, bold: true }),
      tx("→ 15.676 projected tok/s", "arith-throughput", 35, C.teal, { fontFamily: F.display, bold: true }),
    ]),
    column({ name: "arith-sol", width: fill, height: fill, gap: 22, justify: "center" }, [
      tx("SPEED-OF-LIGHT CHECK", "sol-label", 17, C.gold, { fontFamily: F.mono, bold: true }),
      tx("memory floor = bytes / 64 GB/s", "sol-formula", 27, C.ink, { fontFamily: F.mono, bold: true }),
      row({ name: "sol-bf16-row", width: fill, height: hug, gap: 28 }, [
        metric("212.108", "BF16 floor, ms", "sol-bf16-floor", C.terra),
        metric("219.623", "scheduled, ms", "sol-bf16-scheduled", C.terra),
        metric("96.6%", "whole-step efficiency", "sol-bf16-eff", C.terra),
      ]),
      rule({ name: "sol-rule", width: fill, stroke: C.rule, weight: 2 }),
      row({ name: "sol-quant-row", width: fill, height: hug, gap: 28 }, [
        metric("67.087", "quant floor, ms", "sol-q-floor", C.teal),
        metric("74.003", "scheduled, ms", "sol-q-scheduled", C.teal),
        metric("90.7%", "whole-step efficiency", "sol-q-eff", C.teal),
      ]),
      tx("Efficiency is a schedule-level lower-bound ratio—not literal array occupancy.", "sol-caveat", 18, C.muted, { italic: true }),
    ]),
  ]),
  source: "Voyager schedule cycles; affine target formula; measured FP16 acceptance for N=64.",
  notes: "For the affine estimate, result_L1 includes fixed work such as lm_head, while L2 minus L1 isolates one incremental decoder layer. Multiply that incremental layer by 31 and add the one-layer result. Then add the full five-head schedule. Finally divide by tokens per step from the GPU run. On the right, explain that speed of light is max of memory and compute lower bounds under ideal overlap; the shown ratios are schedule efficiency, not utilization of one unit.",
});

// Slide 6 — four-path throughput.
addContentSlide({
  title: "Four paths, one throughput comparison",
  subtitle: "Quantization is the largest modeled lever; Medusa adds a smaller but still meaningful gain on top.",
  evidence: "Modeled + measured → projected",
  body: grid({
    name: "four-path-body",
    width: fill,
    height: fill,
    columns: [fr(1.55), fr(0.45)],
    rows: [fr(1)],
    columnGap: 44,
  }, [
    chart({
      name: "four-path-chart",
      chartType: "bar",
      width: fill,
      height: fill,
      config: {
        categories: ["Output throughput"],
        series: [
          { name: "BF16 normal", values: [4.553], fill: C.terra, line: { color: C.terra } },
          { name: "BF16 Medusa N=64", values: [8.953], fill: "#E18A6C", line: { color: "#E18A6C" } },
          { name: "Quant normal", values: [13.513], fill: C.teal, line: { color: C.teal } },
          { name: "Quant Medusa N=32", values: [16.060], fill: "#3FA39A", line: { color: "#3FA39A" } },
        ],
        title: "Projected output throughput (tokens/s)",
        legend: { visible: true, position: "bottom" },
        barOptions: { direction: "column", grouping: "clustered", gapWidth: 70 },
        dataLabels: { visible: true, position: "outsideEnd", numberFormatCode: "0.0" },
        yAxis: { minimumScale: 0, maximumScale: 18, majorUnit: 3, title: { text: "tokens/s" }, majorGridlines: { visible: true, color: C.rule } },
        xAxis: { title: { text: "configuration" } },
        chartAreaFill: C.canvas,
        plotAreaFill: C.canvas,
      },
    }),
    column({ name: "four-path-context", width: fill, height: fill, gap: 22, justify: "center" }, [
      image({ name: "quant-codebook", path: A.quant, width: fill, height: fixed(210), fit: "contain", alt: "Normal-distribution codebook quantization diagram from Sphinx presentation" }),
      metric("2.97×", "normal-step reduction", "four-path-quant-speedup", C.teal, "219.623 → 74.003 ms"),
      rule({ name: "four-path-rule-1", width: fill, stroke: C.rule, weight: 2 }),
      metric("1.97×", "BF16 Medusa vs BF16 normal", "four-path-bf16-medusa", C.terra, "best sampled: N=64"),
      rule({ name: "four-path-rule-2", width: fill, stroke: C.rule, weight: 2 }),
      metric("1.19×", "quant Medusa vs quant normal", "four-path-quant-medusa", C.teal, "best projected: N=32"),
    ]),
  ]),
  source: "Vicuna-7B, context 512, BF16 KV. Medusa acceptance measured in FP16; quantized acceptance projected.",
  notes: "Lead with the ranking, not false precision. BF16 normal is 4.553 tokens/s. BF16 Medusa peaks at 8.953 tokens/s at N=64, about 1.97x. The provisional quantized normal estimate is 13.513 tokens/s, and quantized Medusa peaks at 16.060 projected tokens/s at N=32, about 1.19x above that quantized baseline. Quantization and speculation do not multiply independently because quantization removes weight-streaming slack.",
});

// Slide 7 — acceptance-adjusted sweep.
addContentSlide({
  title: "Acceptance must outrun step cost",
  subtitle: "More candidates raise decoded tokens per step—but the best throughput occurs where that gain still beats verification latency.",
  evidence: "Acceptance measured · throughput projected",
  body: grid({
    name: "acceptance-body",
    width: fill,
    height: fill,
    columns: [fr(1.42), fr(0.58)],
    rows: [fr(1)],
    columnGap: 46,
  }, [
    chart({
      name: "acceptance-chart",
      chartType: "line",
      width: fill,
      height: fill,
      config: {
        categories: ["4", "8", "16", "32", "64"],
        series: [
          { name: "BF16 Medusa", values: [7.128, 7.762, 8.317, 8.941, 8.953], line: { color: C.terra, width: 4 }, marker: { visible: true, size: 9, fill: C.terra } },
          { name: "Quantized Medusa", values: [13.232, 14.340, 15.218, 16.060, 15.676], line: { color: C.teal, width: 4 }, marker: { visible: true, size: 9, fill: C.teal } },
        ],
        title: "Acceptance-adjusted throughput",
        legend: { visible: true, position: "bottom" },
        dataLabels: { visible: true, position: "above", numberFormatCode: "0.0" },
        yAxis: { minimumScale: 6, maximumScale: 17, majorUnit: 2, title: { text: "tokens/s" }, majorGridlines: { visible: true, color: C.rule } },
        xAxis: { title: { text: "verified tree nodes N" } },
        chartAreaFill: C.canvas,
        plotAreaFill: C.canvas,
      },
    }),
    column({ name: "acceptance-proof", width: fill, height: fill, gap: 18, justify: "center" }, [
      tx("FP16 GREEDY MT-BENCH", "acceptance-source-label", 16, C.gold, { fontFamily: F.mono, bold: true }),
      metric("1.7436", "tokens/step · N=4", "accept-n4", C.ink, "9,126 tokens / 5,234 steps"),
      rule({ name: "accept-rule-1", width: fill, stroke: C.rule, weight: 2 }),
      metric("2.2817", "tokens/step · N=32", "accept-n32", C.teal, "9,186 / 4,026"),
      rule({ name: "accept-rule-2", width: fill, stroke: C.rule, weight: 2 }),
      metric("2.4039", "tokens/step · N=64", "accept-n64", C.terra, "9,070 / 3,773"),
      tx("N=32 wins after quantization because its lower step cost outweighs N=64’s extra acceptance.", "acceptance-takeaway", 21, C.ink, { bold: true }),
    ]),
  ]),
  source: "Raw acceptance: run_logs/modal/gpu_suite_limit20/medusa_tree{N}.steps.csv.",
  notes: "Define tokens per step as total appended decoded tokens divided by Medusa steps. These values are device-independent for greedy acceptance but were measured with FP16 weights on a GPU. BF16 throughput continues to improve slightly through N=64. In the quantized projection, N=32 wins because step latency rises faster than acceptance after that point. Quantized acceptance could change, so the teal curve is explicitly provisional.",
});

// Slide 8 — knee.
addContentSlide({
  title: "The tree-width knee is real",
  subtitle: "N=64 fills one position tile; N=96 requires another partially occupied block and adds attention and activation work.",
  evidence: "Affine Sphinx-quantized target + direct heads",
  body: grid({
    name: "knee-body",
    width: fill,
    height: fill,
    columns: [fr(1.48), fr(0.52)],
    rows: [fr(1)],
    columnGap: 48,
  }, [
    chart({
      name: "knee-chart",
      chartType: "line",
      width: fill,
      height: fill,
      config: {
        categories: ["4", "8", "16", "32", "64", "96", "120", "128"],
        series: [{ name: "Quantized Medusa step", values: [131.772, 133.255, 136.207, 142.073, 153.352, 213.591, 260.838, 276.634], line: { color: C.teal, width: 5 }, marker: { visible: true, size: 9, fill: C.teal } }],
        title: "Static Medusa step latency",
        legend: { visible: false },
        dataLabels: { visible: false },
        yAxis: { minimumScale: 120, maximumScale: 300, majorUnit: 30, title: { text: "milliseconds" }, majorGridlines: { visible: true, color: C.rule } },
        xAxis: { title: { text: "verified tree nodes N" } },
        chartAreaFill: C.canvas,
        plotAreaFill: C.canvas,
      },
    }),
    column({ name: "knee-annotations", width: fill, height: fill, gap: 24, justify: "center" }, [
      metric("+39%", "N=64 → N=96 step cost", "knee-jump", C.red, "153.352 → 213.591 ms"),
      rule({ name: "knee-rule-1", width: fill, stroke: C.rule, weight: 2 }),
      rich([{ text: "N=1", bold: true, color: C.terra }, { text: " → GEMV / 128 lanes", color: C.muted }], "knee-gemv", 22),
      rich([{ text: "N>1", bold: true, color: C.teal }, { text: " → GEMM / 64×64 array", color: C.muted }], "knee-gemm", 22),
      tx("N=4 is only the first non-one sampled point—not a hardware threshold.", "knee-classification-note", 18, C.muted, { italic: true }),
      rule({ name: "knee-rule-2", width: fill, stroke: C.rule, weight: 2 }),
      tx("Physical cost still includes input traffic, array fill/skew, drains, attention, and output movement.", "knee-cost-note", 20, C.ink, { bold: true }),
    ]),
  ]),
  source: "Selected N sweep, context 512. Tree attention is a dense shape-equivalent proxy; no sparsity credit.",
  notes: "Clarify what is inferred versus directly observed. The observed latency curve has a clear jump from N=64 to N=96. The physical explanation consistent with Voyager’s mapping is a second 64-row block that is only partially occupied at N=96, plus additional attention and activation traffic. The exact jump is the sum of per-operation tiling choices, not one global rule. N=128 fills two row blocks but still does twice the position work.",
});

// Slide 9 — standard speculative Llama results.
addContentSlide({
  title: "Standard speculation has the clearest relative win",
  subtitle: "Meta-Llama-3.1-8B target + Llama-3.2-1B draft, K=5, greedy decode, context 512.",
  evidence: "FP16 acceptance measured · Sphinx latency modeled",
  body: grid({
    name: "llama-results-body",
    width: fill,
    height: fill,
    columns: [fr(1.48), fr(0.52)],
    rows: [fr(1)],
    columnGap: 46,
  }, [
    chart({
      name: "llama-throughput-chart",
      chartType: "bar",
      width: fill,
      height: fill,
      config: {
        categories: ["Output throughput"],
        series: [
          { name: "BF16 normal", values: [4.020], fill: C.terra, line: { color: C.terra } },
          { name: "BF16 standard spec", values: [10.473], fill: "#E18A6C", line: { color: "#E18A6C" } },
          { name: "Quant normal", values: [14.507], fill: C.teal, line: { color: C.teal } },
          { name: "Quant standard spec", values: [25.249], fill: "#3FA39A", line: { color: "#3FA39A" } },
        ],
        title: "Compiler latency × measured acceptance (tokens/s)",
        legend: { visible: true, position: "bottom" },
        barOptions: { direction: "column", grouping: "clustered", gapWidth: 70 },
        dataLabels: { visible: true, position: "outsideEnd", numberFormatCode: "0.0" },
        yAxis: { minimumScale: 0, maximumScale: 28, majorUnit: 4, title: { text: "tokens/s" }, majorGridlines: { visible: true, color: C.rule } },
        xAxis: { title: { text: "configuration" } },
        chartAreaFill: C.canvas,
        plotAreaFill: C.canvas,
      },
    }),
    column({ name: "llama-results-proof", width: fill, height: fill, gap: 16, justify: "center" }, [
      tx("20 PROMPTS · 4,267 STEPS", "llama-acceptance-source", 15, C.gold, { fontFamily: F.mono, bold: true }),
      metric("4.80", "output tokens / step", "llama-tokens-step", C.ink, "FP16 GPU measured"),
      rule({ name: "llama-rule-1", width: fill, stroke: C.rule, weight: 2 }),
      metric("2.61×", "BF16 speedup", "llama-bf16-speedup", C.terra, "248.785 → 95.483 ms/token"),
      rule({ name: "llama-rule-2", width: fill, stroke: C.rule, weight: 2 }),
      metric("1.74×", "quantized speedup", "llama-quant-speedup", C.teal, "68.930 → 39.606 ms/token"),
      tx("avg step = one target verify + 4.968 × one-token draft", "llama-cost-formula", 17, C.muted, { fontFamily: F.mono, italic: true }),
    ]),
  ]),
  source: "Matched post-embedding scope; BF16 KV; 1 GHz, 64 GB/s. Quant acceptance projected; dynamic accept/KV/controller omitted.",
  notes: "Walk the arithmetic once. The FP16 GPU trace has 20 prompts, 4,267 speculative steps, 20,480 appended tokens, and 21,197 draft calls: 4.7996 output tokens and 4.9677 draft calls per step. For BF16, the N=1 target baseline is 248.785 ms, the weighted speculative step is 458.283 ms after adding the separate 42.244 ms one-token draft calls, and 458.283 / 4.7996 = 95.483 ms per output token, or 10.473 tokens/s and 2.606x. For Sphinx quantization, the matched-scope baseline is 68.930 ms, the average step is 190.094 ms with a 12.541 ms draft call, and the result is 39.606 ms per output token, 25.249 tokens/s, and 1.740x. The break-even requirements are 1.842 and 2.758 tokens per step, both below the measured 4.800. Quantized acceptance is still projected from FP16, KV bytes report zero, and accept/reject, cache compaction, embeddings, prefill, and controller costs are omitted.",
});

// Slide 10 — recommendation.
addContentSlide({
  title: "Standard speculation now leads the projection",
  subtitle: "Rank relative gains within each model family; raw Vicuna and Llama tokens/s are not directly comparable.",
  evidence: "Current decision read",
  body: column({ name: "recommendation-body", width: fill, height: fill, gap: 22, justify: "center" }, [
    row({ name: "rec-1", width: fill, height: hug, gap: 32, align: "center" }, [
      tx("01", "rec-1-num", 54, C.terra, { fontFamily: F.display, bold: true, width: fixed(90) }),
      column({ width: fill, height: hug, gap: 6 }, [
        tx("Reproduce BF16 Llama standard speculation", "rec-1-title", 34, C.ink, { bold: true }),
        tx("Strongest relative gain with measured acceptance: 4.020 → 10.473 tok/s after pricing the separate 1B draft.", "rec-1-copy", 23, C.muted),
      ]),
      tx("2.61×", "rec-1-metric", 48, C.terra, { fontFamily: F.display, bold: true, width: fixed(170), alignment: "right" }),
    ]),
    rule({ name: "rec-rule-1", width: fill, stroke: C.rule, weight: 2 }),
    row({ name: "rec-2", width: fill, height: hug, gap: 32, align: "center" }, [
      tx("02", "rec-2-num", 54, C.teal, { fontFamily: F.display, bold: true, width: fixed(90) }),
      column({ width: fill, height: hug, gap: 6 }, [
        tx("Quantize target + draft after fixing KV accounting", "rec-2-title", 34, C.ink, { bold: true }),
        tx("Highest raw projection is 25.249 tok/s, 1.74x its matched quantized baseline; quantized acceptance still needs measurement.", "rec-2-copy", 23, C.muted),
      ]),
      tx("1.74×", "rec-2-metric", 48, C.teal, { fontFamily: F.display, bold: true, width: fixed(170), alignment: "right" }),
    ]),
    rule({ name: "rec-rule-2", width: fill, stroke: C.rule, weight: 2 }),
    row({ name: "rec-3", width: fill, height: hug, gap: 32, align: "center" }, [
      tx("03", "rec-3-num", 54, C.violet, { fontFamily: F.display, bold: true, width: fixed(90) }),
      column({ width: fill, height: hug, gap: 6 }, [
        tx("Keep Medusa as the no-draft-model alternative", "rec-3-title", 34, C.ink, { bold: true }),
        tx("Vicuna BF16 N=64 remains a 1.97x projection; quantify P=1 gather and dynamic tree costs before choosing it.", "rec-3-copy", 23, C.muted),
      ]),
      tx("1.97×", "rec-3-metric", 48, C.violet, { fontFamily: F.display, bold: true, width: fixed(170), alignment: "right" }),
    ]),
  ]),
  source: "All speculative throughput is modeled. Compare speedups within each model/baseline pair, not raw throughput across models.",
  notes: "The recommendation is sequencing, not a hardware claim. Standard speculative decoding is now the strongest relative result because its FP16 acceptance is high enough to pay for nearly five 1B draft calls per step. The quantized Llama projection has the highest absolute throughput in this deck, but only relative speedup is comparable because Llama and Vicuna are different models. Fix KV accounting and measure quantized acceptance before treating 25.249 tokens/s as a decision point. Retain Medusa as an architecturally attractive option when storing or scheduling a separate draft model is undesirable.",
});

// Slide 11 — caveats table.
addContentSlide({
  title: "What the numbers do—and don’t—claim",
  subtitle: "The result is useful for prioritization because its uncertainty is visible, not because every layer is already silicon-accurate.",
  evidence: "Evidence ledger",
  body: grid({
    name: "caveat-table",
    width: fill,
    height: fill,
    columns: [fixed(250), fixed(300), fr(1)],
    rows: [fixed(56), fr(1), fr(1), fr(1), fr(1)],
    columnGap: 2,
    rowGap: 2,
  }, [
    panel({ name: "cav-h1", fill: C.redDeep, padding: { x: 18, y: 12 } }, tx("LAYER", "cav-h1-text", 17, C.white, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-h2", fill: C.redDeep, padding: { x: 18, y: 12 } }, tx("STATUS", "cav-h2-text", 17, C.white, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-h3", fill: C.redDeep, padding: { x: 18, y: 12 } }, tx("WHAT CAN MOVE THE ANSWER", "cav-h3-text", 17, C.white, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-r1a", fill: C.paper, padding: 18 }, tx("Graph scope", "cav-r1a-text", 21, C.ink, { bold: true })),
    panel({ name: "cav-r1b", fill: C.gold, padding: 18 }, tx("Mixed scopes", "cav-r1b-text", 18, C.redDeep, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-r1c", fill: C.paper, padding: 18 }, tx("Vicuna quant is unmatched; the Llama sweep is matched post-embedding, with embedding lookup omitted in both.", "cav-r1c-text", 19, C.muted)),
    panel({ name: "cav-r2a", fill: C.paper, padding: 18 }, tx("Target timing", "cav-r2a-text", 21, C.ink, { bold: true })),
    panel({ name: "cav-r2b", fill: C.violetPale, padding: 18 }, tx("Extrapolated", "cav-r2b-text", 18, C.violet, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-r2c", fill: C.paper, padding: 18 }, tx("Most target points use L1 + 31×(L2−L1); cross-layer overlap and reuse are not scheduled.", "cav-r2c-text", 19, C.muted)),
    panel({ name: "cav-r3a", fill: C.paper, padding: 18 }, tx("KV + dynamic work", "cav-r3a-text", 21, C.ink, { bold: true })),
    panel({ name: "cav-r3b", fill: C.redPale, padding: 18 }, tx("Missing / unpriced", "cav-r3b-text", 18, C.red, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-r3c", fill: C.paper, padding: 18 }, tx("Quant reports KV bytes=0; selection, gather, KV compaction, controller, and loop control are omitted.", "cav-r3c-text", 19, C.muted)),
    panel({ name: "cav-r4a", fill: C.paper, padding: 18 }, tx("Throughput", "cav-r4a-text", 21, C.ink, { bold: true })),
    panel({ name: "cav-r4b", fill: C.gold, padding: 18 }, tx("Projected", "cav-r4b-text", 18, C.redDeep, { fontFamily: F.mono, bold: true })),
    panel({ name: "cav-r4c", fill: C.paper, padding: 18 }, tx("Acceptance is FP16 GPU-measured; standard draft control and Medusa P=1 gather/reorder are unpriced.", "cav-r4c-text", 19, C.muted)),
  ]),
  source: "No RTL or chip latency has been measured. Context fixed at 512; DRAM/bank parameters are assumptions.",
  notes: "Do not apologize for the caveats; use them to define the validation plan. Graph scope differs by experiment: the Vicuna quantized wrapper is not the same complete model path as its BF16 exporter, while the Llama BF16 and quantized results are matched post-embedding but both omit token lookup. Affine extrapolation is not integrated 32-layer scheduling. Quantized KV traffic is zero in the reports and may be absent or misclassified. Throughput uses FP16 acceptance; Medusa also assumes an optimized P=1 head reorder that the current software decoder does not execute.",
});

// Slide 12 — next steps.
addContentSlide({
  title: "The shortest path to evidence",
  subtitle: "Four experiments convert the current ranking into a defensible hardware claim.",
  evidence: "Recommended next steps",
  body: grid({
    name: "next-steps-body",
    width: fill,
    height: fill,
    columns: [fr(1.25), fr(0.75)],
    rows: [fr(1)],
    columnGap: 54,
  }, [
    column({ name: "next-steps-list", width: fill, height: fill, gap: 18, justify: "center" }, [
      row({ name: "next-1", width: fill, height: hug, gap: 24, align: "center" }, [tx("01", "next-1-n", 36, C.red, { fontFamily: F.display, bold: true, width: fixed(70) }), tx("Scope-match the full BF16 and quantized exports", "next-1-t", 28, C.ink, { bold: true })]),
      rule({ name: "next-r1", width: fill, stroke: C.rule, weight: 2 }),
      row({ name: "next-2", width: fill, height: hug, gap: 24, align: "center" }, [tx("02", "next-2-n", 36, C.red, { fontFamily: F.display, bold: true, width: fixed(70) }), tx("Reconcile KV traffic; sweep context lengths", "next-2-t", 28, C.ink, { bold: true })]),
      rule({ name: "next-r2", width: fill, stroke: C.rule, weight: 2 }),
      row({ name: "next-3", width: fill, height: hug, gap: 24, align: "center" }, [tx("03", "next-3-n", 36, C.red, { fontFamily: F.display, bold: true, width: fixed(70) }), tx("Measure quantized acceptance; price draft + P=1 control", "next-3-t", 28, C.ink, { bold: true })]),
      rule({ name: "next-r3", width: fill, stroke: C.rule, weight: 2 }),
      row({ name: "next-4", width: fill, height: hug, gap: 24, align: "center" }, [tx("04", "next-4-n", 36, C.red, { fontFamily: F.display, bold: true, width: fixed(70) }), tx("Validate GEMV, GEMM, attention, DMA against RTL", "next-4-t", 28, C.ink, { bold: true })]),
      tx("Then rerun the four-path table with measured dynamic overhead and confirmed memory parameters.", "next-close", 23, C.muted, { italic: true }),
    ]),
    column({ name: "kv-next-visual", width: fill, height: fill, gap: 18, justify: "center" }, [
      image({ name: "kv-cache-figure", path: A.kv, width: fill, height: fixed(330), fit: "contain", alt: "Key and value cache distribution plots from Sphinx presentation" }),
      tx("Sphinx deck example · Llama-2-13B", "kv-figure-caption", 14, C.faint, { fontFamily: F.mono }),
      tx("Context is a first-class parameter", "kv-caption-title", 29, C.teal, { fontFamily: F.display, bold: true }),
      tx("Report context + output length together. Keep BF16 KV as the control; test KIVI 2-bit separately.", "kv-caption", 21, C.muted),
    ]),
  ]),
  source: "Refs: docs/voyager_latency_explainer_for_mentor.md; voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json.",
  notes: "Close with a sequence that can falsify the current conclusion. Scope-match the remaining Vicuna graphs first. Fix KV accounting and test multiple contexts because the current context is only 512. Then measure quantized acceptance and include standard speculative controller/cache costs plus the Medusa P=1 gather and tree-control costs. Finally validate representative operation schedules against RTL before promoting modeled latency to a hardware claim. KIVI 2-bit KV should remain a separate experiment from the initial BF16 KV control.",
});

const pendingImages = p.getPendingImageHydrationRequests();
if (pendingImages.length > 0) {
  const hydrated = [];
  for (const request of pendingImages) {
    hydrated.push({
      assetId: request.assetId,
      contentType: request.contentType ?? "image/jpeg",
      data: new Uint8Array(await readFile(request.uri)),
    });
  }
  p.hydrateImageAssets(hydrated);
}

await mkdir("output", { recursive: true });
await mkdir("scratch/source_previews", { recursive: true });
for (let i = 0; i < p.slides.count; i += 1) {
  const slide = p.slides.getItem(i);
  const blob = await slide.export({ format: "png", scale: 1 });
  await writeFile(
    `scratch/source_previews/slide-${String(i + 1).padStart(2, "0")}.png`,
    new Uint8Array(await blob.arrayBuffer()),
  );
}

const pptx = await PresentationFile.exportPptx(p);
await pptx.save("output/output.pptx");
console.log(`Exported ${p.slides.count} slides to output/output.pptx`);
