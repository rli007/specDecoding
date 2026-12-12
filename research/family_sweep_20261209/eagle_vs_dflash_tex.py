"""Write eagle_vs_dflash.tex, a standalone PGFPlots bar chart, from headline.csv.

EAGLE-3 against DFlash + DDTree on each target at balance: NF4 weights at 32 GB/s deliver 64 weights a
cycle, which is what the 64x64 array loads. Run: python3 research/family_sweep_20261209/eagle_vs_dflash_tex.py
"""
import csv
from pathlib import Path

HERE = Path(__file__).parent
SERIES = [  # legend name, column prefix in headline.csv, colour, offset of the bar from the group's centre
    ("EAGLE-3", "eagle", "draftorange", -0.18),
    ("DFlash + DDTree", "dflash", "targetblue", 0.18),
]

TEMPLATE = r"""% Written by eagle_vs_dflash_tex.py from headline.csv. Edit the script, not this file.
\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{draftorange}{HTML}{ED7D31}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  scale only axis,
  width=9.6cm,
  height=6cm,
  xmin=0.4, xmax=3.6,
  ymin=0, ymax=4.4,
  xtick={@TICKS@},
  xticklabels={@MODELS@},
  ytick={0,1,2,3,4},
  yticklabel={$\pgfmathprintnumber{\tick}\times$},
  ylabel={Speedup over plain 4-bit decoding},
  title={EAGLE-3 vs.\ DFlash + DDTree, memory matched to the array},
  title style={font=\bfseries, yshift=20pt},
  tick label style={font=\small},
  label style={font=\small},
  axis x line*=bottom,
  axis y line*=left,
  axis line style={gray!60},
  xtick style={draw=none},
  ytick style={gray!60},
  ymajorgrids,
  grid style={gray!20},
  legend columns=2,
  legend style={font=\small, draw=none, fill=none, at={(0.5,1.02)}, anchor=south, /tikz/every even column/.append style={column sep=10pt}},
]
@PLOTS@
\node[anchor=north, align=center, font=\scriptsize, text width=10.6cm] at (axis description cs:0.5,-0.11)
  {NF4 weights at 32\,GB/s deliver 64 weights per cycle, the rate the $64\times64$ array loads.
   Whiskers: 95\% intervals over 16 prompts. Oracle replay for tokens, Voyager costs for time.
   EAGLE-3 on Qwen3 uses third-party checkpoints.};
\end{axis}
\end{tikzpicture}
\end{document}
"""


def plot(rows, name, prefix, colour, offset):
    points, labels = [], []
    for i, row in enumerate(rows, start=1):
        x = i + offset
        mid, lo, hi = (float(row[f"{prefix}_{part}"]) for part in ("speedup", "lo95", "hi95"))
        points.append(f"    ({x:.2f},{mid:.4f}) += (0,{hi - mid:.4f}) -= (0,{mid - lo:.4f})")
        labels.append(rf"\node[anchor=south, font=\small, inner sep=2pt] at (axis cs:{x:.2f},{hi:.4f}) "
                      rf"{{${mid:.2f}\times$}};")
    return "\n".join([
        rf"\addplot[ybar, bar shift=0pt, bar width=28pt, fill={colour}, draw={colour}, area legend,",
        r"  error bars/.cd, y dir=both, y explicit, error bar style={draw=black!65, fill=none, line width=0.6pt},",
        r"  error mark options={draw=black!65, rotate=90, mark size=4pt, line width=0.6pt}]",
        "  coordinates {", *points, "  };", rf"\addlegendentry{{{name}}}", *labels])


def main():
    with open(HERE / "headline.csv") as f:
        rows = list(csv.DictReader(f))
    text = (TEMPLATE.replace("@TICKS@", ",".join(str(i) for i in range(1, len(rows) + 1)))
            .replace("@MODELS@", ",".join(row["model"] for row in rows))
            .replace("@PLOTS@", "\n".join(plot(rows, *series) for series in SERIES)))
    (HERE / "eagle_vs_dflash.tex").write_text(text)


main()
