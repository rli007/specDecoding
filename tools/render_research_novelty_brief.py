"""Render the follow-up two-page statement using the existing report style."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import render_sd_research_statement as renderer

if __name__ == '__main__':
    renderer.DOC = ROOT/'docs/sd_quant_hardware_novelty_brief_2026-09-23.md'
    renderer.OUT = ROOT/'deliverables/sd_quant_hardware_novelty_brief_2026-09-23.pdf'
    renderer.QA = ROOT/'voyager_out/research_novelty_20260923'
    renderer.main()
