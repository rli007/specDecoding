"""Render the explicitly paginated Markdown statement to a two-page PDF."""
from pathlib import Path
import re
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/sd_quant_hardware_research_statement_2026-09-23.md'
OUT=ROOT/'deliverables/sd_quant_hardware_research_statement_2026-09-23.pdf'
QA=ROOT/'voyager_out/research_directions_20260923'


def main():
    pages=DOC.read_text().split('<!-- PAGEBREAK -->')
    assert len(pages)==2
    refs=[]
    def link(m):
        label,url=m.groups()
        if (label,url) not in refs:
            refs.append((label,url))
        return f'{label} [{refs.index((label,url))+1}]'
    plain=[re.sub(r'\[([^\]]+)\]\(([^)]+)\)',link,p) for p in pages]
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
    with PdfPages(OUT,metadata={'Title':'Quantization-aware speculation across accelerators','Author':'Research working note','Subject':'September 23, 2026'}) as pdf:
        for i,page in enumerate(plain):
            fig=plt.figure(figsize=(8.5,11),facecolor='white')
            fig.text(.075,.953,'QUANTIZATION-AWARE SPECULATION',fontsize=16,weight='bold',color='#175d66')
            fig.text(.075,.925,f'Research statement  /  September 23, 2026  /  {i+1} of 2',fontsize=9,color='#52616c')
            y=.887
            for paragraph in re.split(r'\n\s*\n',page.strip()):
                if paragraph.startswith('# ') or paragraph.startswith('Research statement'):
                    continue
                paragraph=re.sub(r'\*\*([^*]+)\*\*',r'\1',paragraph).replace('\n',' ')
                lines=textwrap.wrap(paragraph,width=103,break_long_words=False)
                for line in lines:
                    fig.text(.075,y,line,fontsize=9.3,va='top',color='#17232b',parse_math=False)
                    y-=.0148
                y-=.008
            floor=.205 if i==1 else .07
            if y<floor:
                raise RuntimeError(f'Page {i+1} overflow: {y:.3f} < {floor}')
            if i==1:
                fig.text(.075,.185,'Sources and local evidence (clickable)',fontsize=8,weight='bold',color='#175d66')
                for j,(label,url) in enumerate(refs):
                    col=j//7;row=j%7
                    target=url if url.startswith('https:') else str((DOC.parent/url).resolve())
                    fig.text(.075+.43*col,.166-.0145*row,f'[{j+1}] {label}',fontsize=7.3,url=target,color='#245a87')
            fig.text(.075,.035,'Numerical diagnostics and projections; no new measured accelerator speedup.',fontsize=7.8,color='#59666e')
            pdf.savefig(fig)
            fig.savefig(QA/f'statement_page_{i+1}.png',dpi=150)
            plt.close(fig)
        assert pdf.get_pagecount()==2
    print(OUT)


if __name__=='__main__':main()
