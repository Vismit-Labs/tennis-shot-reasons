"""Numbers, tables and the PDF: writes paper/numbers.tex and the generated tables from the result files, compiles in a temporary folder, saves paper/paper.pdf"""
import os, shutil, subprocess, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; P = R + 'paper/'
for s in ('paper_numbers.py', 'paper_tables.py'): subprocess.run([sys.executable, s], cwd=R + 'code', check=True)
with tempfile.TemporaryDirectory() as d:
    d += '/paper'; shutil.copytree(P, d); r = subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], cwd=d)
    if r.returncode == 0: shutil.copy(d + '/main.pdf', P + 'paper.pdf')
sys.exit(r.returncode)
