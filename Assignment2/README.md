# Assignment 2 – Interpolation and measured positions

Data: `data/` (copied from `Teoria/Topic2/Assignment/assignments files`): program `5ASM.MPF` and the two Sinumerik traces (with machining, and without material removal on the already machined slot).

Run (needs numpy, pandas, matplotlib, e.g. the venv of Assignment 1):

```
cd src
python analysis.py
```

It writes `plots/` (paths, velocity_xy, errors) and `results/` (`macros.tex`, `trajectories_rows.tex`, `errors_rows.tex`, `tables.json`).

Report: `cd report && latexmk -pdf main.tex` → `main.pdf` (copy for Moodle: `Assignment_2_Daniele_Trisotto.pdf`).
Figures from the slides are in `figures/`.

Main values: Vf = 954.9 mm/min with D = 4 mm, 938.5 mm/min with D = 4.070 mm (tool table, measured); G55 = (-279.872, -272.170, -374.244), tool length 184.970 mm; steady-state velocity error < 0.05 % in X and Y, path within 3 µm, same with and without machining; much lower velocity at the start of the milling run (probably the feed override, reduced by the operator).

Question 6: the INSA students were contacted by email but did not answer before the deadline, as written in the report. Appendix A links this folder on GitHub.
