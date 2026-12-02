# The article's numbers and tables

`gen_numbers.py` turns the analysis files in `results/` into every measured number and
every table row of the article. `generated/` is its output as used for the article:

- `generated/numbers.tex`: one LaTeX macro per number used in the text;
- `generated/tab_*.tex`: the bodies of the tables;
- `generated/PROVENANCE.tsv`: for each macro and table, the result file and the field it
  comes from.

To regenerate from the raw results, from the repository root:

    python scripts/followup_analysis.py      # writes a new results/*_followup_analysis.json (needs numpy)
    python scripts/finalization_analysis.py  # the runs of 2026-11-26/27
    python paper_tables/gen_numbers.py       # reads the newest analysis files

`gen_numbers.py` writes to `paper/generated/` (the path it had in the author's working
tree; the folder is created if missing and is ignored by git), not to
`paper_tables/generated/`. Compare the two folders with `diff -r`: only the header lines
that name the analysis file differ, because the analysis scripts write new timestamped
files and never overwrite an old one. To skip the first two steps and read the archived
analysis files, run only the third command: the output is then identical.

A recomputed `*_followup_analysis.json` differs from the archived one of 2026-11-16 in four
bookkeeping fields only (`files`, `file` and `n_samples` of the two memory-counter sections):
it also lists the memory-counter sample files recorded on 26-27 November. No derived value
differs, and the numbers and tables come out the same.

The figures of the article are drawn by `figures/fig_prefill_scaling.py`,
`figures/fig_ttft_breakdown.py` and `figures/fig_metal_staircase.py`, each from the newest
`results/*_followup_analysis.json`.

Comments in `gen_numbers.py` that mention "referee rounds" refer to internal
pre-submission reviews written by an AI assistant at the author's request, not to reviews
from a journal.
