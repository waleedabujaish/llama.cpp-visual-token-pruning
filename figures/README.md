# Figures

- `fig_prefill_scaling.py`, `fig_ttft_breakdown.py` (added 2026-11-15) read
  the newest `results/*_followup_analysis.json` and use the corrected
  quantities: TTFT = vision encoder + prefill, prefill = TTFT minus encoder
  time per run.
- `fig1`–`fig7` (scripts and PDFs) are the figures of release v1.0.1. The
  PDFs are kept as released and the scripts draw the same figures (changed
  since: the `--outdir` option, and `fig5` now reads the earliest bootstrap
  archive instead of requiring exactly one). They still use that release's
  labels: what they call
  `TTFT_llm` or "LLM prefill" is time to first token (the encoder is
  inside it), and `TTFT_vlm` counts the encoder twice. `fig7` shows the
  sub-5% M4 cells, which were taken in a different machine state and are
  not evidence about pruning. See the correction note in the top-level
  `README.md`.

All scripts run from this directory with the repository's `.venv`
(`pip install -r ../requirements.txt`) and write next to themselves unless
an output path is given:

```sh
# fig1-fig7: without --outdir the committed PDF is overwritten
../.venv/bin/python fig1_speedup.py --outdir /tmp/vtp_figures
# the two newer scripts: optional analysis JSON, then optional output PDF
../.venv/bin/python fig_prefill_scaling.py ../results/<timestamp>_followup_analysis.json /tmp/vtp_figures/fig_prefill_scaling.pdf
```

The committed PDFs were made with matplotlib 3.11.0. Regenerated with
3.11.2 (checked 2026-11-15), each of `fig1`–`fig7` has a byte-identical
page drawing stream but a different file size, so compare the drawing,
not the file hash.
