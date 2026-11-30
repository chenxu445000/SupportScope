# Regenerate the figures

Run in a working copy. The original scripts write outputs alongside the four
checked-in input CSV files, and some also produce PNG and JSON diagnostics.

```sh
python3.12 -m venv .venv-figures
. .venv-figures/bin/activate
python -m pip install -r requirements-figures.txt
python figures/source/make_figures.py
python figures/source/make_problem_answer.py
python figures/source/make_additional_rule_panels.py
python figures/source/redraw_existing_plots.py
python figures/source/make_triangulation_example.py --output-dir local_runs/triangulation
```

The manuscript's original vector PDFs are retained with this snapshot. PDF
bytes can vary across renderer versions or font installations. The inputs
and final original PDF hashes are in the repository manifest. The constructed
triangulation script also checks its geometry with exact rational arithmetic.
