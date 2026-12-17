# Examples

- `run_demo.py` — runs the full pipeline (generate → features → train →
  evaluate → overnight hypnogram) with the default seed.
- `demo_output.txt` — captured stdout of a real default run
  (`demo --preview assets/preview.png`), kept verbatim so the README
  numbers can be checked against it.
- `hypnogram_output.txt` — captured stdout of the `hypnogram` subcommand
  for the default 8-hour simulated night (seed 7).

Regenerate them from the repository root:

```bash
PYTHONPATH=src python -m sleep_stage_classifier_lite demo \
    --preview assets/preview.png > examples/demo_output.txt
PYTHONPATH=src python -m sleep_stage_classifier_lite hypnogram \
    > examples/hypnogram_output.txt
```
