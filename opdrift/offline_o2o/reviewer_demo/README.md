# BSAG Reviewer Demo

This directory contains the lightweight demo accompanying the paper
"Search, Then Drift: Behavior-Grounded Policy Improvement for One-Step
Generative Policies."

## Contents

- `BSAG_Search_Then_Drift_Demo.ipynb`: executable method and result demo.
- `assets/pen_expert_12seed_curves.csv`: anonymized all-seed learning curves.
- `assets/pen_expert_checkpoint_metadata.json`: checkpoint provenance and hash.
- `assets/pen_expert_representative_rollout.png`: rollout from a representative
  checkpoint at the common peak.

## Run

```bash
python -m pip install -r requirements.txt
jupyter notebook BSAG_Search_Then_Drift_Demo.ipynb
```

The default notebook is CPU-only, performs no training, downloads no data, and
uses only relative paths. The quantitative figure reports all 12 seeds at each
common checkpoint. The qualitative rollout uses the seed closest to the
all-seed mean, not the highest-scoring seed.
