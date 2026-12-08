"""Shared code for the project, imported by scripts/.

  data.py       load the per-recording tables, fixed log transform
  models.py     LR / RBF-SVM / RF, subject-level folds, hyperparameter selection
  metrics.py    AUROC, sensitivity/specificity, pair discordance, within-subject SD
  bootstrap.py  subject-level bootstrap confidence intervals
(The Praat extraction for C lives in scripts/02_extract_features_c.py.)
"""
