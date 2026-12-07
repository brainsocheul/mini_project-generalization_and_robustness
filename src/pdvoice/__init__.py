"""Shared code for the project, imported by scripts/.

Planned modules (added as each step is implemented):
  data.py      load the tidy per-recording tables for sites A, B, C
  features.py  Praat (parselmouth) extraction of the 13 shared features for C
  models.py    LR / RF / RBF-SVM pipelines, subject-level nested CV
  metrics.py   recording/subject AUROC, pair discordance, within-subject logit SD
  bootstrap.py subject-level bootstrap confidence intervals
"""
