# Changelog

## v1.1 (2026-12-01)

Release for the revision of the paper in the International Journal of Intelligent Engineering and Systems (IJIES), paper ID 20267997. Data, predictions and checkpoints: Kaggle dataset [darrellsatriano/dwt-bart-kpg](https://www.kaggle.com/datasets/darrellsatriano/dwt-bart-kpg), version 2.

### Added

- `audit/run_audit.py`: audit entry point. It recomputes Tables 3-11 (and the BART / DWT-BART rows of Table 12) from the released predictions with the evaluation wrapper (`evaluation/evaluate_nopeos.py` around DeepKPG's `evaluate.py`; present/absent decided on the original title and abstract) and the paired bootstrap, and compares every value with the printed one (`audit/published_values.csv`). It pins the dataset revisions (`audit/datasets_pinned.json`: Hugging Face commits of `memray/kp20k`, `inspec`, `krapivin`, `nus`, `semeval`) and the Krapivin-400 and Krapivin-397 subsets (`audit/krapivin400_ids.txt`, `audit/krapivin397_ids.txt`, `audit/krapivin397_removed_ids.txt`).
- Ranked neighbour IDs and near-duplicate exclusions of every retrieval condition (`r5`, `st5`, `st5t`, `g5`, `g5t`): written by the audit (`neighbours_kp20k_test.csv.gz`, `neighbours_small_sets.csv.gz`, `exclusions_test.csv.gz`) from the Kaggle retrieval indices and `audit/data/`. The random draws of `r5` on the four small test sets were regenerated with `default_rng([2026, set index])` as in `retrieval/build_retrieval_data.py`; they rebuild the released `r5` inputs exactly (1211 of 1211 documents).
- `audit/run_audit.py --stats-small-sets`: writes the stats files of the four small test sets in the format of the Kaggle folder `stats/retr9_stats/` (Kaggle version 2: `stats/retr9_stats_v2/`).
- `audit/run_configuration.csv`: run configuration of every training run of the paper per machine (26 runs: PC3 13, PC4 11, PC5 2).
- `tests/test_scoring.py`: unit tests of the scorer for punctuation attached to a word, the `<peos>` separator token, empty prediction and reference sets, duplicates after stemming, the F1 aggregation, the padding of F1@5, and agreement with the `evaluate_nopeos.py` command line.
- `wcss_series.csv`: WCSS series of the k-means elbow search with k, WCSS, x, 1 - y and D (Appendix B; knee at k = 65).
- `CHANGELOG.md`.

### Changed

- Corrected DWT-BART (`st5t`) predictions on the four small test sets (Inspec, Krapivin-400/397, NUS, SemEval-2010; 3 seeds; 15 files in Kaggle version 2). Their DWT-BART inputs are now built from the same ranked neighbour list as DWT-BART without titles (`st5`): one shared list per retrieval setting, as on KP20k. This changes the input of 22 of 500 Inspec, 24 of 400 Krapivin-400 (23 of 397 Krapivin-397), 8 of 211 NUS and 3 of 100 SemEval-2010 documents. These documents were decoded again with the released DWT-BART checkpoints (greedy, at most 128 tokens; on Apple MPS, which reproduces the released outputs of all unchanged documents exactly); all other predictions, and everything on KP20k, are unchanged. Kaggle version 2 also contains the corrected test inputs (`inputs_test/retr_st5t/`). This changes 101 values in Tables 3, 4, 6, 7, 8 and 12 by at most 0.15 points (p-values of Table 7 aside).
- Table 5, SemEval-2010, absent keyphrases per document: 8.26 -> 8.25 (8.26 counted one empty target for the test document that has no keyphrase).
- README: Kaggle version 2, section "Auditing the paper".

### Audit of this release

`python audit/run_audit.py --data <Kaggle dataset version 2> --kp20k-train-ori <kp20k_train_ori_v2.json> --stats-small-sets` reproduces 554 of 554 printed values of the revised paper within 0.005 (514 in Tables 3-11, 40 in Table 12; 111 prediction files). With the version 1 predictions and `audit/published_values_v1.0.csv` it reproduces 553 of 554; the one difference is the Table 5 cell above. `pytest tests/`: 13 passed.

### Kaggle dataset version 2

Replaces the 15 DWT-BART small-set prediction files and the 4 DWT-BART small-set test inputs (md5 before and after in `CHANGELOG_v2.md` of the dataset), and adds `stats/retr9_stats_v2/`, `wcss_series.csv` and `external_baseline/`: the outputs of the BART-large model of Boudin and Aizawa (`taln-ls2n/bart-large-kp20k`, revision 393061c) on the five test sets, the Kaggle notebook that decoded them, and their rescoring with our evaluation wrapper (Table 12).

Which statistics match which paper: `stats/retr9_stats_v2/` (Inspec, Krapivin-400/397, NUS, SemEval-2010; computed by `audit/run_audit.py --stats-small-sets` from the version 2 predictions) and the KP20k rows of `stats/retr9_stats/` match the revised paper. The small-set rows of `stats/retr9_stats/` are kept unchanged as the record of version 1 (the paper before the revision); they differ from `stats/retr9_stats_v2/` only in the rows that involve DWT-BART (`st5t`).

## v1.0 (2026-11-10)

First public release: code for corpus preparation, topic modelling, retrieval, training, decoding, evaluation, statistics and human-evaluation analysis; data in Kaggle dataset version 1.
