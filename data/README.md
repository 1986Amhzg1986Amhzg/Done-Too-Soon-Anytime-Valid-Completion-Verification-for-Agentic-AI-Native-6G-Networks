# Data

`python download_data.py` downloads the four public datasets into this folder. They are not stored in the
repository (see `.gitignore`): they belong to their authors and keep their own licences. Each source is pinned
to an immutable version, so the files are the ones that produced the published results.

## Sources

### Tier A: COOPER (synthetic operator PM counters)

- Hugging Face: https://huggingface.co/datasets/CelfAI/COOPER
- Revision `f4c05ebb6a6c94fdc8cd3ba908fd2acf6d086901` (21 July 2026)
- Files: `dataset/train_data.csv`, `dataset/test_data.csv`, `metadata/topology.csv`,
  saved here as `train_data.csv`, `test_data.csv`, `topology.csv`
- Licence: Apache-2.0, as tagged on the dataset card
- Cite: M. Sousa, M. Cilínio, T. Saraiva, L. Mata, P. Vieira, "COOPER: An open dataset of synthetic mobile
  network performance indicators for reproducible research," in Proc. 32nd International Conference on
  Telecommunications (ICT), 2026, pp. 107-110. https://doi.org/10.1109/ICT70370.2026.11594714

### Tiers B and D: BubbleRAN Open Telco Datasets (laboratory RAN measurements)

- GitHub: https://github.com/bubbleran/open-telco-datasets
- Commit `fa4e3333855d64474e710bc5bebf11a9ec075e0b` (30 June 2026)
- The whole repository archive, extracted to `otd/open-telco-datasets-main/`. Tier B uses
  `datasets/ran-kpi-configuration`, tier D uses `datasets/anomaly-detection-persistent-interference`.
- Licence: CC BY-SA 4.0
- Cite: BubbleRAN, Open Telco Datasets, 2026. https://github.com/bubbleran/open-telco-datasets

### Tier C: 6G-MOBKPI (6G-SANDBOX Málaga, mobility)

- Zenodo: https://doi.org/10.5281/zenodo.14635635 (record 14635635, version v1, 12 January 2025)
- File: `6G-MOBKPI_dataset.zip`, extracted to `mob/`
- Licence: CC BY 4.0
- Cite: 6G-MOBKPI results: network-layer and radio-related measurements from mobility experiments on the
  6G-SANDBOX Málaga platform, Zenodo, 2025. https://doi.org/10.5281/zenodo.14635635

## Layout after download

```
data/
  train_data.csv, test_data.csv, topology.csv    tier A
  otd/open-telco-datasets-main/datasets/...      tiers B and D
  mob/...                                        tier C
  open-telco-datasets-fa4e333.zip                downloaded archive
  6G-MOBKPI_dataset.zip                          downloaded archive
  SHA256SUMS.txt                                 checksums of the downloaded files
```

## If a download fails

Zenodo sometimes refuses downloads made by scripts. Open https://doi.org/10.5281/zenodo.14635635 in a browser,
download `6G-MOBKPI_dataset.zip`, put it in this folder (or in your Downloads folder) and run
`python download_data.py` again. The same applies to the other sources: a file that is already here is used as
it is.
