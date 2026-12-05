# Datasets: IAMATA-25

IAMATA-25 is a stream of 25 hospitals (sites) from seven imaging families, built from 19 public sources. Each
hospital has its own classification task and label set. The splits and label budgets are fixed by
`manifests/iamata25/`. The scripts in `scripts/datasets/` download every source and write exactly the images that
the manifests list, under one data root:

```
data/                                   # --data-root (default ./data)
├── IAMATA-25/                          # read by the code (image_root of manifests/iamata25/stream.json)
│   ├── ISIC-BCN/ISIC_0061411.jpg
│   ├── OCTDL/AMD/amd_4560812_1.jpg
│   └── ...                             # one folder per hospital: 109,089 images, 15.6 GB
└── _downloads/<source>/                # raw archives (removable afterwards with --remove-archives)
```

## Hospitals

Images are counted at budget @100 for training and in full for testing.

| # | Hospital | Family | Classes | Train | Test | Institution (country) | Source | License |
|---:|---|---|---:|---:|---:|---|---|---|
| 1 | ISIC-BCN | dermatology | 8 | 9,927 | 2,486 | Hospital Clínic Barcelona (Spain) | ISIC 2019 | CC BY-NC 4.0 |
| 2 | OCTDL | retinal OCT | 6 | 1,148 | 293 | Ufa Eye Research Institute (Russia) | OCTDL | CC BY 4.0 |
| 3 | CXR-RSNA | chest X-ray | 3 | 9,000 | 1,800 | NIH Clinical Center (USA) | RSNA Pneumonia | RSNA challenge terms |
| 4 | GastroVision | GI endoscopy | 20 | 6,299 | 1,573 | Bærum Hospital, Karolinska (Norway, Sweden) | GastroVision | CC BY 4.0 |
| 5 | Dental-DENTEX | dental panoramic | 4 | 2,264 | 576 | DENTEX collection (Türkiye) | DENTEX | CC BY 4.0 |
| 6 | SPIDER-breast | histopathology | 18 | 9,000 | 2,677 | HistAI SPIDER collection | SPIDER-breast | CC BY-NC 4.0 |
| 7 | ISIC-Rosendahl | dermatology | 6 | 1,780 | 446 | Rosendahl practice (Australia) | ISIC 2019 | CC BY-NC 4.0 |
| 8 | BUS-BRA | breast ultrasound | 2 | 1,499 | 376 | INCA, Rio de Janeiro (Brazil) | BUS-BRA | CC BY 4.0 |
| 9 | OLIVES-Prime-IRF | retinal OCT | 2 | 3,087 | 784 | Retina Consultants of Texas, PRIME (USA) | OLIVES | CC BY 4.0 |
| 10 | CXR-TBX11K | chest X-ray | 3 | 6,600 | 1,800 | TBX11K collection (China) | TBX11K | CC BY-NC-SA 4.0 |
| 11 | DERM12345 | dermatology | 8 | 2,308 | 636 | three dermatology centres (Türkiye) | ISIC Archive | CC BY 4.0 |
| 12 | LIMUC | GI endoscopy | 4 | 2,000 | 600 | Marmara University (Türkiye) | LIMUC | CC BY 4.0 |
| 13 | Dental-MOPG-Sonia | dental panoramic | 6 | 5,089 | 1,290 | Sonia Nursing Home (Bangladesh) | MOPG-7 | CC BY 4.0 |
| 14 | MILK10k | dermatology | 10 | 4,185 | 1,046 | MILK study consortium (Australia) | MILK10k | CC BY-NC 4.0 |
| 15 | BUS-UCLM | breast ultrasound | 3 | 541 | 142 | HGU Ciudad Real (Spain) | BUS-UCLM | CC BY 4.0 |
| 16 | NEH-UT-OCT | retinal OCT | 3 | 1,500 | 448 | Noor Eye Hospital (Iran) | NEH-UT 2021 | CC BY 4.0 |
| 17 | CXR-Kermany3 | chest X-ray | 3 | 4,659 | 1,165 | Guangzhou Women and Children's MC (China) | Kermany CXR | CC BY 4.0 |
| 18 | HIBA | dermatology | 6 | 946 | 243 | Hospital Italiano de Buenos Aires (Argentina) | ISIC Archive | CC BY 4.0 |
| 19 | ISIC-MSK | dermatology | 3 | 655 | 164 | Memorial Sloan Kettering (USA) | ISIC 2019 | CC BY-NC 4.0 |
| 20 | Dental-PanoraDent-MountAdora | dental panoramic | 5 | 3,465 | 881 | Mount Adora Hospital (Bangladesh) | PanoraDent | CC BY 4.0 |
| 21 | OLIVES-TREX-IRF | retinal OCT | 2 | 4,067 | 1,176 | Retina Consultants of Texas, TREX-DME (USA) | OLIVES | CC BY 4.0 |
| 22 | BUS-BUSI | breast ultrasound | 3 | 360 | 90 | Baheya Hospital, Cairo (Egypt) | BUSI (curated) | CC BY 4.0 |
| 23 | PAD-UFES20 | dermatology | 6 | 1,815 | 454 | Federal University of Espírito Santo (Brazil) | PAD-UFES-20 | CC BY 4.0 |
| 24 | Dental-MOPG-IbnSina | dental panoramic | 6 | 1,921 | 497 | Ibn Sina D. Lab (Bangladesh) | MOPG-7 | CC BY 4.0 |
| 25 | ISIC-ViennaModern | dermatology | 6 | 2,662 | 669 | Medical University of Vienna (Austria) | ISIC 2019 | CC BY-NC 4.0 |

The four ISIC 2019 hospitals are centres of FLamby's Fed-ISIC2019 split. The two OLIVES hospitals are the two
clinical trials of OLIVES, with the intraretinal-fluid biomarker as label. The dental hospitals are tooth-level
crops of panoramic radiographs, cut from the datasets' expert boxes. Labels, classes and train/test membership of
every image are in the manifests.

## Sources and access

| Script | Source | Hospitals | Download | Access |
|---|---|---|---:|---|
| `isic2019.py` | [ISIC 2019 challenge](https://challenge.isic-archive.com/data/#2019), centres from [FLamby](https://github.com/owkin/FLamby) | ISIC-BCN, -Rosendahl, -MSK, -ViennaModern | 9.8 GB | automatic |
| `octdl.py` | [Zenodo 10839556](https://zenodo.org/records/10839556) | OCTDL | 0.4 GB | automatic |
| `rsna_pneumonia.py` | [Kaggle](https://www.kaggle.com/datasets/parin30/rsna-pneumonia-detection) (mirror of the [RSNA challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)) | CXR-RSNA | 3.9 GB | Kaggle account |
| `gastrovision.py` | [OSF 84e7f](https://osf.io/84e7f/) | GastroVision | 1.8 GB | automatic |
| `dentex.py` | [Zenodo 7812323](https://zenodo.org/records/7812323) | Dental-DENTEX | 10.9 GB | automatic |
| `spider_breast.py` | [Hugging Face histai/SPIDER-breast](https://huggingface.co/datasets/histai/SPIDER-breast) | SPIDER-breast | 83 GB streamed, 1.1 GB kept | gated (accept terms) |
| `bus_bra.py` | [Zenodo 8231412](https://zenodo.org/records/8231412) | BUS-BRA | 0.1 GB | automatic |
| `olives.py` | [Zenodo 7105232](https://zenodo.org/records/7105232) | OLIVES-Prime-IRF, OLIVES-TREX-IRF | 33.9 GB | automatic |
| `tbx11k.py` | [TBX11K](https://github.com/yun-liu/Tuberculosis) (Google Drive) | CXR-TBX11K | 3.3 GB | automatic |
| `isic_archive.py` | [ISIC Archive](https://api.isic-archive.com/collections/399/) collections 399 and 251 | DERM12345, HIBA | 0.8 GB | automatic |
| `limuc.py` | [Zenodo 5827695](https://zenodo.org/records/5827695) | LIMUC | 1.9 GB | automatic |
| `mopg7.py` | MOPG-7, [Mendeley Data](https://data.mendeley.com/datasets/24wytrvtcz/1) | Dental-MOPG-Sonia, Dental-MOPG-IbnSina | 1.6 GB | automatic, see below |
| `milk10k.py` | [MILK10k](https://challenge.isic-archive.com/data/) (ISIC 2025) | MILK10k | 0.3 GB | automatic |
| `bus_uclm.py` | [Mendeley 7fvgj4jsp7](https://data.mendeley.com/datasets/7fvgj4jsp7/3) | BUS-UCLM | 0.3 GB | automatic |
| `neh_ut.py` | [Mendeley 8kt969dhx6](https://data.mendeley.com/datasets/8kt969dhx6/2) | NEH-UT-OCT | 4.2 GB | automatic |
| `kermany_cxr.py` | [Mendeley rscbjbr9sj](https://data.mendeley.com/datasets/rscbjbr9sj/2) | CXR-Kermany3 | 1.2 GB | automatic |
| `panoradent.py` | [Mendeley 2w8ppb94s4](https://data.mendeley.com/datasets/2w8ppb94s4/1) | Dental-PanoraDent-MountAdora | 0.6 GB | automatic |
| `busi.py` | [Zenodo 19047974](https://zenodo.org/records/19047974) (curated, duplicate-free BUSI) | BUS-BUSI | 0.1 GB | automatic |
| `pad_ufes20.py` | [Mendeley zr7vgbcyr2](https://data.mendeley.com/datasets/zr7vgbcyr2/1) | PAD-UFES20 | 3.6 GB | automatic |

Each script prints its source, license and citation when it runs. Please cite the original datasets when you use
them, and respect their licenses: several are for non-commercial research only.

## Commands

```bash
pip install -r scripts/datasets/requirements.txt                 # download/preparation dependencies (+ curl)
python scripts/datasets/prepare_all.py --data-root data --workers 8
python scripts/datasets/verify_data.py --data-root data          # every manifest image present?
python scripts/datasets/verify_data.py --data-root data --checksums   # and byte-identical to the paper's?
```

`prepare_all.py` runs the 19 source scripts in turn. A source that needs a manual step is reported and skipped,
and the others continue. Rerunning skips finished work: verified downloads and existing images are kept. One source
can also be prepared alone, for example `python scripts/datasets/octdl.py --data-root data`. With `--raw-dir`, a
script reads raw files you already have (same file names as its download cache) instead of downloading.
`--remove-archives` deletes a source's raw files once its images are all prepared.

Disk space: about 78 GB of raw downloads in total, plus 34 GB more for OLIVES while its two inner archives are
extracted, and 15.6 GB of prepared images. With `--remove-archives` only the prepared images remain.

## Manual steps

* **CXR-RSNA (Kaggle).** Install the Kaggle CLI (`pip install kaggle`), set up your own API token as described at
  https://www.kaggle.com/docs/api, accept the dataset's terms on its Kaggle page and rerun. Alternatively, download
  the ZIP in the browser and save it as `data/_downloads/rsna_pneumonia/rsna-pneumonia-detection.zip`.
* **SPIDER-breast (Hugging Face, gated).** Accept the terms on https://huggingface.co/datasets/histai/SPIDER-breast,
  log in locally with your own account (`huggingface-cli login` or the `HF_TOKEN` environment variable) and rerun.
  The script streams the tar parts and keeps only the 11,677 listed patches. If you already have the extracted
  archive, pass the folder that holds `images/` with `--raw-dir`.
* **TBX11K (Google Drive).** When Google Drive refuses the direct link (download quota), the script retries with
  `gdown`. If that also fails, download `TBX11K.zip` from the link on https://github.com/yun-liu/Tuberculosis and
  place it in `data/_downloads/tbx11k/`.
* **MOPG-7.** The paper used version 2 of MOPG-7 (Mendeley Data t66ytdrhf2, `mopg7.zip`). That record was withdrawn
  by its authors and replaced by a revised release (Mendeley Data 24wytrvtcz), in which some radiographs were
  re-encoded or removed. If you have the version-2 archive, place it at `data/_downloads/mopg7/mopg7.zip`: the
  crops are then recomputed from its labels and are identical to the paper's. Otherwise the script downloads the
  revised release and cuts the crops at the paper's recorded boxes (`scripts/datasets/source_maps/mopg7_crops.csv.gz`).
  Crops of unchanged radiographs are identical. Crops of re-encoded radiographs (most of Ibn Sina) differ slightly in
  pixel values. Crops of removed radiographs are reported as missing.

## Splits and label budgets

The splits come from the manifests and are never re-drawn. `task_XX_train.csv.gz` lists every training image of
hospital XX at budget @100 (`path,label,rank`) and `task_XX_test.csv.gz` its test images (`path,label`).
Where the source publishes no usable split, the manifests hold a seeded 80/20 split at the level of patients,
lesions, radiographs or near-duplicate groups, so that no patient (or lesion, radiograph, group) is on both sides.
TBX11K keeps its official train/validation split, and SPIDER-breast its official slide-level split. The `split`
field of each hospital in `stream.json` says how its split was made. Budget @B keeps, in every class with n_c
training images, the images of rank below `max(1, ceil(n_c · B / 100))`. The rank is a fixed hash order within the
class, so the budgets are nested and every run sees the same images. The test sets are the same at every budget.

## Byte-identical images

The preparation reproduces the images used in the paper: the same files, crops, resizing (shorter side at most
512 px, bicubic, JPEG quality 95, unless the source is already small or kept as is) and file names.
`manifests/iamata25/checksums.csv.gz` holds the MD5 of every image, and `verify_data.py --checksums` compares them.
With the Pillow version of `scripts/datasets/requirements.txt` the images are byte-identical. Another Pillow or
libjpeg build can re-encode JPEGs with slightly different bytes, which is reported as a warning and does not change
the content of the images.
