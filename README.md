# Read, Don't Copy: FedBank Shares Published Adapters Across Hospitals Without Co-Training

Official PyTorch implementation of **FedBank**, a way for hospitals to share what they learned without sharing data
and without training together. Hospitals join one at a time. Each one fine-tunes a frozen pre-trained Vision
Transformer on its own small labelled set with a low-rank adapter (LoRA), then **publishes its adapter once** to an
append-only bank. A hospital that joins later **reads** every adapter published before it, through its own data,
and learns on top of them. No image, feature, label, gradient or statistic leaves a hospital. No hospital waits for
another, and a published adapter never changes, so a deployed model is never affected by the hospitals that join
later.

<p align="center">
  <img src="assets/fedbank_method.png" width="100%" alt="Overview of FedBank">
</p>

## Method in brief

All four steps use one operator. For an update `M` of one weight matrix and the second moment `C` of that matrix's
input tokens on a hospital's images, `Π_k(M; C)` keeps the rank-*k* part of `M` with the largest effect on these
tokens: `Π_k(M; C) = argmin_{rank N ≤ k} ‖(M − N) C^{1/2}‖_F = U_k U_kᵀ M`, where `U_k` holds the *k* leading
eigenvectors of `M C Mᵀ`. With `C = I` it is the truncated SVD. Hospital *t*, with the bank `{E_1, …, E_K}` of
the experts published before it, does the following.

1. **Read.** It passes a class-balanced panel of its own labelled images (at most 640) through
   `W0 + (1/K) Σ_k E_k`, measures `C_t` at every adapted matrix, and reads every peer separately into rank *r*:
   `Ẽ_k = Π_r(E_k; C_t)`. The directions of a peer that its own images never excite are dropped.
2. **Weigh.** The read peers form a frozen start `S_t(w) = Σ_k w_k Ẽ_k`, with one weight per peer (`w_k = 1/K` at
   first). The weights are trained together with the adapter, on the same loss and mini-batches, so the hospital's
   labels decide how much each peer is worth.
3. **Learn.** In every adapted matrix the network is `W_t = W0 + S_t(w) + B A − B⁰A⁰`. The rank-*r* adapter `B A`
   starts at `B⁰A⁰ = U Uᵀ W_c`, where `W_c = W0 + S_t(w)` and `U` holds the *r* directions with the largest
   gradient energy `‖uᵀG‖²` among the *4r* leading eigenvectors of `W_c C_t' W_cᵀ`. The frozen copy `B⁰A⁰` is
   subtracted, so the adapter adds exactly zero at the start. The adapter, the peer weights and the head are trained
   with class-weighted cross-entropy.
4. **Publish.** The trained update `U_t = S_t(w) + B A − B⁰A⁰` (rank up to `(K+2) r`) is published as
   `E_t = Π_{3r}(U_t; C_t*)`, with `C_t*` measured at the trained network. Every expert has the same size, and
   because `U_t` contains the start, what a hospital read from its peers is passed on to later hospitals.

The first hospital has no peers: its start is empty and `W_c = W0`. The head stays local because it encodes the
hospital's own label set. The adapter has the rank and parameters of a standard LoRA, plus *K* scalars.

## Repository structure

```
FedBank/
├── train.py                 # entry point: one stream, one label budget, one seed
├── configs/                 # iamata25.yaml (main stream), iamata25b.yaml (second joining order)
├── fedbank/
│   ├── operator.py          # the operator Π: Read, the adapter's placement (Learn) and Publish
│   ├── hospital.py          # one hospital joining: Read, Weigh, Learn, Publish (Algorithm 1)
│   ├── model.py             # a hospital's network W0 + S_t(w) + B A - B0 A0 and its head
│   ├── bank.py              # the append-only expert bank
│   ├── panels.py            # the class-balanced panel of a hospital's labelled images
│   ├── head.py              # the shared head recipe (gradient step from zero, cosine scale)
│   ├── metrics.py           # accuracy, balanced accuracy, macro AUROC
│   ├── data.py              # the hospital stream, label budgets, deterministic loaders
│   ├── vit.py               # frozen ViT whose linear layers take external low-rank updates
│   ├── config.py, utils.py
├── manifests/iamata25/      # fixed splits and budgets of the 25 hospitals (paths, labels, checksums)
├── scripts/
│   ├── datasets/            # download and preparation of the 25 datasets, data verification
│   ├── run_all.sh           # all budgets and seeds of one stream
│   └── summarise.py         # table of finished runs (mean ± SD over seeds)
├── tests/                   # unit tests of the closed-form parts
├── DATASETS.md              # dataset sources, licenses and expected layout
└── requirements.txt
```

## Installation

You need Python 3.10 and one CUDA GPU. A run peaks at about 20 GB of GPU memory at the 50% and 100% budgets and
uses less at the small ones. We used an NVIDIA RTX 6000 Ada with 48 GB.

```bash
git clone <repository-url> FedBank && cd FedBank
conda create -n fedbank python=3.10 -y && conda activate fedbank
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest -q tests          # unit tests, CPU, a few seconds
```

The pre-trained backbone `vit_base_patch16_224.augreg_in21k` is downloaded automatically from the timm / Hugging
Face hub on the first run.

## Datasets

The stream **IAMATA-25** has 25 hospitals (sites) from seven imaging families. Each hospital has its own label set.

| Family | Hospitals (in joining order) |
|---|---|
| Dermatology | ISIC-BCN, ISIC-Rosendahl, DERM12345, MILK10k, HIBA, ISIC-MSK, PAD-UFES20, ISIC-ViennaModern |
| Retinal OCT | OCTDL, OLIVES-Prime-IRF, NEH-UT-OCT, OLIVES-TREX-IRF |
| Chest X-ray | CXR-RSNA, CXR-TBX11K, CXR-Kermany3 |
| Dental panoramic | Dental-DENTEX, Dental-MOPG-Sonia, Dental-PanoraDent-MountAdora, Dental-MOPG-IbnSina |
| Breast ultrasound | BUS-BRA, BUS-UCLM, BUS-BUSI |
| GI endoscopy | GastroVision, LIMUC |
| Histopathology | SPIDER-breast |

The joining order interleaves the families (see `manifests/iamata25/stream.json`). The splits and label budgets are fixed
by the files in `manifests/iamata25/`. The images are downloaded from the original sources and organised under one data
root (default `./data`) as `data/IAMATA-25/<hospital>/...`:

```bash
pip install -r scripts/datasets/requirements.txt     # download/preparation dependencies only
python scripts/datasets/prepare_all.py --data-root data
python scripts/datasets/verify_data.py --data-root data
```

This downloads about 78 GB and writes 15.6 GB of prepared images (109,089 images). Two sources need an account:
CXR-RSNA (Kaggle) and SPIDER-breast (a gated Hugging Face dataset). For these, the scripts print the official link
and where to put the downloaded archive, and the other sources continue. The prepared images are byte-identical to
the paper's (`verify_data.py --checksums` checks this). The one exception is MOPG-7: the version used in the paper
was withdrawn by its authors, and crops cut from the revised public release differ slightly. Sources, licenses,
sizes, manual steps and the expected layout are listed in [DATASETS.md](DATASETS.md).

**Label budgets.** Budget *@B* keeps B% of each class's training images (at least one), `max(1, ceil(n_c · B / 100))`.
The subsets are nested and fixed by a per-class rank stored in the manifests, so every method and every run sees the
same images. The test sets never change.

## Training and evaluation

A quick check that everything works (the first three hospitals at the 2% budget, a few minutes):

```bash
python train.py --config configs/iamata25.yaml --budget 2 --seed 1 --data-root data --output runs/check --max-hospitals 3
```

One stream at one budget and one seed:

```bash
python train.py --config configs/iamata25.yaml --budget 10 --seed 1 --data-root data --output runs/iamata25_b10_seed1
```

All runs of the paper's main results (six budgets, seeds 1, 2 and 3) and their summary table:

```bash
bash scripts/run_all.sh                                            # IAMATA-25
BUDGETS="2 5 10" bash scripts/run_all.sh configs/iamata25b.yaml     # IAMATA-25-B: the same hospitals in a second order
python scripts/summarise.py runs/iamata25_b*_seed*
```

The hospitals join in the order of the stream. After each one, the log reports the peers it read, their learned
weights, the training losses and its test metrics. The outputs in `--output` are:

* `results.jsonl`: one record per hospital, with test accuracy, balanced accuracy and AUROC before training and
  after epochs 1, 2, 5 and 10, the training losses, the peers read and their final weights, and the publish summary
  (stored and published rank, share of the update's effect kept);
* `summary.json`: the mean over the hospitals of the final test metrics;
* `bank/<hospital>.pt`: the published experts, `{(layer, op): (B, A)}` low-rank factors of every adapted matrix;
* `heads/<hospital>.pt`: the hospitals' heads, which are local and never published;
* `config.json`, `train.log`.

An interrupted run resumes after the last hospital that finished. `--max-hospitals N` stops after the first *N*
hospitals, for quick checks.

**Settings.** All hyper-parameters are those of the paper and are listed in `fedbank/config.py`:

* backbone and adapter: frozen ViT-B/16 (AugReg, ImageNet-21k), with the fused qkv, attention output and both MLP
  matrices of every block adapted; LoRA rank *r* = 16 (48 on the fused qkv);
* training: 10 epochs, AdamW with a per-epoch cosine schedule, learning rate 1e-4 for the adapter and the head and
  1e-2 for the peer weights (no weight decay), weight decay 0.01, batch size 128 (smaller batches with at least 20
  steps per epoch on small hospitals), class-weighted cross-entropy;
* method: published rank 3*r*, 4*r* candidate directions for the adapter, a panel of at most 640 images.

Ablations of the paper can be run with `--set`, for example `--set scope=family` (read only the hospital's own
family), `--set mix=uniform` (fixed peer weights 1/K) or `--set publish_mult=0` (publish uncompressed).

## Expected results

The mean over the 25 hospitals of the final test metrics, as mean ± standard deviation over seeds 1, 2 and 3. These
values are computed from the paper's runs.

| Stream | Budget | Balanced accuracy | AUROC | Accuracy | Time per run |
|---|---:|---:|---:|---:|---:|
| IAMATA-25 | 2% | 57.8 ± 0.4 | 84.2 ± 0.3 | 67.1 ± 0.4 | 1.0 h |
| IAMATA-25 | 5% | 65.9 ± 0.3 | 89.1 ± 0.4 | 73.2 ± 0.4 | 1.3 h |
| IAMATA-25 | 10% | 70.0 ± 0.7 | 91.2 ± 0.5 | 76.3 ± 0.4 | 1.6 h |
| IAMATA-25 | 20% | 74.5 ± 1.2 | 92.7 ± 0.6 | 78.6 ± 0.8 | 1.9 h |
| IAMATA-25 | 50% | 79.0 ± 0.3 | 94.6 ± 0.1 | 81.8 ± 0.3 | 2.9 h |
| IAMATA-25 | 100% | 81.4 ± 0.2 | 95.2 ± 0.1 | 83.3 ± 0.3 | 5.2 h |
| IAMATA-25-B | 2% | 57.1 ± 0.9 | 83.2 ± 0.3 | 66.6 ± 0.3 | 1.1 h |
| IAMATA-25-B | 5% | 65.1 ± 1.6 | 88.6 ± 0.5 | 72.9 ± 1.4 | 1.3 h |
| IAMATA-25-B | 10% | 70.0 ± 0.7 | 90.6 ± 0.2 | 76.1 ± 0.7 | 1.6 h |

Times are for one run (25 hospitals) on one RTX 6000 Ada.

## Reproducibility

Runs are deterministic. All generators are seeded, cuDNN and the attention kernel run in deterministic mode, and the
data loaders and panels are seeded per hospital, independently of the joining order. Two runs with the same
configuration on the same hardware and software give identical results. We checked that this code reproduces the
paper's runs bit for bit (test metrics, losses, peer weights, published experts and heads of all 25 hospitals of
IAMATA-25 at 2% with seed 1, and of IAMATA-25-B at 2% with seed 2). Bit-for-bit equality with the paper's runs
also requires the library versions in `requirements.txt` and `num_workers: 8`, because the number of data-loader
workers is part of the augmentation random stream. Each hospital's panel is drawn by a hash of image identifiers.
These are the image names at the time of the paper's runs (`panel_key_prefix` in the manifest), so the panels do not
depend on where the data are stored.

## Citation

```bibtex
@inproceedings{fedbank2027,
  title     = {Read, Don't Copy: FedBank Shares Published Adapters Across Hospitals Without Co-Training},
  author    = {Sharshar, Ahmed and Naseeb, Khadija and Guizani, Mohsen},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {under review}
}
```

## License and acknowledgements

The code is released under the [MIT License](LICENSE). The ViT with external low-rank updates is adapted from
[Mammoth](https://github.com/aimagelab/mammoth) and [timm](https://github.com/huggingface/pytorch-image-models); see
[NOTICE.md](NOTICE.md). The datasets keep their own licenses (see [DATASETS.md](DATASETS.md)).
