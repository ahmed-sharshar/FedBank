# Read, Don't Copy: FedBank Shares Published Adapters Across Hospitals Without Co-Training

Official PyTorch implementation of **FedBank**. Hospitals adopt pre-trained models years apart, each with few labels
and images it cannot share. We study *publish-once sharing*: hospitals join one at a time, adapt a shared frozen
Vision Transformer with a low-rank adapter (LoRA), **publish** it once to an append-only bank as their *expert*, and
read only what was published before them. No image, feature, label, gradient or statistic leaves a hospital, no
hospital trains with or waits for another, and a published expert never changes, so a deployed model is never
affected by the hospitals that join later.

FedBank rests on one observation: a weight update matters to a hospital only through what it does to that
hospital's activations. A single closed-form operator, the best low-rank approximation in the metric of these
activations, lets a joining hospital **read** every earlier expert into the part that acts on its own images,
**weigh** the read peers by its training loss, **learn** its own adapter on top, and **publish** a fixed-size expert
that carries what it read.

<p align="center">
  <img src="assets/Method overview.pdf" width="100%" alt="Overview of FedBank">
</p>

## Method in brief

All four steps use one operator. For an update `M` of one weight matrix and the second moment `C` of that matrix's
input tokens on a hospital's images, `Π_k(M; C)` keeps the rank-*k* part of `M` with the largest effect on these
tokens: `Π_k(M; C) = argmin_{rank N ≤ k} ‖(M − N) C^{1/2}‖_F = U_k U_kᵀ M`, where `U_k` holds the *k* leading
eigenvectors of `M C Mᵀ`. With `C = I` it is the truncated SVD; FedBank always takes `C` from the hospital that
receives or holds the update. Hospital *t*, with the bank `B_t = {E_1, …, E_K}` of the experts published before it,
does the following (Algorithm 1 of the paper).

1. **Read.** It passes a class-balanced panel of its own labelled training images (at most 640) through
   `W0 + (1/K) Σ_k E_k`, close to the network its training starts from, measures `C_t` at every adapted matrix, and
   reads every peer separately into rank *r*: `Ẽ_k = Π_r(E_k; C_t)`. The directions of a peer that its own images
   never excite are dropped.
2. **Weigh.** The read peers form the start `S_t(w) = Σ_k w_k Ẽ_k`, with frozen factors and one weight per peer
   (`w_k = 1/K` at first), shared by all adapted matrices. The weights are trained together with the adapter, on the
   same loss and mini-batches, so the hospital's labels decide how much each peer is worth. The start stays a fixed,
   weighted summand at every training step and at test time.
3. **Learn.** In every adapted matrix the network is `W_t = W0 + S_t(w) + B A − B⁰A⁰`, where `B A` is a rank-*r*
   LoRA and `B⁰A⁰` a frozen copy of its initial value, so the adapter adds exactly zero at the start and training
   starts at `W_c = W0 + S_t(w⁽⁰⁾)`. With `C_t'` the second moment at `W_c` and `G` the panel's mean cross-entropy
   gradient, the adapter is placed at `B⁰A⁰ = U Uᵀ W_c`, where `U` holds the *r* of the *4r* leading eigenvectors of
   `W_c C_t' W_cᵀ` with the largest gradient energy `‖uᵀG‖²`. The adapter, the peer weights and the head are trained
   jointly with class-weighted cross-entropy.
4. **Publish.** The trained update `U_t = S_t(w) + B A − B⁰A⁰` (rank up to `(K+2) r`) is published once as the
   fixed-size expert `E_t = Π_R(U_t; C_t*)`, `R = 3r`, with `C_t*` measured at the trained network `W0 + U_t`.
   Because `U_t` contains the start, the expert also carries what the hospital learned from its peers.

The first hospital has no peers: its start is empty and `W_c = W0`. The head stays local because it encodes the
hospital's own label set. The adapter has the rank and parameters of a standard LoRA, plus *K* scalars, and the bank
grows linearly with the number of hospitals.

## Repository structure

```
FedBank/
├── train.py                 # entry point: one stream, one label budget, one seed
├── configs/                 # iamata25.yaml (arrival order A), iamata25b.yaml (arrival order B)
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

The benchmark **IAMATA-25** is built from 25 public datasets, each standing for one hospital (site), in seven imaging
families. Every site keeps its own label set (146 classes in total) and is split by patient, lesion or radiograph
where identifiers exist. **A** and **B** are the site's positions in the two arrival orders of the paper; *Folder* is
the site's name in the code, the data root and the outputs.

| A | B | Site | Family | Classes | Train | Test | Folder |
|---:|---:|---|---|---:|---:|---:|---|
| 1 | 6 | BCN20000 | Dermatology | 8 | 9,927 | 2,486 | `ISIC-BCN` |
| 2 | 22 | OCTDL | Retinal OCT | 6 | 1,148 | 293 | `OCTDL` |
| 3 | 1 | RSNA Pneumonia | Chest X-ray | 3 | 9,000 | 1,800 | `CXR-RSNA` |
| 4 | 17 | GastroVision | GI endoscopy | 20 | 6,299 | 1,573 | `GastroVision` |
| 5 | 10 | DENTEX | Dental | 4 | 2,264 | 576 | `Dental-DENTEX` |
| 6 | 13 | SPIDER-breast | Histopathology | 18 | 9,000 | 2,677 | `SPIDER-breast` |
| 7 | 19 | Rosendahl | Dermatology | 6 | 1,780 | 446 | `ISIC-Rosendahl` |
| 8 | 8 | BUS-BRA | Breast ultrasound | 2 | 1,499 | 376 | `BUS-BRA` |
| 9 | 5 | OLIVES-Prime | Retinal OCT | 2 | 3,087 | 784 | `OLIVES-Prime-IRF` |
| 10 | 2 | TBX11K | Chest X-ray | 3 | 6,600 | 1,800 | `CXR-TBX11K` |
| 11 | 20 | DERM12345 | Dermatology | 8 | 2,308 | 636 | `DERM12345` |
| 12 | 11 | LIMUC | GI endoscopy | 4 | 2,000 | 600 | `LIMUC` |
| 13 | 7 | MOPG-7 (Sonia) | Dental | 6 | 5,089 | 1,290 | `Dental-MOPG-Sonia` |
| 14 | 15 | MILK10k | Dermatology | 10 | 4,185 | 1,046 | `MILK10k` |
| 15 | 23 | BUS-UCLM | Breast ultrasound | 3 | 541 | 142 | `BUS-UCLM` |
| 16 | 12 | NEH-UT | Retinal OCT | 3 | 1,500 | 448 | `NEH-UT-OCT` |
| 17 | 4 | Kermany | Chest X-ray | 3 | 4,659 | 1,165 | `CXR-Kermany3` |
| 18 | 24 | HIBA | Dermatology | 6 | 946 | 243 | `HIBA` |
| 19 | 21 | ISIC-MSK | Dermatology | 3 | 655 | 164 | `ISIC-MSK` |
| 20 | 9 | PanoraDent | Dental | 5 | 3,465 | 881 | `Dental-PanoraDent-MountAdora` |
| 21 | 3 | OLIVES-TREX | Retinal OCT | 2 | 4,067 | 1,176 | `OLIVES-TREX-IRF` |
| 22 | 25 | BUSI | Breast ultrasound | 3 | 360 | 90 | `BUS-BUSI` |
| 23 | 18 | PAD-UFES-20 | Dermatology | 6 | 1,815 | 454 | `PAD-UFES20` |
| 24 | 16 | MOPG-7 (Ibn Sina) | Dental | 6 | 1,921 | 497 | `Dental-MOPG-IbnSina` |
| 25 | 14 | ISIC-Vienna | Dermatology | 6 | 2,662 | 669 | `ISIC-ViennaModern` |
| | | **25 sites** | **7 families** | **146** | **86,777** | **22,312** | |

*Train* is the number of training images at the 100% budget. Order A, the main order, interleaves the families, so a
hospital finds between zero and seven earlier sites of its family. Order B sorts the same sites by training images
per class, largest first, so every family opens with its richest site. The splits and label budgets are fixed by the
files in `manifests/iamata25/`. The images are downloaded from the original sources and organised under one data root
(default `./data`) as `data/IAMATA-25/<folder>/...`:

```bash
pip install -r scripts/datasets/requirements.txt     # download/preparation dependencies only
python scripts/datasets/prepare_all.py --data-root data
python scripts/datasets/verify_data.py --data-root data
```

This downloads about 78 GB and writes 15.6 GB of prepared images (109,089 images). Two sources need an account:
RSNA Pneumonia (Kaggle) and SPIDER-breast (a gated Hugging Face dataset). For these, the scripts print the official link
and where to put the downloaded archive, and the other sources continue. The prepared images are byte-identical to
the paper's (`verify_data.py --checksums` checks this). The one exception is MOPG-7: the version used in the paper
was withdrawn by its authors, and crops cut from the revised public release differ slightly. Sources, licenses,
sizes, manual steps and the expected layout are listed in [DATASETS.md](DATASETS.md).

**Label budgets.** Budget *@B* keeps B% of each class's training images (at least one), `max(1, ceil(n_c · B / 100))`.
The paper uses B ∈ {2, 5, 10, 20, 50, 100}, down to a single image per class at 2%. The subsets are nested and fixed
by a per-class rank stored in the manifests, so every method and every run sees the same images. The test sets never
change.

## Training and evaluation

A quick check that everything works (the first three hospitals at the 2% budget, a few minutes):

```bash
python train.py --config configs/iamata25.yaml --budget 2 --seed 1 --data-root data --output runs/check --max-hospitals 3
```

One stream at one budget and one seed:

```bash
python train.py --config configs/iamata25.yaml --budget 10 --seed 1 --data-root data --output runs/iamata25_b10_seed1
```

All FedBank runs of the paper, each with the three seeds 1, 2 and 3: arrival order A at the six budgets (Table 1) and
arrival order B at 2–10% (Table 9). Each command ends with the summary table (mean ± SD over seeds):

```bash
bash scripts/run_all.sh                                            # order A: budgets 2 5 10 20 50 100
BUDGETS="2 5 10" bash scripts/run_all.sh configs/iamata25b.yaml     # order B: budgets 2 5 10
python scripts/summarise.py runs/iamata25_b*_seed*                 # summary table of finished runs, at any time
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

* backbone and adapter: frozen ViT-B/16 (AugReg, ImageNet-21k), with the fused query–key–value projection, the
  attention output projection and the two MLP layers of every block adapted; LoRA rank *r* = 16 (48 on the fused
  projection, 3.5 M trainable parameters);
* shared training recipe: 10 epochs, class-weighted cross-entropy (weights inverse to the class counts), AdamW with
  learning rate 1e-4 for the adapter and the head, weight decay 0.01, cosine schedule over the epochs, batch size 128
  (smaller batches with at least 20 steps per epoch on small hospitals), gradient-norm clipping at 100;
* head: linear, initialized by one gradient step from a zero head on half of the panel, with the step size chosen on
  the other half, then rescaled to unit-norm class vectors with a common logit scale, and trained with the adapter;
* FedBank: a panel of at most 640 training images (128 + 256 + 256, shrunk in the ratio 1 : 2 : 2 on small
  hospitals), 4*r* candidate directions for the adapter, published rank *R* = 3*r*, peer weights trained with
  learning rate 1e-2 and no weight decay.

Some ablations of the paper (Table 2) can be run with `--set`: `--set mix=uniform` (Weigh: weights fixed at 1/K),
`--set scope=family` (Scope: the own family's experts only, the family-scope variant) and `--set publish_mult=0`
(Publish: uncompressed, the rank grows). The three FedBank settings of the sensitivity study (Figure 6c) are
`pool_mult` (candidate directions, in multiples of *r*), `publish_mult` (published rank, in multiples of *r*) and
`mix_lr` (learning rate of the peer weights).

## Reproducibility

Runs are deterministic. All generators are seeded, cuDNN and the attention kernel run in deterministic mode, and the
data loaders and panels are seeded per hospital, independently of the joining order. Two runs with the same
configuration on the same hardware and software give identical results. We checked that this code reproduces the
paper's runs bit for bit (test metrics, losses, peer weights, published experts and heads of all 25 hospitals of
IAMATA-25 at 2%, in arrival order A with seed 1 and in arrival order B with seed 2). Bit-for-bit equality with the paper's runs
also requires the library versions in `requirements.txt` and `num_workers: 8`, because the number of data-loader
workers is part of the augmentation random stream. Each hospital's panel is drawn by a hash of image identifiers.
These are the image names at the time of the paper's runs (`panel_key_prefix` in the manifest), so the panels do not
depend on where the data are stored.


## License and acknowledgements

The code is released under the [MIT License](LICENSE). The ViT with external low-rank updates is adapted from
[Mammoth](https://github.com/aimagelab/mammoth) and [timm](https://github.com/huggingface/pytorch-image-models); see
[NOTICE.md](NOTICE.md). The datasets keep their own licenses (see [DATASETS.md](DATASETS.md)).
