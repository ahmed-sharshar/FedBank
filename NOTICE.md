# Third-party notices

* **Mammoth** (https://github.com/aimagelab/mammoth, MIT License, Copyright (c) 2020 Pietro Buzzega, Matteo
  Boschini, Angelo Porrello, Davide Abati, Simone Calderara). The Vision Transformer with externally supplied LoRA
  matrices (`fedbank/vit.py`) and the per-epoch cosine schedule (`fedbank/utils.py`) are adapted from Mammoth.
* **timm** (https://github.com/huggingface/pytorch-image-models, Apache License 2.0). The ViT architecture follows
  timm's implementation, and the pre-trained weights `vit_base_patch16_224.augreg_in21k` are loaded from the timm
  model hub.

The datasets are not part of this repository and are not relicensed by it: each dataset keeps its own license and
terms of use (see [DATASETS.md](DATASETS.md)). The files in `manifests/` list image paths, labels and checksums of
these public datasets only to fix the splits and label budgets used in the paper.
