# LDRloss
<img src="algorithm_overview.png">

Layered Difference Representation (LDR) loss for image enhancement networks.

# Tested Environment
* Python 3.12.1
* PyTorch 2.2.0 with CUDA 12.1 and cuDNN 8.0

# Datasets
* MIT-Adobe FiveK: [Original dataset](https://data.csail.mit.edu/graphics/fivek/)
* LOL-v2: [Original dataset](https://github.com/flyywh/CVPR-2020-Semi-Low-Light)
* Mixed dataset: A combination of the LOL-v2 and MIT-Adobe FiveK datasets (details will be provided soon).

# Training
You can train the network using `LDRM_NET.py`.

The training dataset should contain two subfolders: `input` and `gt`, as shown below.

```
train/
├── input/
└── gt/
```

# Testing
You can test the network using `Test.py`.

# Pretrained Models
Two pretrained models are available in the `models_pretrained` folder with the following training configurations:

1. 1,000 epochs, alpha = 20
2. 500 epochs, alpha = 10

To use a pretrained model, copy the corresponding `final_model.pth` file to the `models` folder.

# Citation
If you find this work useful in your research, please cite our paper:

```bibtex
@article{Kim2024Access,
    author  = {Jin-Hwan Kim and Hanul Kim and Jae Sung Lim and Nam In Park},
    title   = {Local Contrast Criterion for Verifiable Image Enhancement Network: Layered Difference Representation Loss},
    journal = {IEEE Access},
    volume  = {12},
    pages   = {191682--191694},
    year    = {2024},
    doi     = {10.1109/ACCESS.2024.3513419}
}
