# CCS-LLE Reproduction

This repository contains a reproduction and experimental implementation of the CCS-LLE low-light image enhancement framework.

The project focuses on reference-guided low-light image enhancement and restoration. It includes model scripts, evaluation scripts, visualization tools, checkpoint folders, training outputs, and validation results.

## Overview

CCS-LLE is organized around a multi-stage image enhancement pipeline. The current implementation includes components for reference-based illumination enhancement, appearance transfer, and super-resolution-style reconstruction.

The repository also contains scripts for joint fine-tuning, quantitative evaluation, visual analysis, and validation result generation.

## Features

- Reference-guided low-light enhancement reproduction
- Joint model structure with multiple enhancement submodules
- Training and fine-tuning scripts
- Evaluation scripts for RefIE and RefSR modules
- Visualization of training and validation results
- LPIPS-based perceptual quality analysis
- Error-map visualization for restored images
- Checkpoint and experiment result management

## Repository Structure

```text
.
├── ckpt/
│   └── model checkpoints
├── correlation_package/
│   └── correlation-related CUDA/C++ extension files
├── runs/
│   └── experiment logs
├── train_results/
│   └── training outputs
├── utils/
│   └── utility functions
├── validation_result/
│   └── validation outputs
├── PWCNet.py
├── analyze_refat.py
├── analyze_sr_uv.py
├── eval_refie.py
├── eval_refsr.py
├── gpu_mem_track.py
├── image_utils.py
├── loadDataset.py
├── model_init.py
├── myLoss.py
├── rawNoise.py
├── ref_SR_deshape_clean.py
├── ref_exposure_combine_clean.py
├── run_experiment.py
├── run_joint_finetuning.py
├── test-3ref-clean.py
├── test_device.py
├── test_flow_sample_refine_res_clean.py
├── torch_msssim.py
├── train_visual_complete.py
└── README.md
```

## Main Files

| File | Description |
|---|---|
| `run_experiment.py` | Demonstration script for initializing the joint CCS-LLE model, running a short fine-tuning process, and visualizing validation results. |
| `run_joint_finetuning.py` | Joint fine-tuning script for the combined enhancement pipeline. |
| `eval_refie.py` | Evaluation script for the reference-based illumination enhancement module. |
| `eval_refsr.py` | Evaluation script for the reference-based super-resolution or reconstruction module. |
| `PWCNet.py` | Optical-flow-related network module used for image alignment or motion estimation. |
| `loadDataset.py` | Dataset loading utilities. |
| `image_utils.py` | Image processing and utility functions. |
| `myLoss.py` | Custom loss functions used during training. |
| `torch_msssim.py` | MS-SSIM implementation for image quality measurement. |
| `gpu_mem_track.py` | GPU memory tracking utility. |
| `train_visual_complete.py` | Visualization script for training results. |

## Requirements

Recommended environment:

- Python 3.8 or later
- PyTorch
- torchvision
- NumPy
- Matplotlib
- Pillow
- LPIPS

Install common dependencies with:

```bash
pip install torch torchvision numpy matplotlib pillow lpips
```

If CUDA-related extensions in `correlation_package/` are used, make sure the CUDA version, PyTorch version, and compiler environment are compatible.

## How to Run

Clone this repository:

```bash
git clone https://github.com/junethebest/ccs-lle.git
cd ccs-lle
```

Run the demonstration experiment:

```bash
python run_experiment.py
```

For joint fine-tuning, run:

```bash
python run_joint_finetuning.py
```

For evaluation, run the corresponding evaluation script, for example:

```bash
python eval_refie.py
python eval_refsr.py
```

Please check and modify dataset paths, checkpoint paths, and output directories in the scripts before running.

## Data and Checkpoints

The project expects training or validation data to be organized according to the dataset-loading logic in `loadDataset.py` and related scripts.

Model checkpoints can be placed under:

```text
ckpt/
```

Training logs and generated outputs are stored under folders such as:

```text
runs/
train_results/
validation_result/
```

Large datasets and generated experiment outputs are not recommended to be tracked directly by Git.

## Results

The repository contains saved training and validation results. Typical outputs include:

- Enhanced images
- Reference-guided restoration results
- Validation images
- Error maps
- Perceptual quality analysis results
- Quantitative evaluation outputs

You can place selected result images in a dedicated folder such as `docs/figures/` and display them in this README using:

```markdown
![Result Example](docs/figures/example_result.png)
```

## Notes

This repository is mainly for reproduction and experimental study. Some scripts may require path adjustment before running on a new machine.

For stable reproduction, please check:

- Dataset path
- Checkpoint path
- CUDA availability
- PyTorch version
- Required CUDA extension compilation
- Output directory settings

## Possible Improvements

- Add a `requirements.txt` file
- Add command-line arguments for dataset and checkpoint paths
- Separate training, evaluation, and visualization configs
- Add example input/output images to the README
- Provide pretrained checkpoint download instructions
- Add a short explanation of each submodule in the CCS-LLE pipeline

## License

This project is released for academic and research purposes.
