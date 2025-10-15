# Continual Learning for Portable NIR Spectral Calibration: Iron Content Quantification in Bauxite

## Project Description

This project implements a continual learning framework for regression tasks on near-infrared (NIR) spectral data. It is designed to train a model on a sequence of different datasets (tasks) while mitigating catastrophic forgetting. The core model is a `symlet` network, a U-Net-like architecture that uses Symlet wavelets for downsampling and upsampling.

The continual learning strategy combines several techniques:

* **Symlet-U-Net for Feature Extraction**: A novel U-Net architecture is used to capture hierarchical spectral features. It integrates Symlet wavelet decomposition (specifically Sym6) in the encoder and reconstruction in the decoder. This process separates the spectral signal into approximation (smooth trend) and detail (sharp fluctuations) components.

* **HRA-ALS for Data Preprocessing**: A novel baseline correction algorithm, Huber-Regularized Adaptive Asymmetric Least Squares (HRA-ALS), is proposed to improve data stability and suppress random noise. This method enhances the traditional Asymmetric Least Squares (ALS) approach by using a Huber-like weighting function to mitigate noise spikes and an adaptive regularization strategy to dynamically control smoothness, resulting in higher quality data for modeling.

* **Generative Feature Replay for Incremental Learning**: To mitigate catastrophic forgetting, the framework uses a generative feature replay strategy. A conditional Generative Adversarial Network (GAN) is trained at the end of each learning task to approximate the feature distribution of that task. In subsequent learning stages, this generator produces pseudo-features that mimic past data, allowing the model to retain prior knowledge without needing to access or store the original raw data.


## How to Run

First, you need to install all the necessary dependencies from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

Then, you can start the entire training and evaluation process by running the main script:

```bash
python task_last_symn_last_fold_replay.py
```

## Results

The training and evaluation results will be saved in the `the_last/last/model_last_fold/` directory. For each fold of the cross-validation, a subdirectory will be created. These directories will contain:

  - Model checkpoints for each task (`task{i}_{fold}.pth`).
  - Generator and Discriminator models (`generator_task{i}_{fold}.pth`, `discriminator_task{i}_{fold}.pth`).
  - Saved model parameters and Fisher information for EWC (`model_params{i}_{fold}.pth`, `fisher_info_task_{i}_{fold}.pth`).
  - A comprehensive training log (`train.log`) that records the process and performance metrics (MSE, RMSE, MAE, R2) for each task.

## File Structure

The following is a description of the functions of each file in the project:

  - **`the_last/last/model_last_fold/`**: This directory will save all training and testing results, including model checkpoints and log files for each cross-validation fold.
  - **`data_last_distance_fold.py`**: Contains the `EnhancedSpectrumDataset` class for loading NIR spectral data. It handles data splitting for cross-validation and implements a wide range of preprocessing techniques such as SNV, Savitzky-Golay filtering, MSC, derivatives, wavelet denoising, and baseline correction.
  - **`model_symn.py`**: Contains the implementation of the primary regression model, `symlet`. This is a U-Net architecture that replaces standard pooling and upsampling layers with Symlet Wavelet Decomposition and Reconstruction layers.
  - **`models.py`**: Contains implementations for a standard 1D `UNet` model, as well as the `Generator` and `Discriminator` networks that form the GAN used for the replay mechanism.
  - **`task_last_symn_last_fold_replay.py`**: This is the main entry point of the project. It orchestrates the entire continual learning workflow across multiple tasks and cross-validation folds. It manages the training of the `symlet` model, the GAN, the EWC loss computation, and the final evaluation.
  - **`requirements.txt`**: This file lists all the Python dependencies required to run the project.

## Raise Questions

If you have any questions or suggestions, feel free to raise them.

Contact emails: liangzou@cumt.edu.cn
