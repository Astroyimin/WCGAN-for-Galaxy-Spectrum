# WCGAN-for-Galaxy-Spectrum
This repository contains the project code developed during the Asian Astro AI Workshop in Osaka, Japan.

# Structure of Model
The results in `result/` were produced with **gan.py**, in which the critic sees only the spectra. **Model.py** and **Train.py** contain a later version in which the critic also receives the physical parameters. The cbam residual block is described in **ResNet.py**.[Residual Connection](https://arxiv.org/abs/1512.03385) [GAN](https://arxiv.org/abs/1406.2661)
## Generator 
The Generator starts with a Multi-Layer Perceptron (MLP) that includes two hidden layers to extract initial features. Following the MLP, we use a ResNet-18 architecture, with an optional CBAM attention mechanism. [CBAM](https://arxiv.org/pdf/1807.06521)

## Discriminator
The Discriminator consists of an MLP and a CBAM ResNet; no batch normalisation is used in the discriminator.

# Training Script for WCGAN
We use the Wasserstein loss with weight clipping, as in the original [WGAN](https://arxiv.org/abs/1701.07875).

## Key Features:
***Wasserstein Loss*** The training leverages the Wasserstein loss function, which provides a more stable and effective training process by minimizing the Wasserstein distance between the real and generated distributions.

***Conditional GAN***
The model is conditioned on input parameters, allowing it to generate spectra that adhere to specified physical conditions, (more close to semi-unsupervised learning)thus enhancing the model's controllability and precision. Unlike traditional conditional GANs【Paper (https://arxiv.org/pdf/1411.1784)】, our model is specifically designed to generate spectra based on parameters that may be useful for observational research. The generator takes in four physical parameters—redshift, age, metallicity, and stellar mass—as input. These parameters act similarly to noise, guiding the generation of spectra.

The discriminator's role is to distinguish whether the generated spectra are real or fake. Notably, in gan.py the discriminator does not require the input parameters during training, as our goal is to predict spectra that could plausibly exist in the universe, even if they haven't been observed yet.
## Usage
Trained checkpoints are stored in `model/`. The source code used for the results is `gan.py`. `argparseinfo.py` stores hyperparameters for the newer training script.


