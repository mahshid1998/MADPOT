<div align="center">
<h2>ICIAP 2025, Oral Presentation<br> "MADPOT: Medical Anomaly Detection with CLIP Adaptation and Partial Optimal Transport"</h2>

<p>
  <a href="https://scholar.google.com/citations?user=7XWvNE4AAAAJ&hl=en">Mahshid Shiri</a>, 
  <a href="https://scholar.google.com/citations?user=VmjUxckAAAAJ&hl=en">Cigdem Beyan</a>,   
  <a href="https://scholar.google.com/citations?user=yV3_PTkAAAAJ&hl=en">Vittorio Murino</a> 
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2503.11609-b31b1b.svg)](https://arxiv.org/abs/2507.06733)

</div>

>**Abstract.** Medical anomaly detection (AD) is challenging due to diverse imaging modalities, anatomical variations, and limited labeled data. We propose a novel approach combining visual adapters and prompt learning with Partial Optimal Transport (POT) and contrastive learning (CL) to improve CLIP’s adaptability to medical images, particularly for AD. Unlike standard prompt learning, which often yields a single representation, our method employs multiple prompts aligned with local features via POT to capture subtle abnormalities. CL further enforces intra-class cohesion and inter-class separation. Our method achieves state-of-the-art results in few-shot, zero-shot, and cross-dataset scenarios without synthetic data or memory banks.
> <center><img src="images/diagram.png "width="80%"></center>

### Install Dependencies
Create a virtual environment and install requirements via:
```
conda create -n madpot python=3.9
conda activate madpot
pip install -r requirements.txt
```
**ℹ️ Note**: This project uses Python `3.9.23`. Also, we used a Single NVIDIA GTX 4090 for the experiments.

### Pretrained model
- CLIP: Download  [CLIP_ckpt](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt ) and put it under `CLIP/ckpt` folder

- MADPOT: Download [MADPOT checkpoint](https://www.dropbox.com/scl/fi/uu3j9jyj54oh9cnfl7wsi/ckpt.zip?rlkey=n4js21y53elnap7a1yemggxs0&st=oozfsm0q&dl=0) and put it under `ckpt` folder. The checkpoints are for 16 samples.


### Get the Datasets
The repository requires datasets to be formatted as per the MVFA guidelines. 
Please follow the instructions [here](https://github.com/MediaBrain-SJTU/MVFA-AD/blob/main/README.md#medical-anomaly-detection-benchmark) to do so.

### Project Structure
```
MADPOT
├─ ckpt
│  ├─ Liver.pth
│  └─ Brain.pth
│  ├─ Histopathology.pth
│  └─ Retina_RESC.tar.pth
│  ├─ Retina_OCT2017.pth
│  └─ Chest.pth
├─ CLIP
│  ├─ ckpt
│  │  └─ ViT-L-14-336px.pt
│  ├─ model_configs
│  │  └─ ViT-L-14-336.json
│  ├─ adapter_OT.py
│  ├─ clip.py
│  ├─ model.py
│  ├─ modified_resnet.py
│  ├─ openai.py
│  ├─ tokenizer.py
│  └─ transformer.py
│  └─ bpe_simple_vocab_16e6.txt.gz
├─ data
│  ├─ Brain_AD
│  │  ├─ valid
│  │  └─ test
│  ├─ ...
│  └─ Retina_RESC_AD
│     ├─ valid
│     └─ test
├─ dataset
│  ├─ fewshot_seed
│  │  ├─ Brain
│  │  ├─ ...
│  │  └─ Retina_RESC
│  ├─ data_loader_few_shot.py
│  ├─ data_loader_zero_shot.py
├─ Prompt
│  ├─ OT_learner.py
│  ├─ prompt_chooser.py
├─ images
│  ├─ diagram.png
├─ key.json
├─ readme.md
├─ train.py
├─ test.py
└─ utils.py
└─ requirements.txt

```
### Experiment Tracking
This project uses [Weights & Biases (WandB)](https://wandb.ai/home) for experiment tracking. To enable WandB logging,go to your WandB settings and copy your API key and paste it in key.json file. 

### Training
The entrypoint of this repository is `train.py`. for quick start you can simply run:

`python train.py --obj $target-object --shot $few-shot-number --setup few`

For training in zero shot setting you can run:

`python train.py --obj $held-out-dataset --setup zero`


Here is a snapshot of `--help`:
```
  --exp_name                 Experiment name.
  --model_name               Vision backbone to use. Choices: 'ViT-B-16-plus-240', 'ViT-L-14-336'. Default: 'ViT-L-14-336'.
  --pretrain                 Pretraining source. Choices: 'laion400m', 'openai'. Default: 'openai'.
  --obj                      target dataset for few shot (it should be in CLASS_INDEX), dataset out for zero shot. Default: 'Liver'.
  --data_path                Path to dataset root. Default: './data/'.
  --batch_size               Training batch size. Default: 16.
  --save_model               Whether to save model checkpoints.
  --save_path                Path to save models. Default: './ckpt/'.
  --img_size                 Input image size. Default: 240.
  --epoch                    Number of training epochs. Default: 60.
  --learning_rate            Learning rate. Default: 0.001.
  --features_list            List of layers for applying adapter and projection(24). Default: [12, 24].
  --seed                     Random seed. Default: 111.
  --shot                     Number of training samples per class (few-shot setting). Default: 16.
  --iterate                  few shot samples indices for reproducibility.
  --visionA                  Adapter architecture type. Default: 'MFCFC'.

  --text_mood                Prompt learning strategy. Choices: 'fix', 'learnable'. Default: 'learnable'.
  --prompt_strategy          The prompt strategy for training: (Partial)optimal transport (i.e. ot), tradeoff (cl + ot), normal (cl), fix. Default='tradeoff'.
  --N                        Number of learnable prompts per class. Default=4.
  --n_ctx                    Len of learnable tokens. Default=4.
  --partial                  The transport ratio(range in [1.0,0)), if set to 1.0, it would be ot. Default=0.8.
  
  --setup                    Zero-shot or few-shot scenario for training. Default=few.
```
### Testing
You can run the following:

`python test.py --obj $target-object --shot $few-shot-number`

### Acknowledgements
This repo builds upon [PLOT](https://github.com/CHENGY12/PLOT) and [MVFA](https://github.com/MediaBrain-SJTU/MVFA-AD/tree/main), so huge thanks to the authors!

We acknowledge the financial support  of the PNRR project FAIR - Future AI Research (PE00000013), under the NRRP MUR program funded by the NextGenerationEU.

### Citation  
Please cite this work as follows if you find it useful!
```bibtex
@article{shiri2025madpot,
  title={MADPOT: Medical Anomaly Detection with CLIP Adaptation and Partial Optimal Transport},
  author={Shiri, Mahshid and Beyan, Cigdem and Murino, Vittorio},
  journal={arXiv preprint arXiv:2507.06733},
  year={2025}
}
```
