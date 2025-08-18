# Master Thesis: Benchmarking Foundation Models for Network Traffic Analysis

This repo contains code for my master thesis of MAI program (ECS track). It includes preprocessing, pretraining, fine-tuning, and evaluation of various models (BERT, Mamba, FS-Net, etc.) applied to network traffic analysis.


## Project Structure
```
baseline/                  # Baseline models
├── att-lstm.py            # Attention-based LSTM implementation
└── fs_net.py              # FS-Net baseline model

fine_tuning/               # Fine-tuning scripts
├── ft_bert.py             # Fine-tune pretrained BERT
├── ft_bert_tta.py         # Fine-tune BERT with Test-To-Accuracy (TTA) record
├── ft_mamba.py            # Fine-tune pretrained Mamba
└── ft_mamba_tta.py        # Fine-tune Mamba with TTA record

predictions/               # Saved predictions

preprocessing/             # Preprocessing scripts
├── preprocess_baseline.py # Preprocessing pipeline for baseline models
├── preprocess_finetune.py # Preprocessing pipeline for fine-tuning
└── preprocess_pretrain.py # Preprocessing pipeline for pretraining

pretraining/               # Pretraining scripts
├── bert_train.py          # Pretraining BERT on traffic data
├── build_dataset_bert.py  # Build dataset for BERT pretraining
└── mamba_train.py         # Pretraining Mamba on traffic data

tokenizer/                 # Tokenizer and vocab utilities
├── spm_toy.model          # SentencePiece model
├── spm_toy.vocab          # SentencePiece vocabulary
└── vocab_process.py       # Tokenizer processing script

tta/                       # TTA results
```


**Note**: The preprocessing part was converted from Jupyter notebooks (.ipynb) to Python scripts (.py). It is recommended to run the code step by step in notebooks to avoid generating many unwanted intermediate files.

## Requirements

- Linux
- NVIDIA GPU
- Python >= 3.10
- CUDA: 12.4 for pretraining 12.8 for fine-tuning  
- torch >= 2.4    
- transformers[torch], datasets, sentencepiece, mamba_ssm, causal_conv1d
- scapy
- tcpdump
- tshark  

**Note:** `mamba_ssm` and `causal_conv1d` should be installed from their official repositories by downloading and installing the appropriate `.whl` files matching your environment instead of directly `pip install xxx`.