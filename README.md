# Discrete Diffusion on Noisy Data

**When Noise is the Signal: Discrete Diffusion as Denoising-Aware Language Modeling**

Core hypothesis: AR models memorize noise in training data. Discrete diffusion models denoise by construction. Therefore DD should outperform AR specifically when training data is corrupted, synthetic, or web-scraped.

## Key Contributions
1. First systematic comparison of AR vs discrete diffusion under controlled noise conditions
2. Memorization score metric: quantifies how much training noise models reproduce
3. Polar-code-inspired adaptive denoising schedule based on token position reliability
4. Channel coding theoretical framing (Shannon: AR = source coding, DD = channel coding)

## Project Structure
```
discrete-diffusion-noisy/
├── code/
│   ├── configs/
│   │   ├── base.yaml
│   │   ├── ar.yaml
│   │   ├── d3pm_uniform.yaml
│   │   ├── d3pm_absorbing.yaml
│   │   └── mdlm.yaml
│   └── src/
│       ├── __init__.py
│       ├── config.py
│       ├── utils.py
│       ├── noise_injector.py
│       ├── memorization.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── text_dataset.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── transformer.py
│       │   ├── ar_model.py
│       │   ├── d3pm.py
│       │   ├── mdlm.py
│       │   └── polar_schedule.py
│       ├── train.py
│       ├── evaluate.py
│       ├── run_noise_sweep.py
│       └── run_polar_analysis.py
├── experiments/
│   ├── run_noise_sweep.sh
│   ├── run_polar.sh
│   └── run_all.sh
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup
```bash
pip install -r requirements.txt
```

## Hardware
Designed for single GPU with 16GB VRAM. Models: ~10-20M params.
