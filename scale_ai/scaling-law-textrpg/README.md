# Mini-TextRPG Scaling Law Project

This project explores the Chinchilla scaling law using a nanoGPT-based Decoder-only Transformer model trained on synthetic TextRPG log data.
We train 4 differently scaled models (Tiny, Small, Medium, Large) on varying sizes of data and plot their validation loss against the parameter count to derive the scaling exponent $\alpha$.

## Execution Sequence

1. Install requirements:
`pip install -r requirements.txt`

2. Prepare Data:
`python data/textrpg/prepare.py`

3. Train Models:
`python train.py --config config/train_tiny.py`
`python train.py --config config/train_small.py`
`python train.py --config config/train_medium.py`
`python train.py --config config/train_large.py`

4. Plot Scaling Law:
`python utils/plot.py`

5. Sample / Inference:
`python sample.py --prompt "[SYSTEM] 깊은 숲속에 도달했습니다. 무기는 부러진 검뿐입니다. 당신의 다음 행동은?"`
