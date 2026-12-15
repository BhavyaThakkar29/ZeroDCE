ECE 740 project: Zero-DCE low-light image enhancement.
Data: SICE dataset (Part 1 for training, Part 2 for testing). Download it again from the source you used and place it in data/.
Setup: python -m venv .venv, then pip install -r zero_dce/requirements.txt (use --extra-index-url https://download.pytorch.org/whl/cu128 for the CUDA build of torch).
Run: train.py, enhance.py, evaluate.py, study.py are in the zero_dce folder; the trained network is in zero_dce/checkpoints.
