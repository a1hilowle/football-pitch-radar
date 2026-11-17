# Setup

## Primary: Google Colab (both teammates)
- Gives an NVIDIA CUDA GPU, so PyTorch and Ultralytics work with no driver setup.
- Open `notebooks/colab_quickstart.ipynb`, set Runtime > Change runtime type > GPU.
- Free-tier limits change and are not guaranteed: GPU availability, session length and idle timeouts vary. Plan for disconnects:
  - keep code, weights and training runs on Google Drive (the notebook does this),
  - train with `project=` on Drive and use `resume=True` after a disconnect,
  - test on short clips (`--max-frames 150`) before long runs,
  - run `scripts/check_gpu.py` at the start of every session.
- Use separate Drive folders or a shared Drive folder so you and your partner don't overwrite each other's runs. Put the code in GitHub and pull in Colab.

## Optional: your local PC (RX 6800)
Not needed for this project. If you want to try it anyway, as of my search in Nov 2026:
- The RX 6800 (gfx1030) is not on AMD's official ROCm GPU list. The official consumer list covers RX 7000 and RX 9000 cards; the workstation Radeon PRO W6800, which uses the same gfx1030 chip, is listed.
- On Linux, users report the RX 6800 working unofficially (for example Ubuntu 24.04).
- On Windows, AMD's official PyTorch wheels only cover RX 7000/9000. A community repo reports the RX 6800 working with nightly builds. Treat that as experimental.
- If you try it: time-box to half a day, and run `python scripts/check_gpu.py`. If it fails, go back to Colab.

Sources:
- https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/reference/system-requirements.html
- https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.3/reference/system-requirements.html
- https://github.com/ssubedir/RCOm-windows-gfx1030
- https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html

## Local CPU (tests only)
`pip install -r requirements.txt && pytest -q` runs all unit tests without a GPU or model weights.
