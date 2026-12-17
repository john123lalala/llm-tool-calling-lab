"""LLM Lab.

transformers 5 enables Hugging Face Hub kernels by default (USE_HUB_KERNELS=YES): in training
mode it downloads and runs third-party Triton kernels (e.g. kernels-community/liger-kernels for
RMSNorm). They need a C compiler, change numerics, and are not pinned, so we turn them off
for every script that imports llmlab.
"""

import os

os.environ["USE_HUB_KERNELS"] = "NO"
