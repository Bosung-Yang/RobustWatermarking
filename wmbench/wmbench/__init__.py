"""wmbench: robustness benchmark of image watermarks under classical distortions.

Stages
------
1. embed / generate : write watermarked images (and their unwatermarked counterparts) to the run dir
2. attack + detect  : apply single distortions, intensity sweeps and ordered compositions, then decode
3. analysis         : bit accuracy, TPR@FPR, order effects, per-bit robustness
"""

__version__ = "0.1.0"
