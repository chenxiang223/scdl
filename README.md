# SCDL-Net Core

**Spatial Clustering and Differential-Conditioned Liquid Dynamics for Hyperspectral Image Classification**

This repository contains the PyTorch implementation of the core **cluster → evolve → broadcast** block from the SCDL-Net manuscript.

1. **Cluster.** Shared 2×2 and 3×3 anchor grids define 13 spatial regions. Each spectral group learns its own soft pixel-to-anchor assignments.
2. **Evolve.** One- and four-group regional differences condition bidirectional fast/slow Liquid updates, including the equilibrium drive, time constants, and state mixture.
3. **Broadcast.** The same soft assignments project each evolved regional state back to the pixel grid before residual refinement.

## Quick start

Use Python 3.10 or newer.

~~~sh
python -m pip install -r requirements.txt
~~~

~~~python
import torch
from scdl_core import SCDLBlock

block = SCDLBlock(embed_dim=64).eval()

# Embedded features: [batch, spectral groups, height, width, channels]
features = torch.randn(2, 13, 13, 13, 64)
with torch.inference_mode():
    refined = block(features)
print(refined.shape)  # torch.Size([2, 13, 13, 13, 64])
~~~

The optional positions tensor supplies strictly increasing, normalized coordinates for the spectral groups. The default is uniform spacing on the normalized group axis. The regional differences are finite differences over spectral groups.

## Release scope

The example uses synthetic inputs and demonstrates one core block. The manuscript evaluates the block within a patch classifier. The spectral stem, classifier, shared-depth refinement, training and evaluation pipelines, datasets, and weights are outside this release.

## Citation

If you use this implementation, please cite the associated manuscript:

> Youqiang Zhang, Dengxiang Liu, Dong Zhao, Jiaxin Li, Jin Sun, Boshan Shi, and Guo Cao. *SCDL-Net: Spatial Clustering and Differential-Conditioned Liquid Dynamics for Hyperspectral Image Classification.*

## License

[MIT](LICENSE).
