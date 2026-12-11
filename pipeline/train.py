# Train the two networks used by the playground.
#   msa_pae_aug : MSA network, up to 16 MSA rows, random MSA depth (1-16) per batch, 3,000 steps
#   single_pae  : single-sequence network (MSA depth 1), 2,500 steps
# Usage: python train.py            (both)
#        python train.py msa_pae_aug
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_model as A

RUNS = {
    'msa_pae_aug': dict(S=16, steps=3000, depth_aug=True),
    'single_pae': dict(S=1, steps=2500),
}

if __name__ == '__main__':
    for tag in (sys.argv[1:] or list(RUNS)):
        A.train(tag, **RUNS[tag])
