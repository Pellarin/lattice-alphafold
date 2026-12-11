# Train the two networks used by the pages, on the 577 known training structures (af_model.SPL['train']).
#   msa    : MSA network, random MSA depth 1-16 per batch
#   single : single-sequence network (MSA depth 1)
# Both: 6,000 steps, fold-balanced sampling, peak learning rate 2e-3, weight decay 1e-2, best validation checkpoint.
# Usage: python train.py            (both)
#        python train.py msa
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_model as A

RUNS = {
    'msa': dict(S=16, depth_aug=True),
    'single': dict(S=1),
}

if __name__ == '__main__':
    for tag in (sys.argv[1:] or list(RUNS)):
        A.train(tag, **RUNS[tag])
