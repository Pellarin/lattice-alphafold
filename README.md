# Lattice AlphaFold Playground

A teaching toy: a miniature AlphaFold trained on a hidden 2D lattice protein universe, running entirely in your browser.
Type any 12-letter sequence of A and B, build an MSA from the sequence database, and watch the network predict a fold
with its pLDDT and PAE. Then reveal the hidden ground truth and see whether the prediction was right.

**Live page:** https://pellarin.github.io/lattice-alphafold/

![Workflow of the lattice AlphaFold](docs/workflow.svg)

*How it fits together, shown for the sequence BBAABABABBAA.*
- **Top row:** the hidden universe. Its physics, the exact energy spectrum of one sequence, and example folds from the dataset.
- **Middle row:** training. An MSA, the pair representation as a contact map (predicted above the diagonal, native below),
  the four structure-module layers converging on the fold, and the loss curves.
- **Bottom row:** the playground.
  - The split of all 4,096 sequences.
  - How accuracy grows with MSA depth on the test set.
  - The prediction with its pLDDT and PAE.
  - The comparison with the hidden native fold.

  BBAABABABBAA is a training sequence, so its near-perfect prediction is an illustration, not a test.

## The toy universe

- **Proteins** are chains of 12 residues on a 2D square lattice, each residue A or B (4,096 possible sequences).
- **Hidden physics.** A random multi-body force field, which the network never sees, decides how each sequence folds. It has three terms:
  - contacts, which depend on each residue's local sequence context;
  - bending, which depends on context and is chiral;
  - burial.
- **Exact folding.** All 30,073 self-avoiding conformations are enumerated, so every sequence has an exact ground state.
  A sequence counts as a *protein* when its ground state is separated from the next-best conformation by at least 0.3 energy units.
  This holds for 1,604 sequences.
- **MSAs.** A sequence's MSA holds the sequences whose own ground state lies within 2 energy units of the protein's fold.
  These are the toy's homologues: different sequences compatible with the same structure.

## The network

A small PyTorch re-implementation of the AlphaFold 2 architecture, cut down to 2D:

- **Inputs:** an MSA representation and a pair representation.
- **Evoformer:** 4 blocks with
  - row attention with pair bias,
  - column attention,
  - outer product mean,
  - triangle multiplicative updates, outgoing and incoming,
  - transitions.
- **Structure module:** 2D invariant point attention on residue frames (angle + position), 4 layers with shared weights.
- **Losses:** FAPE, distogram, and pLDDT and PAE confidence heads. The confidence heads read detached representations, so they don't change the structure.
- **Recycling:** up to 3 recycles.
- **Data split:** the proteins are split by fold, 80/10/10 into train/validation/test. A test protein never shares its fold with a training protein.
- **Two networks:**
  - an MSA network, trained with random MSA depth (1-16 rows) so that its confidence reflects how much evolutionary information it was given;
  - a single-sequence network, for comparison.

On the test folds, the MSA network predicts the exact lattice fold for 69% of proteins with 16 MSA rows and 24% with one row
(see `docs/summary.json`).

In the browser, the forward pass is a plain JavaScript port of the PyTorch model. It matches PyTorch to about 1e-6 in coordinates (`pipeline/check.js`).

## Repository layout

```
docs/                     the web page (served by GitHub Pages)
  index.html              page and inference engine, self-contained
  msa_pae.weights.json    MSA network weights (float32, base64)
  single_pae.weights.json single-sequence network weights
  msa_pae.json, single_pae.json   weight manifests (offset and shape of each tensor)
  db.json                 all 4,096 sequences: ground-state fold, gap, energy, MSA rows, train/val/test split
  summary.json            test-set metrics and confidence calibration
pipeline/                 everything needed to rebuild docs/ from scratch
  core.js                 hidden force field, lattice enumeration, exact folding
  gen.js                  training dataset: proteins, native folds, MSAs
  gen_db.js               sequence database used by the page
  af_model.py             model, losses, training and evaluation
  train.py                trains the two networks
  export_web.py           exports weights, metrics and reference outputs
  publish.py              writes the exported files into docs/
  engine.js, check.js     JavaScript forward pass and its check against PyTorch
```

## Running the page locally

The page loads its weights with `fetch`, which browsers block for files opened directly from disk. Serve the folder instead:

```
cd docs
python -m http.server 8000
# open http://localhost:8000
```

## Publishing with GitHub Pages

In the repository settings, go to **Pages** and choose **Deploy from a branch**. Then select branch `main` and folder `/docs`.

## Rebuilding everything

Requires Node.js (18 or later) and Python with `numpy` and `torch` (`pip install -r pipeline/requirements.txt`).

```
cd pipeline
mkdir -p work
node gen.js work 12 2        # dataset: native folds and MSAs (writes confs_N12.bin, data_N12_d2.json)
node gen_db.js work          # sequence database for the page (db_N12.json)
python train.py              # trains msa_pae_aug (3,000 steps) and single_pae (2,500 steps) on CPU
python export_web.py         # weights, test metrics, calibration, reference outputs -> work/web
node check.js work/web       # JavaScript forward pass against PyTorch
python publish.py            # copy into ../docs
```

The dataset and database are deterministic. The force field is generated from a fixed seed (`seed: 1`) in `core.js`, so the
same hidden universe is rebuilt every time. Change the seed or the strengths of the energy terms in `gen.js` and `gen_db.js` to
create a new universe and retrain.

## Licence

MIT (see `LICENSE`).
