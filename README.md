# Lattice AlphaFold

A teaching toy in three interactive pages: a hidden 2D lattice protein universe, a miniature AlphaFold trained on it,
and that network running in your browser. Everything runs client-side; no server is needed.

| Step | Page | What it shows |
|---|---|---|
| 1 | [Lattice Protein Universe](https://pellarin.github.io/lattice-alphafold/universe.html) | The hidden force field and the training set |
| 2 | [Inside a Lattice AlphaFold](https://pellarin.github.io/lattice-alphafold/inside.html) | The trained model and its internals for test proteins, with pLDDT and PAE |
| 3 | [Fold your own sequence](https://pellarin.github.io/lattice-alphafold/) | Inference: type any 12-letter sequence of A and B, build an MSA from the sequence database, and get a predicted fold with its pLDDT and PAE. Then reveal the hidden ground truth and check whether the prediction was right |

[![Workflow of the lattice AlphaFold](docs/workflow.svg)](https://pellarin.github.io/lattice-alphafold/workflow.html)

**[Interactive version](https://pellarin.github.io/lattice-alphafold/workflow.html):** click any box for a page that explains it.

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

![Correctly folded proteins in each set](docs/split_summary.png)

*Correctly folded proteins in the training, validation and test sets (sets split by fold, 80/10/10). Every protein is predicted
with the MSA network (16 MSA rows, 3 recycles); a prediction is correct when its closest lattice conformation is exactly the native
fold. The network gets 77% of the training proteins right, so it does not simply memorise them, and 69% of the test proteins, whose
folds it never saw. The validation and test sets are small, so a few difficult folds move their percentages by several points.
Made by `pipeline/plot_split_summary.py`.*

In the browser, the forward pass is a plain JavaScript port of the PyTorch model. It matches PyTorch to about 1e-6 in coordinates (`pipeline/check.js`).

## Repository layout

```
docs/                     the web pages (served by GitHub Pages)
  universe.html           step 1: hidden force field, exact folding and training set (self-contained)
  inside.html             step 2: the trained model and its internals
  viewer.json             step 2 data: test-set results and network internals
  index.html              step 3: the playground, with its inference engine
  workflow.svg            the diagram above
  workflow.html           the clickable diagram
  split_summary.png       correctly folded proteins per set
  boxes/                  one explanatory page per box of the diagram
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
  export_web.py           exports weights, metrics and reference outputs (step 3)
  export_viewer.py        exports test-set results and network internals (step 2)
  publish.py              writes the exported files into docs/
  make_overview.py        builds workflow.html and the box pages from workflow.svg
  plot_split_summary.py   the figure of correctly folded proteins per set (split_summary.png)
  engine.js, check.js     JavaScript forward pass and its check against PyTorch
```

## Running the pages locally

Steps 2 and 3 load their data with `fetch`, which browsers block for files opened directly from disk. Serve the folder instead:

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
python export_viewer.py      # step 2 data -> work/viewer.json (copy it to ../docs)
node check.js work/web       # JavaScript forward pass against PyTorch
python publish.py            # copy into ../docs
```

Steps 2 and 3 use the same two networks. Step 1 needs no data file: it generates its universe in the browser from the same seed.

The dataset and database are deterministic. The force field is generated from a fixed seed (`seed: 1`) in `core.js`, so the
same hidden universe is rebuilt every time. Change the seed or the strengths of the energy terms in `gen.js` and `gen_db.js` to
create a new universe and retrain.

## Licence

MIT (see `LICENSE`).
