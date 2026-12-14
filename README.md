# Lattice AlphaFold

A teaching toy in three interactive pages: a hidden 2D lattice protein universe, a miniature AlphaFold trained on it,
and that network running in your browser. Everything runs client-side; no server is needed.

| Step | Page | What it shows |
|---|---|---|
| 1 | [Lattice Protein Universe](https://pellarin.github.io/lattice-alphafold/universe.html) | The hidden force field and the dataset |
| 2 | [Inside a Lattice AlphaFold](https://pellarin.github.io/lattice-alphafold/inside.html) | The trained model and its internals for proteins of unknown structure, with pLDDT and PAE |
| 3 | [Fold your own sequence](https://pellarin.github.io/lattice-alphafold/) | Inference: type any 12-letter sequence of A and B, build an MSA from the sequence database, and get a predicted fold with its pLDDT and PAE. Then reveal the hidden ground truth and check whether the prediction was right |

[![Workflow of the lattice AlphaFold](docs/workflow.svg)](https://pellarin.github.io/lattice-alphafold/workflow.html)

**[Interactive version](https://pellarin.github.io/lattice-alphafold/workflow.html):** click any box for a page that explains it.

*How it fits together, shown for the sequence BBAABABABBAA.*
- **Top row:** the hidden universe. Its physics, the exact energy spectrum of one sequence, and example folds from the dataset.
- **Middle row:** training. An MSA, the pair representation as a contact map (predicted above the diagonal, native below),
  the four structure-module layers converging on the fold, and the loss curves.
- **Bottom row:** the playground.
  - The split of all 4,096 sequences.
  - How accuracy grows with MSA depth on the unknown group.
  - The prediction with its pLDDT and PAE.
  - The comparison with the hidden native fold.

  BBAABABABBAA is in the homology group, so its structure was never used in training.

## The toy universe

- **Proteins** are chains of 12 residues on a 2D square lattice, each residue A or B (4,096 possible sequences, all of them proteins).
- **Hidden physics.** A random multi-body force field, which the network never sees, decides how each sequence folds. It has three terms:
  - contacts, which depend on each residue's local sequence context;
  - bending, which depends on context and is chiral (strength 0.8, see *A more chiral universe* below);
  - burial.
- **Exact folding.** All 30,073 self-avoiding conformations are enumerated, so every sequence has an exact ground state.
  A protein is *folding* when its ground state is separated from the next-best conformation by at least 0.3 energy units, which
  amounts to an experimental temperature of about 0.3; the others are *non-folding*. Only folding proteins have a structure to
  determine, so only they enter the dataset, and below "protein" means a folding protein.
  This holds for 1,978 sequences, in 1,090 folds.
- **MSAs.** A sequence's MSA holds the sequences whose own ground state lies within 2 energy units of the protein's fold.
  These are the toy's homologues: different sequences compatible with the same structure.

## A more chiral universe

The first version of the universe had a weak bending term (strength 0.4, against 1.5 for contacts). A fold and its mirror image then
had nearly the same energy, and the network often predicted the mirror image of the right fold. Doubling the bending strength to 0.8
separates them and changes the universe as a whole:

| | Bending 0.4 (before) | Bending 0.8 (now) |
|---|---|---|
| Folding proteins / folds | 1,604 / 755 | 1,978 / 1,090 |
| Mirror image above the native fold (median energy) | 1.25 | 3.20 |
| Proteins whose mirror image is the second-lowest conformation | 19% | 6% |
| Known structures trained on | 577 | 711 |
| Homology group: right fold / mirror image | 85% / 8.5% | 91% / 2.5% |
| Unknown group: right fold / mirror image | 70% / 11.4% | 84% / 2.4% |

Part of the gain comes from the larger universe (more proteins, so more known structures to train on), not only from chirality.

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
- **What we know (the 40/30/30 split).** Like real proteins, only part of the universe has a known structure. The split uses sequences only:
  - *known structures*, 40% (791): a random sample; 711 are trained on and 80, from separate folds, are held out to choose the checkpoint;
  - *homology group*, 30% (593): the proteins whose sequence search (their MSA) finds the closest proteins of known structure;
  - *unknown group*, 30% (594): the rest, sequence only; their search finds no close protein of known structure, or none at all.

  The true structures of the 60% are used only to score predictions, never to train or to choose anything.
- **Two networks:**
  - an MSA network, trained with a random MSA depth (1-16 rows);
  - a single-sequence network, for comparison.
- **Training recipe:** 6,000 steps on the 711 known structures, fold-balanced sampling (each batch picks folds evenly, then a
  member), AdamW with a one-cycle learning rate peaking at 2×10⁻³, weight decay 10⁻², and the checkpoint that scores best on the
  80 held-out known structures.

On the unknown group, the MSA network predicts the exact lattice fold for 84% of proteins with 16 MSA rows and 22% with one row;
the single-sequence network gets 16% (see `docs/summary.json`).

![Correctly folded proteins in each group](docs/split_summary.png)

*Correctly folded proteins in each group. Every protein is predicted with the MSA network (16 MSA rows, 3 recycles); a prediction
is correct when its closest lattice conformation is exactly the native fold. Trained on 711 known structures, the network folds
91% of the homology group and 84% of the unknown group, 87% of all proteins whose structure is not known. In the unknown group,
proteins whose fold a training protein shares come out right 93% of the time, those with a fold never seen in training 80%.
Made by `pipeline/plot_split_summary.py`.*

**A caveat on confidence.** The long training fits the training set almost perfectly (99% right) and has made the pLDDT head
overconfident: on the unknown group the mean pLDDT stays at 0.91–0.94 whether the network reads 1 or 16 MSA rows, although the
right-fold rate falls from 84% to 22%. On average the predicted aligned error is right (0.27 lattice units against a true 0.27),
but residue by residue it follows the true error only loosely (correlation 0.21).

## Fewer structures, better training

With only 40% of the structures known, we compared five ways of training, all on the same 711 known structures and scored on the
homology and unknown groups (`pipeline/strategies.py`):

| Strategy | Training examples | Homology group right | Unknown group right |
|---|---|---|---|
| Known structures only (2 runs) | 711 | 78%, 77% | 60%, 58% |
| Fold-balanced sampling | 711 | 81% | 68% |
| + homology models (structure copied from the closest known hit) | 1,304 | 64% | 43% |
| + self-distillation (the network's own confident predictions) | 1,570 | 77%, 79% | 63%, 65% |
| **Fold-balanced sampling + optimised training** | **711** | **91%** | **84%** |
| Copying the closest known homolog (no network) | – | 37% | – |

![Right-fold rate for each training strategy](docs/strategies.png)

*Each point is one training run; the first four strategies train for 3,000 steps, the last for 6,000 with a higher learning rate and
stronger weight decay. Homology models hurt because nearly two thirds of them have the wrong fold; self-distillation helps a little and
fold-balancing more, but training better is what helps most. The pages use this last recipe. Full numbers: `docs/strategies.csv`.*

In the browser, the forward pass is a plain JavaScript port of the PyTorch model. It matches PyTorch to within 1e-5 in coordinates (`pipeline/check.js`).

## Repository layout

```
docs/                     the web pages (served by GitHub Pages)
  universe.html           step 1: hidden force field, exact folding and training set (self-contained)
  inside.html             step 2: the trained model and its internals
  viewer.json             step 2 data: results on the unknown group and network internals
  index.html              step 3: the playground, with its inference engine
  workflow.svg            the diagram above
  workflow.html           the clickable diagram
  split_summary.png       correctly folded proteins per group
  strategies.png, strategies.csv   the comparison of training strategies
  boxes/                  one explanatory page per box of the diagram
  msa_pae.weights.json    MSA network weights (float32, base64)
  single_pae.weights.json single-sequence network weights
  msa_pae.json, single_pae.json   weight manifests (offset and shape of each tensor)
  db.json                 all 4,096 sequences: ground-state fold, gap, energy, MSA rows, group
  summary.json            metrics on the unknown and homology groups, confidence calibration
pipeline/                 everything needed to rebuild docs/ from scratch
  core.js                 hidden force field, lattice enumeration, exact folding
  gen.js                  training dataset: proteins, native folds, MSAs
  gen_db.js               sequence database used by the page
  af_model.py             model, losses, the 40/30/30 split, training and evaluation
  train.py                trains the two networks
  strategies.py           the comparison of training strategies (strategies.png, strategies.csv)
  export_web.py           exports weights, metrics and reference outputs (step 3)
  export_viewer.py        exports results on the unknown group and network internals (step 2)
  publish.py              writes the exported files into docs/
  make_workflow.py        redraws the network-dependent pictures in workflow.svg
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
python train.py              # trains the MSA and single-sequence networks (6,000 steps each, about 30 min on 2 CPUs)
python export_web.py         # weights, metrics, calibration, reference outputs -> work/web
python export_viewer.py      # step 2 data -> work/viewer.json (copy it to ../docs)
node check.js work/web       # JavaScript forward pass against PyTorch
python publish.py            # copy into ../docs
cp work/viewer.json ../docs/
python plot_split_summary.py # split_summary.png
python make_workflow.py      # network-dependent pictures in workflow.svg
python make_overview.py      # workflow.html and the box pages
```

Steps 2 and 3 use the same two networks. Step 1 needs no data file: it generates its universe in the browser from the same seed.

The dataset and database are deterministic. The force field is generated from a fixed seed (`seed: 1`) in `core.js`, so the
same hidden universe is rebuilt every time. Change the seed or the strengths of the energy terms in `gen.js` and `gen_db.js` to
create a new universe and retrain.

## Licence

MIT (see `LICENSE`).
