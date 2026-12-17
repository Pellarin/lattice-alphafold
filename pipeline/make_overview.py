# Builds docs/workflow.html (the clickable workflow diagram) and docs/boxes/*.html (one page per box).
# The diagram itself is docs/workflow.svg; each box page shows its crop of it.
import html, os, re
from box_details import MATH, CODE

here = os.path.dirname(os.path.abspath(__file__))
docs = os.path.join(here, '..', 'docs')
svg = open(os.path.join(docs, 'workflow.svg')).read()

# (slug, title, row, x, y, w, h, step page, step label, body html)
R1, R2, R3 = (56, 208), (358, 160), (610, 160)
BOXES = [
('sequence', 'Sequence', 'Universe', 45, *R1[:1], 130, R1[1], 'universe.html', 'Step 1 · The universe', '''
<p>A protein in this universe is a chain of <b>12 residues</b>, each one of two letters, <b class="a">A</b> or <b class="b">B</b>.
That makes 2<sup>12</sup> = <b>4,096 possible sequences</b>, few enough that every one of them can be folded exactly (next box).</p>
<p>Two letters are enough for a rich folding problem because the physics is <em>context-dependent</em>: what a residue does depends not
only on its own letter but on its neighbours along the chain. For the force field, each residue is described by its three-residue
context (left neighbour, itself, right neighbour; 27 possibilities, the chain ends count as a third symbol) and, for bending, by its
five-residue context (243 possibilities).</p>
<p>The running example in the diagram is <span class="mono">BBAABABABBAA</span>.</p>
'''),
('hidden-physics', 'Hidden physics', 'Universe', 193, R1[0], 170, R1[1], 'universe.html', 'Step 1 · The universe', '''
<p>A random multi-body force field decides how each sequence folds. The network never sees it: it only ever sees sequences, alignments
and the resulting folds, as AlphaFold only sees sequences and structures, never the physics behind them. The energy of a conformation
is a sum of three terms:</p>
<ul>
<li><b>Contacts.</b> Two residues that are not chain neighbours but sit on adjacent lattice sites interact with an energy
ε(c<sub>i</sub>, c<sub>j</sub>) that depends on the three-residue contexts of both. The 27 × 27 table is drawn at random
(a low-rank part plus noise), so some contexts attract and others repel. In the drawing, attractive contacts are green and repulsive
ones red.</li>
<li><b>Bending.</b> Each inner residue pays τ(c<sub>i</sub><sup>(5)</sup>, turn) for going straight, turning left or turning right,
depending on its five-residue context. Left and right have different costs, so the physics is <em>chiral</em>: a fold and its mirror
image usually have different energies. The bending strength was doubled (from 0.4 to 0.8, against 1.5 for contacts) to make the
universe more chiral: a protein's mirror image now lies a median 3.2 energy units above its native fold, against 1.25 before, and the
network's mirror-image errors fell from 11% to 2.4% of the unknown group.</li>
<li><b>Burial.</b> Each residue pays κ(c<sub>i</sub>, n<sub>i</sub>) depending on its context and on how many contacts n<sub>i</sub>
(0 to 3) it makes, a crude solvation term.</li>
</ul>
<p>Everything is generated from a fixed seed, so the same universe is rebuilt every time. For the example sequence the native fold has
energy −7.30: contacts −5.03, bending −1.24, burial −1.03.</p>
'''),
('exact-folding', 'Exact folding', 'Universe', 381, R1[0], 123, R1[1], 'universe.html', 'Step 1 · The universe', '''
<p>On a 2D square lattice a chain of 12 residues has exactly <b>30,073 self-avoiding conformations</b>, once the first bond is fixed
along +x so that rotations are not counted twice. (Mirror images are counted separately, because the bending term tells them apart.)
All of them are enumerated, and every sequence is scored in every conformation.</p>
<p>The histogram is the energy spectrum of the example sequence: how many of the 30,073 conformations fall at each energy. The native
fold (blue) is the single lowest point at −7.30; the second-best conformation (orange) lies 0.94 above it. That difference is the
<b>energy gap</b>.</p>
<p>A sequence counts as a <b>protein</b> only if its gap is at least 0.3: its ground state must be clearly separated from the rest,
as for a real protein with a well-defined native structure. Proteins with a smaller gap are non-folding: they have no stable fold.</p>
<h2>From the density of states to the melting temperature</h2>
<p><img src="../exact_folding.png" alt="Density of states of BBAABABABBAA and the population of its native fold against temperature" style="width:100%;height:auto"></p>
<p>Left: the full density of states of the example, all 30,073 conformations, on a log scale so that the few low-energy ones are
visible. The native fold is alone at −7.30, the second-best conformation 0.94 above it; only one conformation lies within 1 energy
unit of the native and 22 within 2, while most of the conformations sit near energy 0 to 3, far from the native.</p>
<p>Right: at temperature T every conformation is populated in proportion to its Boltzmann weight, so the native fold's share,
p<sub>nat</sub>(T), is one over the sum of e<sup>−(E − E<sub>native</sub>)/T</sup> over all conformations. At low temperature
the gap keeps it close to 1; as T rises, the many conformations of the density of states take over. The melting temperature
T<sub>m</sub> is where p<sub>nat</sub> crosses one half: 0.40 for the example.</p>
<h2>Melting temperatures of the whole universe</h2>
<p><img src="../melting.png" alt="Histogram of the melting temperatures of all 1,978 proteins" style="width:100%;height:auto"></p>
<p>The same calculation for every protein. Over all 1,978 proteins T<sub>m</sub> runs from 0.17 to 1.52 energy units, with a
median of 0.46 and half of the proteins between 0.35 and 0.62; only 3% melt above 1. The distribution has a long tail of very stable
proteins, mostly those with a large gap to their second-best conformation. The running example, at 0.40, is a little below the
median. The universe page shows the same histogram live for any dataset you generate, and lets you change the force field. Both
figures are made by <span class="mono">pipeline/melting.js</span> and <span class="mono">pipeline/plot_melting.py</span>.</p>
<h2>The non-folding proteins</h2>
<p><img src="../nonfolding.png" alt="All sequences by ground-state energy and number of populated conformations, with a disordered sequence, a two-state switch and a fold with a floppy end" style="width:100%;height:auto"></p>
<p>2,118 of the 4,096 proteins have a gap below 0.3: they are non-folding. To see what they look like, the Boltzmann ensemble
of every sequence is computed at T = 0.3, a temperature at which 86% of the proteins are mostly folded: how many conformations it
effectively populates (the exponential of the ensemble's entropy), the population of its ground state, the mean RMSD of the
ensemble to the ground state, and the RMSD of its second-lowest conformation to the ground state.</p>
<table class="tbl"><tr><th>at T = 0.3, median</th><th>folding proteins</th><th>non-folding proteins</th></tr>
<tr><td>gap</td><td>0.58</td><td>0.13</td></tr>
<tr><td>ground-state energy</td><td>−12.1</td><td>−10.7</td></tr>
<tr><td>populated conformations</td><td>2.5</td><td>8.5</td></tr>
<tr><td>mean RMSD of the ensemble to the ground state</td><td>0.20</td><td>0.64</td></tr></table>
<p>The two groups overlap widely (top of the figure): the gap of 0.3 is a threshold on a continuum, not a natural boundary. Over all
sequences, the ground-state energy and the logarithm of the number of populated conformations correlate at 0.70: the weaker the
best structure, the more conformations compete with it. The non-folding proteins are of three kinds:</p>
<ul>
<li><b>One fold with a floppy end (832).</b> The second-lowest conformation is almost the same structure (RMSD below 0.6), usually a
chain end turned another way. BBAAABAABAAB has a very deep ground state (−19.0) but a gap of only 0.07; its three lowest
conformations hold 45%, 35% and 16% of the population around the same core. It is folded with a flexible tail, and misses the
protein definition only because of the tail.</li>
<li><b>Two-state switches (424).</b> At most three conformations lie within 0.3 of the ground state, and the second is a different
structure (RMSD 1.2 or more). ABBBAAAABBAB (gap 0.004) is a hairpin-like U and an extended hook at 38% each, like a metamorphic or
fold-switching protein. In 56 of the switches the two states are exact mirror images, the same near-degeneracy of chirality that
causes some prediction failures.</li>
<li><b>Disordered (6).</b> More than 100 populated conformations, with a mean RMSD to the ground state above 1. ABBBABBBAABA has one
of the weakest ground states of the universe (−5.6), populates about 450 conformations, the most populated holding only 5%, and
melts at T<sub>m</sub> = 0.12: nothing holds it together, the lattice counterpart of an intrinsically disordered region. Disorder
depends on temperature: at T = 0.46, the median melting temperature of the folding proteins, 337 non-folding and 82 folding
proteins meet the same definition.</li>
</ul>
<p>The other 856 lie in between, with a few different low-energy structures and no single dominant pair. The ensembles are computed by
<span class="mono">pipeline/landscape.js</span> and the figure is drawn by <span class="mono">pipeline/plot_nonfolding.py</span>.</p>
'''),
('dataset', 'Dataset', 'Universe', 522, R1[0], 123, R1[1], 'universe.html', 'Step 1 · The universe', '''
<h2>Only folding proteins have a structure to learn from</h2>
<p>Every one of the 4,096 sequences of this universe is a protein. Some are <b>folding proteins</b>: at the temperature of the
experiment they spend most of their time in one conformation. The others are <b>non-folding proteins</b>.</p>
<p>A structure prediction network learns from experimentally determined structures, and an experiment (crystallography, cryo-EM,
NMR) can determine a structure only if the protein spends most of its time in one well-defined conformation. Non-folding proteins,
like intrinsically disordered regions, never settle into one conformation and give no single structure to deposit. So the database
of known structures, the PDB of this universe, holds only a portion of the folding proteins, and nothing else.</p>
<p>Whether a protein is folded depends on the temperature of the experiment. At temperature T each of the 30,073 conformations is
populated in proportion to its Boltzmann weight, and the native conformation holds more than half of the population only below the
protein's melting temperature T<sub>m</sub> (box 3). In this universe a protein is called folding when its gap, the energy from its
best to its second-best conformation, is at least 0.3. The gap does not mention a temperature, but it amounts to choosing one. If
“folded” means T<sub>m</sub> above the temperature of the experiment, the temperature that best reproduces the gap rule is
<b>T ≈ 0.3</b>: at T = 0.29 the two definitions agree for 85% of the 4,096 proteins, and at T = 0.31 exactly as many proteins are
folded as the gap rule counts (1,978). A colder experiment would see more folded proteins, a warmer one fewer:</p>
<table class="tbl"><tr><th>temperature of the experiment</th><th>0.2</th><th>0.3</th><th>0.46</th></tr>
<tr><td>proteins folded (T<sub>m</sub> above T)</td><td>2,963</td><td>2,058</td><td>1,055</td></tr>
<tr><td>of which folding by the gap rule</td><td>1,965</td><td>1,698</td><td>1,001</td></tr>
<tr><td>folding by the gap rule, but unfolded at T</td><td>13</td><td>280</td><td>977</td></tr></table>
<p>So 0.3 is, in effect, the experimental temperature of this universe. The 1,978 folding proteins are those that fold there, and the
“known structures” used for training are a random 40% of them: the PDB is populated only by folding proteins. The 2,118 non-folding
proteins (box 3 describes what they look like) never appear in it. Because only folding proteins enter the dataset, the training and
the evaluation, the other pages often say simply “protein” for a folding protein, and name the non-folding ones explicitly.</p>
<p>This has a consequence for the network. It has only ever seen folding proteins, so it has no way to learn what disorder looks like.
Given a non-folding protein, it still predicts a confident structure: the median pLDDT is 0.945 for non-folding proteins and 0.946
for folding ones, and even the six most disordered proteins of the universe get a pLDDT of at least 0.92. Its pLDDT separates
folding from non-folding proteins only weakly (AUC 0.62). For 74% of the non-folding proteins it predicts their lowest-energy
conformation, which they populate only part of the time. AlphaFold 2 is known to give low pLDDT to disordered
regions; this network, trained only on complete, well-folded structures, does not. The numbers in this section are computed by
<span class="mono">pipeline/folding_temperature.py</span>.</p>
<h2>The dataset</h2>
<p>Of the 4,096 proteins, <b>1,978 are folding</b> (gap ≥ 0.3). They adopt <b>1,090 different folds</b>: most folds are reached by
only one or a few sequences, a handful by many (the most designable fold by 16). The four examples show folds with their sequence and
energy gap; the ringed bead is residue 1.</p>
<p>The proteins are split to mimic what we really know, using sequences only:</p>
<ul>
<li><b>Known structures, 40%</b> (791): a random sample of proteins. 711 are used for training and 80, from separate folds, are held
out to choose the training checkpoint.</li>
<li><b>Homology group, 30%</b> (593): the proteins whose sequence search (their MSA) finds the closest proteins of known structure. Copying the
structure of that closest known hit gives the right fold only 37% of the time: in this universe sequence similarity is a weak
guide to fold.</li>
<li><b>Unknown group, 30%</b> (594): the rest, sequence only; their search finds no close protein of known structure, or none at all. 28% of them happen to share a fold with a training protein; the
others have folds the network never saw.</li>
</ul>
<p>The true structures of the 60% are never used to build anything; they only score the predictions. For each protein the dataset
stores the sequence, the native coordinates, the energy, the gap and its multiple sequence alignment (next row).</p>
<h2>What to do with only 40% of the structures</h2>
<p><img src="../strategies.png" alt="Right-fold rate on the homology and unknown groups for five training strategies" style="width:100%;height:auto"></p>
<p>Five ways of training on the known structures, each scored on the homology and unknown groups (one point per training run).
Adding the homology models as training data makes things worse, because nearly two thirds of them have the wrong fold.
Self-distillation (adding the network's own confident predictions) helps a little and fold-balanced sampling more (unknown group
58–60% → 63–65% and 68%), but what helps most is training better (84%): sampling folds
evenly and training twice as long with a higher learning rate and stronger weight decay, which is the recipe the pages now use.
The numbers are in <a href="../strategies.csv">strategies.csv</a>.</p>
'''),
('msa', 'MSA', 'Training', 45, R2[0], 135, R2[1], 'inside.html', 'Step 2 · Inside the network', '''
<p>AlphaFold reads evolution through a multiple sequence alignment. Here there is no evolution, so the alignment is built from the
physics with a rule that captures what evolution would keep: a sequence enters the MSA of a protein if <b>its own ground state is
within 2 energy units of being that protein's fold</b>. These are the toy's homologues: different sequences that are compatible with
the same structure. Row 1 is always the query.</p>
<p>Because all sequences have the same length there are no insertions or gaps to align. MSAs have between 1 and 81 rows (median 34);
the example has 18. A protein with one row has no homologue at all, and the network then reads its sequence alone.</p>
<p>What the network can learn from them is the same signal AlphaFold uses: positions in contact tend to vary together across the
alignment, and the pattern of allowed substitutions shows which contexts the fold tolerates. During training each batch sees the
query plus a random subset of the alignment, between 1 and 16 rows in total, so that the network also learns to cope (and to be less
confident) with shallow alignments.</p>
<h2>What is in an alignment, and what is not</h2>
<p><img src="../msa_categories.png" alt="The MSA of BBAABABABBAA, and every sequence of the universe by melting temperature and RMSD to the query fold" style="width:100%;height:auto"></p>
<p>Left: the 18 rows of the example's alignment, the query first, then the 17 homologues sorted by margin. The <b>margin</b> is how
far above its own ground state a sequence would be if it adopted the query's fold (0 means the query fold is its ground state). The
<b>RMSD</b> compares the sequence's own ground state with the query's fold, after the best rotation (no reflection). The
<b>stability</b> is its melting temperature, or “non-folding” when its gap is below 0.3.</p>
<p>The alignment is not a list of sequences with the same structure. Only one homologue has the query's fold as its own ground state
(margin 0, RMSD 0). The other 16 fold into something else, at a median RMSD of 0.93 from the query fold, but could adopt the query
fold at a cost of less than 2 energy units: they are compatible with it, which is what evolution would keep. Six of the 17 have no
stable fold at all. The homologues differ from the query at a few positions each, most often at positions 8 (11 of the 17)
and 9 (9 of the 17), and rarely at positions 1, 10 and 11: which positions may change, and together, is what the network reads
from the alignment.</p>
<p>Right: every one of the 4,096 sequences of the universe, placed by the RMSD of its ground state to the query fold and by its
melting temperature (for a non-folding protein, the temperature at which its ground state falls below half the
population, which is always low). The homologues (blue) sit closer to the query fold than the other proteins (median RMSD 0.93
against 1.51), and they are a little less stable (median T<sub>m</sub> 0.34 against 0.46). Apart from the one homologue, no other
sequence of the universe has the query's fold as its ground state. The other proteins form two clouds, around RMSD 0.9 and 1.8. The figure is made by <span class="mono">pipeline/plot_msa_categories.py</span>.</p>
<h2>Superposing the homologues on the query, as rigid pieces</h2>
<p><img src="../msa_bayes.png" alt="Each homologue of BBAABABABBAA superposed on the query fold as one to three rigid pieces" style="width:100%;height:auto"></p>
<p>Each homologue's own ground-state fold is superposed on the query fold with the scoring of a Bayesian structural alignment,
allowing it to break into rigid pieces (the intact chains are shown in the next figure).
Residue i of the homologue is paired with residue i of the query (the sequences have the same length and no gaps, so there are
M = 12 pairs). The noise level σ is integrated out with a Jeffreys prior, which gives the marginal likelihood</p>
<p style="text-align:center">−log p(D | g, a) = M ln S − ln Γ(M) + M ln π + ln 2,</p>
<p>where S is the sum of squared deviations. A homologue may move as K = 1, 2 or 3 rigid pieces, contiguous segments of at least 4
residues, each with its own rotation and translation (no reflection). The split points are summed over with a uniform prior, each
piece costs the BIC penalty (3/2) ln 2M for its three parameters, and K is the value with the highest evidence. Lattice coordinates
are exact, so S can be zero; a floor σ<sub>0</sub> = 0.1 lattice units is added (S + 2Mσ<sub>0</sub><sup>2</sup>).</p>
<p>One homologue has the query's fold (K = 1), 10 are best described as two rigid pieces and 6 as three. Two of them are exactly
two halves of the query fold joined at another angle: BABBAAABAAAB (residues 1–7 and 8–12, RMSD 1.55 with one piece, 0 with two)
and BABBBAABAAAB (1–5 and 6–12, 0.50 to 0). In most of the two-piece cases one half lies exactly on the query fold, usually the
part around residues 6–12, and only the other half is placed differently. So the homologues share large pieces of the query's
fold, arranged differently, which a single superposition hides.</p>
<p>Two caveats. The choice depends on the floor σ<sub>0</sub>: with 0.05 or 0.2 the counts barely change, but with 0.3 they become 6,
9 and 2 for K = 1, 2 and 3. And three pieces of 12 residues can only be 4 + 4 + 4; on a lattice, 4-residue pieces have so few
possible shapes that they almost always superpose well, so K = 3 may over-fit. Ambiguous restraints (each residue allowed to pair
with a query residue up to one position away) lowered every RMSD by about a third but chose scattered register shifts, so they are
not used here. The figure is made by <span class="mono">pipeline/plot_msa_bayes.py</span>.</p>
<h2>The same homologues as intact chains</h2>
<p><img src="../msa_superposition.png" alt="Each homologue of BBAABABABBAA superposed whole on the query fold" style="width:100%;height:auto"></p>
<p>For comparison, the intact structures before they are broken into rigid pieces: each homologue's own ground-state fold superposed on the query fold as a single rigid body, residue i on residue i,
best rotation and translation, no reflection. Only BBAABABBABAA has the query's fold (RMSD 0). Seven are close variants, at RMSD
0.48 to 0.77: much of the chain follows the query's path, but parts of it are rearranged. The other nine, at RMSD 0.93 to 1.94,
follow a different path over most of the chain. The figure is made by
<span class="mono">pipeline/plot_msa_superposition.py</span>.</p>
<h2>How the random choice is made, and why results do not change</h2>
<p>The randomness is used only during training (<span class="mono">af_model.py</span>, functions <span class="mono">train</span> and
<span class="mono">batch</span>):</p>
<ol>
<li>At each of the 6,000 training steps one depth S<sub>b</sub> is drawn for the whole batch of 16 proteins, uniformly between 1
and 16.</li>
<li>For each protein the query stays row 1; its other rows (up to 63) are shuffled and the first S<sub>b</sub> − 1 are kept. So both
the depth and which homologues are seen change from step to step, and from protein to protein.</li>
<li>A protein with fewer rows than S<sub>b</sub> uses all it has; the missing rows get the padding token 2 and are masked out of
every attention and average.</li>
<li>The same random generator also draws the number of recycles (0, 1 or 2) and which proteins go into each batch. It is seeded
(seed 0, for NumPy and PyTorch), so training again reproduces the same random choices and the same weights.</li>
</ol>
<p><b>At inference nothing is random.</b> The evaluation, the playground and every figure read the query plus the first S − 1 rows of
the alignment, which is sorted by margin, so the closest homologues come first. The network has no dropout, and it always runs 3
recycles. A given sequence at a given depth therefore always gives the same structure, pLDDT and PAE, and the right-fold rates on
these pages are single numbers, not averages over random draws. The depth slider of the playground changes the answer because it
changes how many of the closest homologues are read, not because of a random draw.</p>
<p>Randomness would show up only if the network were trained again with another seed: the weights, and so the results, would differ a
little, as the two runs of some strategies in the README show. AlphaFold 2 also samples its alignment at inference, so its repeated
runs can give different models; here inference was kept deterministic so that the playground and the pages always agree.</p>
'''),
('evoformer', 'Evoformer', 'Training', 200, R2[0], 135, R2[1], 'inside.html', 'Step 2 · Inside the network', '''
<p>The trunk of the network keeps two representations and lets them talk to each other, as in AlphaFold 2:</p>
<ul>
<li>the <b>MSA representation</b> m, one 32-number vector per row and residue, started from the letters of the alignment;</li>
<li>the <b>pair representation</b> z, one 32-number vector per residue pair, started from the query letters and the separation
along the chain.</li>
</ul>
<p>Each of the 4 Evoformer blocks applies, in order: row attention along each sequence, biased by the pair representation; column
attention across the sequences at each position; transitions; the <b>outer product mean</b>, which writes co-variation between two
columns of the MSA into the pair (i, j); and the two <b>triangle multiplicative updates</b>, which update pair (i, j) from pairs
(i, k) and (j, k) so that distances stay consistent. Triangle attention, MSA clustering and templates are left out.</p>
<p>The image is the pair representation read out as a contact map for the example: predicted contact probability above the diagonal,
native contacts below. Every native contact is predicted.</p>
<h2>Why 32 dimensions?</h2>
<p>Each MSA entry m<sub>si</sub> and each pair entry z<sub>ij</sub> is a vector of 32 numbers. The number is a design choice, not
a law: it has to be large enough to hold what the trunk must carry, and small enough to train on a laptop CPU and run in a browser.</p>
<ul>
<li><b>What a pair entry must hold.</b> z<sub>ij</sub> starts from the two residues' letters and their separation along the chain
(23 possible offsets, −11 to 11), and must end up encoding what the heads read from it: a distance among 18 classes, an aligned
error among 16 classes, and, through the triangle updates, enough about the third residues k to keep distances consistent. A
handful of numbers would not hold all of that at once.</li>
<li><b>What an MSA entry must hold.</b> m<sub>si</sub> starts from a letter and the query's letter at that position, and must
collect how the column varies across homologues (its coevolution signal, passed to the pair by the outer product mean) and, in the
query row, what the structure module needs to place the residue.</li>
<li><b>Attention heads.</b> The row and column attentions use 4 heads of 8 dimensions each, 4 × 8 = 32, so that each head can
look for a different kind of partner.</li>
<li><b>Cost.</b> The pair representation of one protein is 12 × 12 × 32 = 4,608 numbers, and a triangle update costs about
L<sup>3</sup> × 32 multiplications. The whole network has 218,743 parameters: it trains in about 20 minutes on a CPU and is small
enough to fold a sequence live in the browser. AlphaFold 2 uses 256 channels for the MSA and 128 for the pair, for proteins of
hundreds of residues and real chemistry.</li>
</ul>
<p><b>How many of the 32 does the trained network use?</b> Over the 594 proteins of the unknown group, after the last recycle, a
principal component analysis of the representations gives:</p>
<ul>
<li>pair representation: 3 directions hold half of the variance, 12 hold 90%, 17 hold 95% and 27 hold 99%;</li>
<li>query row of the MSA representation: 3, 10, 14 and 22 directions for the same fractions.</li>
</ul>
<p>So the network spreads its information over roughly 10 to 25 of the 32 dimensions: 32 is of the right size, with some room to
spare, but not far more than needed. Variance is only a proxy, since a direction with little variance can still matter to a head,
and we have not trained the network with other sizes; a sweep over 8, 16, 32 and 64 dimensions would say how much accuracy each
size buys.</p>
'''),
('structure', 'Structure module', 'Training', 355, R2[0], 135, R2[1], 'inside.html', 'Step 2 · Inside the network', '''
<p>The structure module turns the representations into coordinates. Every residue carries a 2D <b>frame</b>: a rotation angle θ and a
position (x, y). All frames start at the origin (a “big bang” start: every residue at one point, spreading out layer by layer) and are moved by 4 layers with shared weights.</p>
<p>In each layer, <b>invariant point attention</b> lets every residue attend to every other using three signals: the single
representation (taken from MSA row 1), the pair representation, and the distance between points that each residue places in its own
local frame. Because the geometric part is computed in local frames, the result does not change if the whole molecule is rotated or
moved. Each residue then predicts a small rotation and shift, applied in its own frame.</p>
<p>The four panels are the example after layers 1 to 4 of the first pass, superposed on the native fold, with the RMSD to the native
falling from 0.52 to 0.07 lattice units. The whole network is then run again with its own output fed back (<b>recycling</b>,
up to 3 times), which brings the final RMSD of the example to 0.04.</p>
<p>Frames are only rotated, never reflected, so the network cannot settle for the mirror image of the right fold, which matters
because the hidden physics is chiral.</p>
'''),
('losses', 'Losses', 'Training', 510, R2[0], 135, R2[1], 'inside.html', 'Step 2 · Inside the network', '''
<p>Training minimises a weighted sum of five terms:</p>
<ul>
<li><b>FAPE</b> (frame-aligned point error), the main loss: for every pair (i, j), where residue j is seen from residue i's frame, in the
prediction against the native, capped at 4 lattice units. It is measured in local frames, so it needs no superposition, and it
penalises mirror images. It is applied after every structure-module layer and, with extra weight, after the last.</li>
<li><b>Distogram</b>: cross-entropy of a head on the pair representation that predicts each residue-pair distance in 18 bins.</li>
<li><b>pLDDT</b>: a head on the single representation predicts each residue's own lDDT, in 10 bins.</li>
<li><b>PAE</b>: a head on the pair representation predicts the aligned error of j in i's frame, in 16 bins of 0.25 lattice units.</li>
</ul>
<p>Total loss = 0.5 FAPE(all layers) + 0.5 FAPE(last layer) + 0.3 distogram + 0.2 pLDDT + 0.2 PAE. The two confidence heads read
<em>detached</em> representations: they learn to judge the structure without being able to change it.</p>
<h2>The training recipe</h2>
<p>The network learns from only 711 known structures, so how it is trained matters more than how much data it gets. Each batch of 16
picks folds evenly and then a member, so that large families do not dominate; the MSA depth is drawn between 1 and 16 rows; training
runs for 6,000 steps (AdamW, peak learning rate 2×10⁻³ with a one-cycle schedule, weight decay 10⁻², 0 to 2 random recycles per
step), and the checkpoint that scores best on the 80 held-out known structures is kept (here step 4,000). The curves show the FAPE
and distogram losses over training, on a log scale.</p>
<p><img src="../strategies.png" alt="Right-fold rate on the homology and unknown groups for five training strategies" style="width:100%;height:auto"></p>
<p>This recipe came out of a comparison of five strategies (one point per training run): with the original 3,000 steps and uniform
sampling, the network got 58–60% of the unknown group right; with this recipe, 84%. One caveat: the longer training fits the
training set almost perfectly (99% right), and the pLDDT head became overconfident (see the Database MSA box).</p>
'''),
('your-sequence', 'Your sequence', 'Playground', 45, R3[0], 135, R3[1], 'index.html', 'Step 3 · Playground', '''
<p>In the playground you can type any 12-letter sequence of A and B, all 4,096 of them, not only the proteins. The page tells you
which group the sequence belongs to.</p>
<p>The bar shows how the 4,096 proteins divide: 2,118 are non-folding (gap below 0.3); 791 folding proteins have a known structure
(711 trained on, 80 held out); 593 are in the homology group and 594 in the unknown group, neither ever trained on. The example
sequence is in the homology group: its structure was never used in training. A training sequence is easy for the network by construction; the homology and
unknown groups are the honest check.</p>
<p>Non-folding proteins are worth trying too: the network will still produce a structure and a confidence, and comparing them with the hidden
truth shows how a structure predictor behaves outside the space it was trained on.</p>
'''),
('database-msa', 'Database MSA', 'Playground', 200, R3[0], 135, R3[1], 'index.html', 'Step 3 · Playground', '''
<p>The playground's “sequence database” is the whole universe. Searching it returns the sequences whose ground state is within 2
energy units of the query's ground-state fold, the same rule used to build the training alignments, sorted by that margin. The
32 closest are kept, and a slider chooses how many rows the network reads. You can also run with the query alone, or type your own
alignment.</p>
<p>The plot shows why depth matters, measured on the unknown group: with 1 row the network gets the exact fold for 22% of the
proteins, with 16 rows for 84% (86% with 32). The true lDDT rises from 0.85 to 0.98 over the same range.</p>
<p>The confidence does not follow: the mean pLDDT stays between 0.91 and 0.94 whatever the depth. The network was trained with
random depths between 1 and 16 so that its confidence would fall when the alignment is shallow, but the longer training made both
confidence heads overconfident, a known risk when a network fits its training set closely. With one MSA row, treat a high pLDDT with
suspicion.</p>
'''),
('prediction', 'Prediction', 'Playground', 355, R3[0], 135, R3[1], 'index.html', 'Step 3 · Playground', '''
<p>The prediction runs entirely in your browser: the trained weights are loaded and the network's forward pass is computed in
JavaScript, matching PyTorch to about 10<sup>−5</sup>. You can step through the recycles and structure-module layers.</p>
<ul>
<li><b>pLDDT</b> colours each residue by how well the network thinks it is placed (AlphaFold colour scale: dark blue above 90, light
blue 70–90, yellow 50–70, orange below 50). For the example the mean is 95.</li>
<li><b>PAE</b> (predicted aligned error) is a matrix: entry (i, j) is the expected error in the position of residue j when the
prediction and the truth are superposed on residue i. Dark is small. It tells you which parts are placed correctly <em>relative to
each other</em>, which pLDDT cannot.</li>
</ul>
<p>On average the predicted aligned error is now right: on the unknown group it averages 0.27 lattice units against a true 0.27
(0.23 against 0.60 before the universe was made more chiral, when mirror images inflated the true error). Residue by residue the
match is loose (correlation 0.21), and pLDDT tracks the true lDDT better (0.54). The predicted coordinates are off-lattice; the page also shows the closest lattice conformation (“snapping”),
which is what is compared with the native fold. The example used a 16-row MSA and 3 recycles.</p>
<h2>What recycling changes</h2>
<p><img src="../recycling.png" alt="Single and pair representations of ABBABAAABABB after each of the four passes" style="width:100%;height:auto"></p>
<p>At inference the network runs four times on the same input (3 recycles), each pass reading back the previous pass's query row,
pair representation and predicted distances. The figure follows <span class="mono">ABBABAAABABB</span>, a protein of the unknown
group whose alignment has only 8 rows, through the four passes. Top row: the single representation s that the structure module
receives, one row per residue and one column per channel. Second row: the pair representation z, summarised by its first principal
component, computed over the four passes together so that the panels are comparable; its main pattern is the separation along the
chain, which the input already contains. Third row: the pair representation read out as contacts by the distogram head. Fourth row: the predicted structure after each pass, superposed on the native fold: the network output
(dotted) and the lattice fold it snaps to (red).</p>
<p>The fold is wrong after the first three passes and right only after the fourth, the RMSD to the native falling from 1.70 to
1.42, 0.79 and 0.18 lattice units. The contact maps show why. From the first pass the network finds both native contacts, 2–11 and
4–11, but it also predicts a contact between residues 9 and 12 that the native fold does not have (probability 0.98, then 0.97). The
third pass drops it (0.18), and the structure follows one pass later. The fold the first pass snaps to even has the two right
contacts: it differs from the native in the shape of the rest of the chain, which the two contacts alone do not fix.</p>
<p>The representations keep changing while this happens: the pair representation by 26%, 21% and 14% from one pass to the next
(norm of the change relative to the new value), the single representation by 14%, 7% and 9%. For an easy protein such as the
running example <span class="mono">BBAABABABBAA</span> the first pass is already right and the changes fall to a few per cent.</p>
<p>Over the 594 proteins of the unknown group, recycling turns more predictions into the right fold: 78% after one pass, 83% after
two, 84% after four (mean lDDT 0.965, 0.980, 0.985). Across the unknown and homology groups, 78 proteins are wrong after the first
pass and right after the fourth, and 16 go the other way. The figure is made by <span class="mono">pipeline/plot_recycling.py</span>,
which takes any protein's sequence as argument.</p>
'''),
('hidden-truth', 'Hidden truth', 'Playground', 510, R3[0], 135, R3[1], 'index.html', 'Step 3 · Playground', '''
<p>Because the universe is solved exactly, the right answer is always known. After predicting, you can reveal the native fold
(grey in the drawing) and compare: the RMSD after superposition, the lDDT, and whether the snapped prediction is <b>exactly</b> the
native lattice fold. For the example the RMSD is 0.04 lattice units and the fold is exact.</p>
<p>This is the comparison a real structure predictor never gets to make at inference time. Here it lets you check how far to trust
the confidence: a high pLDDT on a wrong fold, or a low PAE between two parts that are in fact misplaced, are failures you can find and
study. The example is in the homology group, so its structure was never used in training; proteins of the unknown group and non-folding proteins are the more
interesting cases.</p>
<h2>How often the prediction is right</h2>
<p><img src="../split_summary.png" alt="Correctly folded proteins in each group" style="width:100%;height:auto"></p>
<p>Every protein predicted with the MSA network (16 MSA rows, 3 recycles) and compared with its hidden truth; the green part of each
bar is how many come out in exactly the native fold. Trained on 711 known structures, the network folds 99% of them, 83% of the
held-out known structures, 91% of the homology group and 84% of the unknown group: 87% of all the proteins whose structure is not
known. In the unknown group, proteins whose fold some training protein shares come out right 93% of the time, those with a fold
never seen 80%. Mirror images of the right fold are now rare: 2.4% of the unknown group and 2.5% of the homology group.</p>
<h2>When the prediction fails</h2>
<p>The network gets 98 of the 594 proteins of the unknown group wrong. Compared with the 496 it gets right, they are a little less
stable, have shallower alignments and more often a fold never seen in training:</p>
<table class="tbl"><tr><th></th><th>right (496)</th><th>wrong (98)</th></tr>
<tr><td>median melting temperature T<sub>m</sub></td><td>0.43</td><td>0.37</td></tr>
<tr><td>median number of MSA rows</td><td>30</td><td>18</td></tr>
<tr><td>fold shared with a training protein</td><td>31%</td><td>12%</td></tr></table>
<p>By quarter of melting temperature, from the least to the most stable proteins, the right-fold rate is 77%, 84%, 84% and 89%:
stability helps, but the depth of the alignment and whether the fold was seen in training separate right from wrong more clearly.
Of the 98 failures, 14 are the whole mirror image of the native fold and 4 more are the mirror image over 8 residues or more but
not the whole chain; 60 match the native exactly over 8 residues or more with the right handedness (near misses); 20 are something
else. Counting the partial mirrors, chirality errors are about 3% of the unknown group rather than 2.4%. The figures and numbers
below are made by <span class="mono">pipeline/failure_analysis.py</span>.</p>
<h3>A near miss: AAAABABABAAB</h3>
<p><img src="../failure_near_miss.png" alt="AAAABABABAAB: native and predicted folds, lowest conformations, Boltzmann populations" style="width:100%;height:auto"></p>
<p>A very stable protein: T<sub>m</sub> = 0.71, more than 84% of the proteins, with a gap of 1.23 and 37 MSA rows. The network
predicts its second-lowest conformation, 1.23 above the native, at every pass and with pLDDT 0.95 everywhere. The two folds have
the same four contacts and differ only in the direction of the last residue (RMSD 0.35). The predicted fold is the native fold of a
homologue in its alignment, BABBAAABABBB. Physically that conformation never holds more than 9% of the population, at about
T<sub>m</sub>.</p>
<h3>A complete failure: ABABBAABBABB</h3>
<p><img src="../failure_complete.png" alt="ABABBAABBABB: native and predicted folds, lowest conformations, Boltzmann populations" style="width:100%;height:auto"></p>
<p>A less stable protein: T<sub>m</sub> = 0.37 (more than 31% of the proteins), gap 0.42, 17 MSA rows. The prediction has another
shape (RMSD 1.70): it is the 21st-lowest conformation, 2.74 above the native, and never holds more than 0.5% of the population. It
does not settle over the recycles (the snapped fold changes from pass to pass), and no sequence of the universe has it as its ground
state. Yet the native's three contacts, 4–11, 5–8 and 8–11, are all predicted with probability 1.00, and the predicted fold has
exactly the same three: three contacts do not fix the shape.</p>
<h3>What a rigid-pieces superposition finds</h3>
<p><img src="../failure_pieces.png" alt="ABABBAABBABB: prediction superposed on the native as one, two or three rigid pieces" style="width:100%;height:auto"></p>
<p>With the Bayesian superposition of the MSA page (σ integrated out, split points summed over, a BIC penalty per piece), the
evidence prefers breaking the prediction into pieces by about 10 log units: one piece gives RMSD 1.70 (log evidence −44.4), two
pieces 0.86 (−34.2), three pieces 0.73 (−33.8). But no piece fits exactly: the three pieces have RMSD 0.44, 1.00 and 0.62. The
middle one seems to lie on the native hairpin, but its residues sit on the right lattice sites in the wrong order.</p>
<h3>Most of the chain is the mirror image</h3>
<p><img src="../failure_mirror.png" alt="ABABBAABBABB: the prediction against the native, without and with reflection" style="width:100%;height:auto"></p>
<p>The superposition allows rotations, not reflections. The turns tell what is missing:</p>
<pre class="code">turns at residues 2–11
native     R L R S L L R L L R
predicted  S S L S R R L R R L</pre>
<p>From residue 5 on, every left turn of the native is a right turn of the prediction. With a reflection allowed, residues 3–12 of the
prediction superpose exactly on the native (RMSD 0.00); only residues 1 and 2 differ (0.41 over the whole chain). A mirror image has
the same contacts, which is why all three were predicted. This failure was counted as “another fold”, not as a mirror, only because
of the first two residues.</p>
<h3>What the failure depends on</h3>
<ul>
<li><b>Not the alignment.</b> With 1, 2, 4, 8 or 16 MSA rows the prediction is the same mirror image (RMSD 1.7 to the native, 0.15
to 0.27 to its mirror), and leaving out any one of the 16 homologues changes nothing. The single-sequence network also leans to the
mirror (RMSD 1.47, 0.67 to the mirror). The network decides from the query sequence. The alignment itself is mixed: 6 of the 16
homologues have ground states closer to the mirror than to the native, including the closest one, ABABBAAABABB (margin 0.30).</li>
<li><b>Not the physics.</b> The exact mirror image of the native lies 2.27 above it, the 14th-lowest conformation: the chiral bending
term separates them clearly.</li>
<li><b>Ambiguous training data.</b> Of the 13 training proteins within two letters of this sequence, 8 have folds with the native's
handedness and 5 with the mirror's, and the 10-residue stretch that is mirrored (residues 3–12) appears in 3 training folds with the
native handedness and in 6 mirrored. The network has seen this shape more often mirrored, and the nearest sequences do not settle
it; its sense of handedness seems to come more from memory of similar folds than from the chiral term. This is an interpretation,
not a proof.</li>
</ul>
<h3>What the confidence measures say</h3>
<table class="tbl"><tr><th></th><th>median, right</th><th>median, wrong</th><th>AUC</th><th>ABABBAABBABB</th></tr>
<tr><td>pLDDT</td><td>0.946</td><td>0.940</td><td>0.85</td><td>0.941, among the lowest 16%</td></tr>
<tr><td>mean PAE</td><td>0.255</td><td>0.300</td><td>0.75</td><td>0.237, looks good</td></tr>
<tr><td>pTM</td><td>0.955</td><td>0.947</td><td>0.71</td><td>0.966, among the highest 4%</td></tr></table>
<p>The AUC is the probability that a right prediction scores better than a wrong one, over the unknown group. The medians are
close, but pLDDT ranks right above wrong 85% of the time, so it is a useful warning; PAE and pTM less so. For this protein pLDDT is
low while pTM is among the highest of the group, as expected for a mirror image: the prediction is internally consistent, so the
aligned errors that pTM and PAE measure look small.</p>
<p>Three ways to go further: let the Bayesian superposition also try a reflection and compare the two by evidence, which would detect
partial mirrors directly; add a chirality head trained on the turn directions (tried in the first universe: it cut mirror errors
but cost accuracy); and flag a low pLDDT together with a high pTM as a possible mirror image.</p>

<h2>What if the database itself is wrong?</h2>
<p>Everything above assumes the known structures are right. A real structure database is not: entries can be misassigned, badly
solved or simply wrong. Here that can be tested exactly. A fraction of the known proteins keeps its sequence but has its structure
replaced by a conformation drawn at random from the 30,073, fixed for the whole training, and a network is trained from scratch on
the corrupted database. Everything is still scored against the true structures.</p>
<p><img src="../label_noise.png" alt="Accuracy, memorisation and confidence against the share of wrong training structures" style="width:100%;height:auto"></p>
<table class="tbl"><tr><th>wrong structures</th><th>training, right label</th><th>training, wrong label</th><th>validation</th><th>homology</th><th>unknown</th><th>memorised</th></tr>
<tr><td>0%</td><td>0.994</td><td>–</td><td>0.825</td><td>0.906</td><td>0.835</td><td>–</td></tr>
<tr><td>10%</td><td>0.992</td><td>0.286</td><td>0.750</td><td>0.845</td><td>0.715</td><td>0.000</td></tr>
<tr><td>25%</td><td>0.946</td><td>0.273</td><td>0.613</td><td>0.661</td><td>0.507</td><td>0.000</td></tr>
<tr><td>50%</td><td>0.555</td><td>0.011</td><td>0.050</td><td>0.089</td><td>0.059</td><td>0.003</td></tr>
<tr><td>75%</td><td>0.511</td><td>0.000</td><td>0.000</td><td>0.008</td><td>0.000</td><td>0.279</td></tr>
<tr><td>90%</td><td>0.472</td><td>0.000</td><td>0.013</td><td>0.002</td><td>0.000</td><td>0.365</td></tr></table>
<p>“Memorised” is how often a corrupted protein is predicted as the random structure it was given, rather than as its true fold.</p>
<ul>
<li><b>Below half, the noise is ignored.</b> At 10% and 25% wrong structures, not one corrupted protein is predicted as the
structure it was taught. Instead 28% of them come out in their <i>true</i> fold, which the network never saw for them: the clean
majority teaches a rule that overrides the individual bad entry. Wrong entries act as friction, not as misinformation.</li>
<li><b>The collapse is sudden, between 25% and 50%.</b> The unknown group falls 0.84 → 0.72 → 0.51 and then to 0.06. Fold-balanced
sampling makes it worse: a random conformation is almost always a fold of its own, and balancing gives rare folds more weight, so at
50% nominal noise the corrupted proteins take 55% of the training steps.</li>
<li><b>Past half, the network starts memorising.</b> At 75% and 90%, 28% and 36% of the corrupted proteins are predicted as their
random structure. With 218,743 parameters and 711 training proteins there is capacity to store individual entries once no general
rule can be found.</li>
</ul>
<h3>Confidence does not notice</h3>
<p><img src="../ptm_noise.png" alt="pTM under label noise, and why confidence recovers when the network memorises" style="width:100%;height:auto"></p>
<p>pLDDT falls from 0.94 to 0.77 at 50% noise and then climbs back to 0.85 at 90%, higher than at 25% where the predictions were far
better; pTM does the same, 0.955 → 0.648 → 0.741. The reason is in the third panel: on the corrupted training proteins at 75% noise
the predictions match <i>the labels they were given</i> with lDDT 0.865, and pLDDT claims 0.857 — the confidence head is calibrated
almost perfectly for the task it was set. Against the true structures the same predictions score 0.612. Confidence measures
agreement with training, and a corrupted database still gets agreement.</p>
<p>That belief carries over to proteins never used in training, because pLDDT and pTM are read off the sequence and its alignment.
At 90% noise the unknown group still gets 582 distinct conformations for 594 proteins, each a different, internally consistent,
confidently stated, wrong structure; the gap between claimed pLDDT and true lDDT goes from −0.04 to +0.25. pTM is flatter still: all
five groups agree to within 0.02 at every noise level, so it reports the state of the network rather than the quality of one
prediction.</p>
<p>Two practical readings. Nothing inside the model can tell you the database is corrupted — only held-out data you trust can, and
here the validation set carried the same noise, so the checkpoint choice failed silently. And a database can be quite wrong, up to a
quarter of it, before the predictions on everything else are seriously hurt.</p>
'''),
]

CSS = '''
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d1020);--ink:light-dark(#14141a,#e8ebf5);--mute:light-dark(#5b6070,#9aa1b5);
--rule:light-dark(#dfe3ee,#262d44);--link:light-dark(#1240e0,#7f9bff);--A:#378ADD;--B:#D98A00}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:880px;margin:0 auto;padding:28px 20px 60px}a{color:var(--link)}
.crumb{font-size:14px;color:var(--mute);display:flex;flex-wrap:wrap;gap:4px 6px}.crumb .gh{margin-left:auto}h1{font-size:32px;margin:6px 0 4px;line-height:1.2}.row{color:var(--mute);margin:0 0 18px}
.fig{background:#fff;border:1px solid var(--rule);border-radius:8px;padding:6px;margin:0 0 20px;display:flex;justify-content:center}
.fig svg{width:min(100%,340px);height:auto}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}.a{color:var(--A)}.b{color:var(--B)}
li{margin:0 0 6px}h2{font-size:20px;margin:28px 0 8px}.go{margin:22px 0;padding:12px 16px;border:1px solid var(--rule);border-radius:8px}
table.tbl{border-collapse:collapse;margin:6px 0 16px;font-size:14px}table.tbl th,table.tbl td{border-bottom:1px solid var(--rule);padding:4px 12px 4px 0;text-align:left}
pre.code{background:light-dark(#f5f6fa,#151a2e);border:1px solid var(--rule);border-radius:8px;padding:12px 14px;overflow-x:auto;font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin:0 0 18px}
.src{font-size:14px;color:var(--mute);margin:14px 0 4px}.src b{color:var(--ink)}.katex-display{overflow-x:auto;overflow-y:hidden;padding:2px 0}
nav.pn{display:flex;justify-content:space-between;gap:12px;margin-top:28px;font-size:15px;border-top:1px solid var(--rule);padding-top:14px}
'''

def code_html(parts):
    return '\n'.join(f'<p class="src"><b>{html.escape(t)}</b> · <span class="mono">{html.escape(f)}</span></p>'
                     f'<pre class="code">{html.escape(c.strip(chr(10)))}</pre>' for t, f, c in parts)

def crop(x, y, w, h, href):
    p = 6; X, Y, W, H = x - p, y - p, w + 2 * p, h + 2 * p
    return (f'<svg viewBox="{X} {Y} {W} {H}" role="img" aria-label="This box in the workflow diagram">'
            f'<image href="{href}" x="0" y="0" width="680" height="818"/></svg>')

os.makedirs(os.path.join(docs, 'boxes'), exist_ok=True)
open(os.path.join(docs, 'boxes', 'style.css'), 'w').write(CSS)
for k, (slug, title, row, x, y, w, h, page, plabel, body) in enumerate(BOXES):
    prv = BOXES[k - 1] if k > 0 else None; nxt = BOXES[k + 1] if k + 1 < len(BOXES) else None
    pn = (f'<a href="{prv[0]}.html">← {prv[1]}</a>' if prv else '<span></span>') + \
         (f'<a href="{nxt[0]}.html">{nxt[1]} →</a>' if nxt else '<span></span>')
    doc = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · Lattice AlphaFold</title><link rel="stylesheet" href="style.css">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js" onload="renderMathInElement(document.querySelector('.maths'),{{delimiters:[{{left:'\\\\[',right:'\\\\]',display:true}},{{left:'\\\\(',right:'\\\\)',display:false}}],throwOnError:false}})"></script></head>
<body><main>
<div class="crumb"><a href="../workflow.html">Workflow</a> · {row}<a class="gh" href="https://github.com/Pellarin/lattice-alphafold">Source on GitHub ↗</a></div>
<h1>{html.escape(title)}</h1>
<p class="row">Box {k + 1} of {len(BOXES)}, row “{row}”</p>
<div class="fig">{crop(x, y, w, h, '../workflow.svg')}</div>
{body.strip()}
<div class="maths"><h2>The mathematics</h2>
{MATH[slug].strip()}</div>
<h2>In the code</h2>
<p>Pseudo-code that follows the real code step by step, with names simplified; the file and function are given for each part.</p>
{code_html(CODE[slug])}
<p class="go">See it live: <a href="../{page}">{plabel}</a></p>
<nav class="pn">{pn}</nav>
</main></body></html>
'''
    open(os.path.join(docs, 'boxes', slug + '.html'), 'w').write(doc)

# clickable diagram: transparent links laid over every box
inner = re.sub(r'^<svg[^>]*>', '', svg.strip()); inner = re.sub(r'</svg>\s*$', '', inner)
links = ''.join(f'<a href="boxes/{b[0]}.html" aria-label="{html.escape(b[1])}"><title>{html.escape(b[1])}</title>'
                f'<rect class="hit" x="{b[3]}" y="{b[4]}" width="{b[5]}" height="{b[6]}" rx="8"/></a>' for b in BOXES)
page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workflow · Lattice AlphaFold</title><link rel="stylesheet" href="boxes/style.css">
<style>.wf{{max-width:900px;margin:0 auto}}.wf svg{{width:100%;height:auto;display:block}}
.hit{{fill:#000;fill-opacity:0;stroke:none;cursor:pointer;transition:fill-opacity .15s}}.hit:hover{{fill-opacity:.14}}.hit:active{{fill-opacity:.22}}a:focus-visible .hit{{fill-opacity:.14;stroke:#1240e0;stroke-width:3}}a:focus{{outline:none}}</style></head>
<body><main>
<div class="crumb">Lattice AlphaFold · <a href="universe.html">1 · The universe</a> · <a href="inside.html">2 · Inside the network</a> · <a href="index.html">3 · Playground</a><a class="gh" href="https://github.com/Pellarin/lattice-alphafold">Source on GitHub ↗</a></div>
<h1>How it fits together</h1>
<p class="row">Click any box for a page that explains it.</p>
<div class="wf"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 818" role="img">{inner}{links}</svg></div>
</main></body></html>
'''
open(os.path.join(docs, 'workflow.html'), 'w').write(page)
print('wrote workflow.html and', len(BOXES), 'box pages')
