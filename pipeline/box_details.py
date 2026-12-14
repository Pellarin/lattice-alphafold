# Mathematics and pseudo-code for the 12 box pages (used by make_overview.py).
# MATH[slug]: HTML with TeX between \( \) and \[ \], rendered by KaTeX on the page.
# CODE[slug]: list of (title, source file, pseudo-code); the pseudo-code follows the real code line by line, simplified.

MATH = {}
CODE = {}

# ---------------------------------------------------------------- 1. Sequence
MATH['sequence'] = r'''
<p>A sequence is a word \(s = (s_1,\dots,s_L)\) over the alphabet \(\{A,B\}\), with \(L = 12\), so there are
\(|\{A,B\}^{12}| = 2^{12} = 4096\) of them. In the code the letters are numbers, \(A = 0\), \(B = 1\), and positions outside the chain
get a third symbol, the chain end \(\ast = 2\). Each residue is then described by two context codes, its three-residue and its
five-residue context, written in base 3:</p>
\[ c_i = 9\,s_{i-1} + 3\,s_i + s_{i+1} \in \{0,\dots,26\}, \]
\[ c^{(5)}_i = 81\,s_{i-2} + 27\,s_{i-1} + 9\,s_i + 3\,s_{i+1} + s_{i+2} \in \{0,\dots,242\}. \]
<p>Every sequence also has an index, the binary number whose bit \(i-1\) is set when residue \(i\) is B:</p>
\[ m(s) = \sum_{i=1}^{L} [\,s_i = B\,]\; 2^{\,i-1} \in \{0,\dots,4095\}. \]
<p>The network reads the same letters as tokens 0 and 1; token 2 pads the alignment rows that are missing.</p>
'''
CODE['sequence'] = [
('Context codes', 'pipeline/core.js · ctx', '''
function ctx(seq):                                  # seq[i] in {0 = A, 1 = B}, i = 0 .. N-1
    g(i) = seq[i] if 0 <= i < N else 2              # 2 = chain end
    for i in 0 .. N-1:
        c3[i] = 9*g(i-1) + 3*g(i) + g(i+1)          # 27 three-residue contexts
        # 243 five-residue contexts
        c5[i] = 81*g(i-2) + 27*g(i-1) + 9*g(i) + 3*g(i+1) + g(i+2)
    return c3, c5
'''),
('Every sequence of the universe', 'pipeline/gen.js', '''
for m in 0 .. 2^N - 1:
    seq = [ (m >> i) & 1  for i in 0 .. N-1 ]   # residue i+1 is B if bit i is set
    fold(seq)                                        # next boxes
'''),
]

# ---------------------------------------------------------------- 2. Hidden physics
MATH['hidden-physics'] = r'''
<p>A conformation \(X = (x_1,\dots,x_L)\) puts residue \(i\) on the lattice site \(x_i \in \mathbb{Z}^2\). Its energy for sequence
\(s\) is</p>
\[ E(X \mid s) \;=\; \underbrace{\sum_{(i,j)\in \mathcal{C}(X)} \varepsilon(c_i, c_j)}_{\text{contacts}}
   \;+\; \underbrace{\sum_{i=2}^{L-1} \tau\big(c^{(5)}_i,\, t_i(X)\big)}_{\text{bending}}
   \;+\; \underbrace{\sum_{i=1}^{L} \kappa\big(c_i,\, n_i(X)\big)}_{\text{burial}} \]
<p>with the contact set, the number of contacts of each residue and the turn at each inner residue:</p>
\[ \mathcal{C}(X) = \{(i,j) : j > i+1,\ \lVert x_i - x_j \rVert_1 = 1\},\qquad
   n_i(X) = \#\{\,j : (i,j) \text{ or } (j,i) \in \mathcal{C}(X)\}, \]
\[ t_i(X) \in \{\text{straight}, \text{left}, \text{right}\}. \]
<p>The three tables are drawn once from a seeded random generator (Mulberry32, Gaussian numbers by Box–Muller), with strengths
\(\sigma_c = 1.5\), \(\sigma_b = 0.8\), \(\sigma_u = 0.4\). Each context \(a\) gets a hidden two-dimensional vector
\(v_a \sim \mathcal{N}(0, I_2)\), and with independent standard Gaussians \(\xi, \beta, \eta\):</p>
\[ \varepsilon(a,b) = -\sigma_c\big(v_{a,1}v_{b,1} + \tfrac12\, v_{a,2}v_{b,2}\big) + 0.3\,\sigma_c\,\xi_{ab}\quad(\text{symmetric}),\qquad
   \tau(c,t) = \sigma_b\,\xi_{ct}, \]
\[ \kappa(a,n) = \sigma_u\big(\beta_a\, n + \tfrac12\,\eta_{an}\,[\,n \ge 2\,]\big). \]
<p>The low-rank part of \(\varepsilon\) makes contexts with aligned vectors attract each other, a hidden “hydrophobicity” in two
dimensions; the noise makes each pair a little different.</p>
<p><b>Why only bending is chiral.</b> The mirror image \(\bar X\) (reflect \(y \to -y\)) has the same contacts and the same
\(n_i\), and swaps every left turn for a right turn. So the energy difference between a fold and its mirror image comes from bending
alone:</p>
\[ E(\bar X \mid s) - E(X \mid s) = \sum_{i=2}^{L-1} \Big[\tau\big(c^{(5)}_i, \bar t_i\big) - \tau\big(c^{(5)}_i, t_i\big)\Big],
   \qquad \bar t = \text{left} \leftrightarrow \text{right}. \]
<p>Its typical size grows in proportion to \(\sigma_b\), which is why doubling \(\sigma_b\) pushed mirror images further away.</p>
'''
CODE['hidden-physics'] = [
('Drawing the force field', 'pipeline/core.js · makeFF', '''
r = mulberry32(seed*9973 + 17)       # seeded uniform generator; gauss(r) = Box-Muller
v[a] = (gauss(r), gauss(r))  for a in 0..26         # hidden 2D vector per 3-residue context
for a in 0..26, b in a..26:
    eps[a][b] = eps[b][a] = -sc*(v[a].x*v[b].x + 0.5*v[a].y*v[b].y) + 0.3*sc*gauss(r)
for c in 0..242, t in {straight, left, right}:
    tau[c][t] = sb*gauss(r)                         # sb = 0.8, the chiral term
for a in 0..26:
    beta = gauss(r)
    for n in 0..3:
        kap[a][n] = su*(beta*n + 0.5*gauss(r)*(n >= 2))
'''),
('Energy of every conformation', 'pipeline/core.js · energies', '''
function energies(seq):
    c3, c5 = ctx(seq)
    for each conformation c:                         # 30,073 of them, from enumerate()
        e = sum over inner residues i of tau[c5[i]][turn[c][i]]
        nc = zeros(N)
        for (i, j) in contacts[c]:
            e += eps[c3[i]][c3[j]]; nc[i] += 1; nc[j] += 1
        e += sum over i of kap[c3[i]][nc[i]]
        E[c] = e
    return E
'''),
]

# ---------------------------------------------------------------- 3. Exact folding
MATH['exact-folding'] = r'''
<p>Let \(\Omega_L\) be the set of self-avoiding walks of \(L\) sites on \(\mathbb{Z}^2\) with \(x_1 = (0,0)\) and \(x_2 = (1,0)\).
Fixing the first bond removes the rotations and translations but keeps the mirror images, so \(|\Omega_{12}| = 30{,}073\). A walk is
stored as its \(L-2\) turns, \(t \in \{\text{S},\text{L},\text{R}\}^{L-2}\). For every sequence:</p>
\[ X^\ast(s) = \arg\min_{X \in \Omega_L} E(X \mid s), \qquad
   \Delta(s) = \min_{X \ne X^\ast} E(X \mid s) - E(X^\ast \mid s), \]
\[ s \text{ is a folding protein} \iff \Delta(s) \ge 0.3. \]
<p>At temperature \(T\) (energy units, \(k_B = 1\)) the conformations are Boltzmann distributed, and the native population and the
melting temperature are</p>
\[ p_{\mathrm{nat}}(T) = \frac{e^{-E^\ast/T}}{\sum_{X \in \Omega_L} e^{-E(X \mid s)/T}}
   = \Big(1 + \sum_{X \ne X^\ast} e^{-(E(X\mid s) - E^\ast)/T}\Big)^{-1}, \qquad p_{\mathrm{nat}}(T_m) = \tfrac12 . \]
<p>\(p_{\mathrm{nat}}\) falls monotonically with \(T\), so \(T_m\) is found by bisection. The gap controls the start of the curve
(\(p_{\mathrm{nat}} \approx 1 - e^{-\Delta/T}\) at low \(T\)); the number of conformations just above the gap controls where it
crosses one half.</p>
'''
CODE['exact-folding'] = [
('Enumerating the conformations', 'pipeline/core.js · enumerate', '''
function enumerate(N):               # depth-first search over self-avoiding walks
    place residue 1 at (0,0), residue 2 at (1,0)     # first bond along +x
    rec(k):                                          # residues 1..k+1 are placed
        if k == N-1:
            store the turns (straight / left / right) of the walk
            store its contacts: pairs (i, j), j > i+1, on adjacent sites
            return
        for each of the 4 lattice directions d (not straight back):
            if the site next to residue k+1 in direction d is free:
                place residue k+2 there; rec(k+1); remove it
    rec(1)
'''),
('Folding a sequence', 'pipeline/core.js · fold, pnat', '''
function fold(seq):
    E = energies(seq)
    best = argmin E;  second = smallest E[c] with c != best
    return native = best, energy = E[best], gap = second - E[best]

function pnat(fold, T):
    Z = sum over c of exp(-(E[c] - E[best]) / T)
    return 1 / Z

function tmelt(fold):                                # docs/universe.html
    bin the non-native gaps E[c] - E[best] (width 0.02, each bin at its mean)
    bisect T in [0.005, 10] (geometric midpoints, 40 steps) until pnat(T) = 1/2
'''),
]

# ---------------------------------------------------------------- 4. Dataset
MATH['dataset'] = r'''
<p>The proteins are \(\mathcal{P} = \{s : \Delta(s) \ge 0.3\}\), \(|\mathcal{P}| = 1{,}978\), and their folds
\(\mathcal{F} = \{X^\ast(s) : s \in \mathcal{P}\}\), \(|\mathcal{F}| = 1{,}090\). The split uses sequences only. With a random
permutation \(\pi\) of \(\mathcal{P}\) (seed 0):</p>
\[ \mathcal{K} = \{\pi_1,\dots,\pi_{\lfloor 0.4|\mathcal{P}|\rceil}\} \quad\text{(known structures)}. \]
<p>For every other protein, the known proteins found by its sequence search are \(H(s) = \mathrm{MSA}(s) \cap \mathcal{K}\), and
the closest of them is the one with the smallest Hamming distance \(d_H\):</p>
\[ k^\ast(s) = \arg\min_{k \in H(s)} d_H(s, k), \qquad \text{rank by } \big(d_H(s,k^\ast(s)),\ -|H(s)|\big). \]
<p>The first \(\lfloor 0.3|\mathcal{P}|\rceil\) of that ranking form the homology group, whose homology model is
\(X^\ast(k^\ast(s))\); the rest is the unknown group. Validation takes whole folds of \(\mathcal{K}\), in random order, until it holds
at least 10% of \(\mathcal{K}\), so that no validation fold is ever trained on.</p>
<p>Training samples proteins with fold-balanced weights: every fold is equally likely, then a member of it,</p>
\[ w(s) \propto \frac{1}{\#\{s' \in \mathcal{K}_{\text{train}} : X^\ast(s') = X^\ast(s)\}}. \]
'''
CODE['dataset'] = [
('The 40/30/30 split', 'pipeline/af_model.py · _split', '''
order = random_permutation(proteins, seed = 0)
known = first 40% of order
for s not in known:
    hits = [k in known : k.sequence appears in s.msa]          # the sequence search
    if hits:
        best = argmin over hits of hamming(s, k)
        candidates.add( (hamming(s, best), -len(hits), s, best) )
sort candidates                      # closest hits first, then most hits
homology = first 30% of proteins, taken from candidates
homology model of s = native fold of best
unknown  = everything else
val_folds = shuffle(folds of known); add whole folds until they cover >= 10% of known
split(s) = val if fold(s) in val_folds, train if known, else homology / unknown
'''),
('Fold-balanced sampling', 'pipeline/af_model.py · train', '''
count[f] = number of training proteins with fold f
w[s] = 1 / count[fold(s)];  w = w / sum(w)
batch = 16 proteins drawn without replacement with probabilities w
'''),
]

# ---------------------------------------------------------------- 5. MSA
MATH['msa'] = r'''
<p>The alignment of protein \(s\) collects the sequences that would almost fold into its structure. For another sequence \(s'\), the
<em>margin</em> is how far the fold of \(s\) lies above the ground state of \(s'\):</p>
\[ \mu(s' \mid s) = E\big(X^\ast(s) \mid s'\big) - E\big(X^\ast(s') \mid s'\big) \;\ge\; 0, \]
\[ \mathrm{MSA}(s) = \big[\, s,\ s'_1, s'_2, \dots \big], \qquad \{s'_k\} = \{s' \ne s : \mu(s' \mid s) \le \delta\},\ \ \delta = 2,
   \ \ \text{sorted by increasing } \mu . \]
<p>A margin of 0 means \(s'\) has the same fold. Training keeps the first 64 rows. For each batch the network reads the query and
\(S_b - 1\) other rows drawn at random, with the depth \(S_b\) itself random:</p>
\[ S_b \sim \mathcal{U}\{1,\dots,16\}, \qquad a \in \{0,1,2\}^{S_b \times L}, \qquad r_s = [\text{row } s \text{ is real}], \]
<p>where token 2 pads missing rows and the mask \(r\) removes them from every attention and average.</p>
'''
CODE['msa'] = [
('Building the alignments', 'pipeline/gen.js', '''
for each ground-state fold f, each of the 4,096 sequences s':
    EX[s'][f] = energy of s' in fold f
for each protein s with fold f:
    cand = [ (EX[s'][f] - Emin[s'], s')  for s' != s  if EX[s'][f] - Emin[s'] <= DELTA ]
    msa[s] = [s] + sequences of cand sorted by margin
'''),
('Sampling rows for a batch', 'pipeline/af_model.py · batch, train', '''
S_b = random integer in 1..16        # random depth (MSA network only)
for each protein in the batch:
    rows = [0] + shuffle(1 .. len(msa)-1)[: S_b - 1]  # query always first
    tokens[b, :len(rows)] = msa[rows];  mask[b, :len(rows)] = 1
    other rows: token 2, mask 0
'''),
]

# ---------------------------------------------------------------- 6. Evoformer
MATH['evoformer'] = r'''
<p><b>Embedding.</b> With alignment tokens \(a_{si}\), query letters \(s_i\) and learned tables \(E\):</p>
\[ m_{si} = E_m[a_{si}] + E_t[s_i] \in \mathbb{R}^{32}, \qquad
   z_{ij} = E_i[s_i] + E_j[s_j] + E_r[i - j] \in \mathbb{R}^{32}. \]
<p><b>Row attention with pair bias</b> (4 heads \(h\), head size 8; \(q,k,v,g\) are linear maps of \(\mathrm{LN}(m)\)):</p>
\[ \alpha^h_{sij} = \operatorname{softmax}_j\Big(\tfrac{1}{\sqrt 8}\, q^h_{si}\!\cdot k^h_{sj} + b^h\big(\mathrm{LN}(z_{ij})\big)\Big),
   \qquad m_{si} \mathrel{+}= W_o\Big[\sigma(g^h_{si}) \odot \sum_j \alpha^h_{sij}\, v^h_{sj}\Big]_h \]
<p><b>Column attention</b> mixes the rows at one position, ignoring padded rows:</p>
\[ \alpha^h_{ist} = \operatorname{softmax}_{t:\,r_t = 1}\Big(\tfrac{1}{\sqrt 8}\, q^h_{si}\!\cdot k^h_{ti}\Big), \qquad
   m_{si} \mathrel{+}= W_o\Big[\sigma(g^h_{si}) \odot \sum_t \alpha^h_{ist}\, v^h_{ti}\Big]_h \]
<p><b>Outer product mean</b>, from the MSA to the pair (with \(a, b\) linear maps of \(\mathrm{LN}(m)\) to 8 numbers):</p>
\[ z_{ij} \mathrel{+}= W_o \operatorname{vec}\Big(\frac{1}{\sum_s r_s}\sum_s r_s\; a_{si} \otimes b_{sj}\Big) \]
<p><b>Triangle multiplicative updates</b>, outgoing and incoming edges (\(a = \sigma(a^g)\odot a^p\), likewise \(b\), all from
\(\mathrm{LN}(z)\)):</p>
\[ z_{ij} \mathrel{+}= \sigma(g_{ij}) \odot W_o\,\mathrm{LN}\Big(\sum_k a_{ik} \odot b_{jk}\Big), \qquad
   z_{ij} \mathrel{+}= \sigma(g_{ij}) \odot W_o\,\mathrm{LN}\Big(\sum_k a_{ki} \odot b_{kj}\Big). \]
<p><b>Transitions</b> on \(m\) and \(z\): \(x \mathrel{+}= W_2\,\mathrm{ReLU}(W_1\,\mathrm{LN}(x))\), 4 times wider inside.</p>
<p><b>Recycling.</b> From the second pass on, the previous query row, pair representation and predicted positions are added back:</p>
\[ m_{1i} \mathrel{+}= \mathrm{LN}(m^{\text{prev}}_{1i}), \qquad
   z_{ij} \mathrel{+}= \mathrm{LN}(z^{\text{prev}}_{ij}) + E_d\big[\operatorname{bin}\lVert x^{\text{prev}}_i - x^{\text{prev}}_j\rVert\big]. \]
'''
CODE['evoformer'] = [
('One Evoformer block', 'pipeline/af_model.py · Evoformer.forward', '''
m = m + RowAttention(m, bias from z, row mask)
m = m + ColumnAttention(m, row mask)
m = m + Transition(m)
z = z + OuterProductMean(m, row mask)
z = z + TriangleMultiplication(z, outgoing)
z = z + TriangleMultiplication(z, incoming)
z = z + Transition(z)
'''),
('The trunk with recycling', 'pipeline/af_model.py · LatticeFold.forward', '''
for r in 0 .. n_recycle:                           # gradients only through the last pass
    m = Em[msa] + Et[query];  z = Ei[query_i] + Ej[query_j] + Er[i - j]
    if r > 0:
        m[row 1] += LN(previous m[row 1])
        z += LN(previous z) + Ed[distance bin of previous positions]
    for block in 4 Evoformer blocks: m, z = block(m, z)
    frames, positions = StructureModule(Linear(m[row 1]), z)
    keep m[row 1], z, positions (detached) for the next pass
'''),
]

# ---------------------------------------------------------------- 7. Structure module
MATH['structure'] = r'''
<p>Each residue carries a frame \(T_i = (R_i, t_i)\), a rotation \(R_i \in SO(2)\) and a position \(t_i \in \mathbb{R}^2\); a point
\(p\) in the residue's local coordinates sits at \(T_i\,p = R_i\,p + t_i\). All frames start at \(R_i = I,\ t_i = 0\), and the single
representation starts from the query row, \(s_i = W\,\mathrm{LN}(\mathrm{Linear}(m_{1i}))\).</p>
<p><b>Invariant point attention</b> (4 heads, 4 query points, 4 value points). Each residue proposes points \(\tilde q^h_{ip},
\tilde k^h_{ip}, \tilde v^h_{ip}\) in its own frame; the logits combine the single representation, the pair bias and the distance
between the points once placed in space:</p>
\[ \ell^h_{ij} = \sqrt{\tfrac13}\,\Big( \tfrac{1}{\sqrt{16}}\, q^h_i\!\cdot k^h_j + b^h(z_{ij})
   - \frac{\gamma^h w_C}{2} \sum_{p} \big\lVert T_i\,\tilde q^h_{ip} - T_j\,\tilde k^h_{jp} \big\rVert^2 \Big), \qquad
   \gamma^h = \operatorname{softplus}(\gamma^h_0),\ \ w_C = \sqrt{\tfrac{2}{9 \cdot 4}} . \]
\[ \alpha^h_{ij} = \operatorname{softmax}_j \ell^h_{ij}, \qquad
   o_i = \Big[\sum_j \alpha_{ij} v_j,\ \ \sum_j \alpha_{ij} z_{ij},\ \ T_i^{-1}\Big(\sum_j \alpha_{ij}\, T_j\,\tilde v_{jp}\Big),\ \
   \Big\lVert T_i^{-1}(\cdots) \Big\rVert \Big]. \]
<p><b>Why it is invariant.</b> A global motion \(T_g\) changes every frame to \(T_g T_i\). Distances
\(\lVert T_g T_i \tilde q - T_g T_j \tilde k\rVert\) do not change, and \((T_g T_i)^{-1} T_g T_j = T_i^{-1} T_j\), so the output
does not change either.</p>
<p><b>Frame update.</b> After \(s \leftarrow \mathrm{LN}(s + \mathrm{IPA})\) and \(s \leftarrow \mathrm{LN}(s +
\mathrm{Transition}(s))\), a linear layer gives an angle and a shift per residue, applied in the residue's own frame:</p>
\[ (\theta_i, \delta_i) = W_{bb}\, s_i, \qquad t_i \leftarrow t_i + R_i\,\delta_i, \qquad R_i \leftarrow R_i\,R(\theta_i),
   \qquad R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}. \]
<p>\(W_{bb}\) is initialised to zero, so an untrained network leaves every residue at the origin and training starts from no motion at all. The four
layers share their weights, and the rotation is detached between layers (as in AlphaFold 2) so that its gradient stays stable. Since
\(\det R(\theta) = +1\), no sequence of updates can ever reflect a frame.</p>
'''
CODE['structure'] = [
('Four layers with shared weights', 'pipeline/af_model.py · StructureModule.forward', '''
s = Linear(LN(s));  z = LN(z)
R[i] = identity;  t[i] = (0, 0)  for every residue          # "big bang" start
repeat 4 times:
    s = LN(s + IPA(s, z, R, t))
    s = LN(s + Transition(s))
    theta, dx, dy = Linear_bb(s)                            # initialised to zero
    t[i] = t[i] + R[i] @ (dx[i], dy[i])     # shift in the residue's own frame
    R[i] = R[i] @ rotation(theta[i])
    record (R, t);  R = stop_gradient(R)
'''),
('Invariant point attention', 'pipeline/af_model.py · IPA2D.forward', '''
q, k, v       = Linear(s)                    # 4 heads x 16
qp, kp, vp    = Linear(s)                    # 4 heads x 4 points, local frame
qg, kg, vg    = R[i] @ point + t[i]          # the same points in global coordinates
logit[i,j,h]  = sqrt(1/3) * ( q.k / 4 + Linear(z[i,j])[h]
                  - softplus(gamma[h]) * wC/2 * sum_p |qg[i,h,p] - kg[j,h,p]|^2 )
a = softmax over j
out_s  = sum_j a * v[j]                      # from the single representation
out_z  = sum_j a * z[i,j]                    # from the pair representation
out_pt = R[i]^T @ (sum_j a * vg[j] - t[i])   # attended points, back in i's frame
return Linear( concat(out_s, out_z, out_pt, |out_pt|) )
'''),
]

# ---------------------------------------------------------------- 8. Losses
MATH['losses'] = r'''
<p><b>FAPE.</b> Native frames are built from the coordinates: \(e_1 = (x_{i+1} - x_{i-1})/\lVert\cdot\rVert\) (extrapolated at the
two ends), \(e_2\) is \(e_1\) turned by 90°, and \(R^\ast_i = [e_1\ e_2]\), \(t^\ast_i = x_i\). Residue \(j\) seen from residue
\(i\)'s frame is</p>
\[ x_{ij} = R_i^{\top}(t_j - t_i) \quad\text{(prediction)}, \qquad x^\ast_{ij} = R_i^{\ast\top}(t^\ast_j - t^\ast_i) \quad\text{(native)}, \]
\[ \mathrm{FAPE} = \frac{1}{L^2}\sum_{i,j} \frac{\min\big(\lVert x_{ij} - x^\ast_{ij}\rVert,\ 4\big)}{4}. \]
<p>A mirror image cannot match in every frame at once, because a reflection is not a rotation, so FAPE punishes it.</p>
<p><b>Distogram.</b> The symmetrised pair \(\tfrac12(z_{ij} + z_{ji})\) predicts the distance class of each pair, with 17 edges
\(1.25, 1.75, \dots, 9.25\), hence 18 classes; the loss is the cross-entropy against the native distance class.</p>
<p><b>lDDT and pLDDT.</b> For residue \(i\), with native neighbours \(N_i = \{j \ne i : d^\ast_{ij} < 3.01\}\):</p>
\[ \mathrm{lDDT}_i = \frac{1}{|N_i|} \sum_{j \in N_i} \frac14 \sum_{\theta \in \{0.25,\,0.5,\,1,\,2\}}
   \big[\, |d_{ij} - d^\ast_{ij}| < \theta \,\big]. \]
<p>The pLDDT head reads the detached single representation and predicts the class \(\min(\lfloor 10\cdot\mathrm{lDDT}_i\rfloor, 9)\) (10
classes), by cross-entropy.</p>
<p><b>PAE.</b> The aligned error \(e_{ij} = \lVert x_{ij} - x^\ast_{ij} \rVert\) is put in 16 classes (edges
\(0.25, 0.5, \dots, 3.75\), the last one open), predicted from the detached pair representation, by cross-entropy.</p>
<p><b>Total.</b> With FAPE averaged over the four structure-module layers and, separately, on the last one:</p>
\[ \mathcal{L} = 0.5\,\overline{\mathrm{FAPE}}_{1..4} + 0.5\,\mathrm{FAPE}_4 + 0.3\,\mathcal{L}_{\text{dist}}
   + 0.2\,\mathcal{L}_{\text{pLDDT}} + 0.2\,\mathcal{L}_{\text{PAE}}. \]
<p><b>Optimisation.</b> AdamW (weight decay \(10^{-2}\)), one-cycle learning rate rising from \(8\times10^{-5}\) to \(2\times10^{-3}\) over the first 5%
of 6,000 steps and then annealing (cosine) to almost zero, gradient norm clipped at 1, 0 to 2 recycles drawn per step. Every 250 steps the validation set is
scored and the checkpoint with the best (exact-fold rate, lDDT), compared in that order, is kept.</p>
'''
CODE['losses'] = [
('The loss', 'pipeline/af_model.py · fape, lddt, losses', '''
function fape(trajectory, native):
    Rn, tn = native_frames(native)
    for each layer (R, t) in trajectory:
        xp[i,j] = R[i]^T (t[j] - t[i]);   xt[i,j] = Rn[i]^T (tn[j] - tn[i])
        loss += mean over i,j of min(|xp - xt|, 4) / 4
    return loss / number of layers

total = 0.5*fape(all 4 layers) + 0.5*fape(last layer)
      + 0.3*cross_entropy(distogram, bin(native distances))
      + 0.2*cross_entropy(pLDDT head, min(floor(10 * lddt(prediction, native)), 9))
      + 0.2*cross_entropy(PAE head, bin(|xp - xt| of the last layer))
'''),
('The training loop', 'pipeline/af_model.py · train', '''
model = LatticeFold()
opt = AdamW(lr = 2e-3, weight_decay = 1e-2);  schedule = OneCycle(6000 steps)
for step in 1 .. 6000:
    batch = 16 proteins, fold-balanced;  depth = random 1..16
    out = model(batch, n_recycle = random 0..2)
    loss = total(out, native);  loss.backward();  clip gradient norm to 1
    opt.step();  schedule.step()
    every 250 steps:
        v = evaluate(model, validation set)
        if (v.exact, v.lddt) > best: best = (v.exact, v.lddt);  keep a copy of the weights
load the kept weights
'''),
]

# ---------------------------------------------------------------- 9. Your sequence
MATH['your-sequence'] = r'''
<p>The playground accepts any \(s \in \{A,B\}^{12}\) and looks it up by its index \(m(s) = \sum_i [s_i = B]\,2^{i-1}\) in a table
of all 4,096 sequences. Each entry holds the ground-state fold \(X^\ast(s)\), the energy, the gap \(\Delta(s)\), the size of the
sequence's family and its group:</p>
\[ g(s) = \begin{cases}
   0 & \Delta(s) < 0.3 \quad\text{(non-folding protein)}\\
   1,\,2 & s \in \mathcal{K}\ \ \text{(known: trained on, held out)}\\
   3 & s \text{ in the homology group}\\
   4 & s \text{ in the unknown group}
   \end{cases} \]
<p>which partitions the universe as \(4096 = 2118 + 711 + 80 + 593 + 594\).</p>
'''
CODE['your-sequence'] = [
('Looking a sequence up', 'docs/index.html (playground)', '''
seq = the 12 letters typed, A -> 0, B -> 1
m = sum over i of seq[i] << i
entry = db.seqs[m]               # fold, gap, energy, family size n, MSA indices, group sp
group = ["non-folding", "known, trained on", "known, held out",
         "homology group", "unknown group"][entry.sp]
'''),
('Where the groups come from', 'pipeline/export_web.py', '''
code = {train: 1, val: 2, homology: 3, unknown: 4}
for m in 0 .. 4095:
    s = sequence with index m
    db.seqs[m].sp = code[split(s)] if s is a folding protein else 0
'''),
]

# ---------------------------------------------------------------- 10. Database MSA
MATH['database-msa'] = r'''
<p>The playground searches the whole universe with the training rule, but for every one of the 4,096 sequences, not only the
proteins: the family of \(s\) is \(\{s' \ne s : \mu(s' \mid s) \le 2\}\), sorted by margin, and the 32 closest are kept. The slider
picks the depth \(S\): the network reads the query and the first \(S - 1\) of them, \(a \in \{0,1\}^{S \times 12}\).</p>
<p>The pLDDT the page reports is the expectation over the head's 10 classes, each at its centre:</p>
\[ \mathrm{pLDDT}_i = \sum_{k=0}^{9} p_{ik}\;\frac{k + \tfrac12}{10}, \qquad \overline{\mathrm{pLDDT}} = \frac1L\sum_i \mathrm{pLDDT}_i . \]
<p>The calibration plot compares, over the unknown group and for \(S \in \{1, 2, 4, 8, 16\}\), the mean of
\(\overline{\mathrm{pLDDT}}\), the mean true lDDT and the exact-fold rate. A calibrated head would give
\(\mathbb{E}[\overline{\mathrm{pLDDT}}] \approx \mathbb{E}[\mathrm{lDDT}]\) at every depth.</p>
'''
CODE['database-msa'] = [
('The sequence database', 'pipeline/gen_db.js', '''
for each sequence m in 0 .. 4095:
    f = ground-state fold of m
    family = [ (EX[s][f] - Emin[s], s)  for s != m  if EX[s][f] - Emin[s] <= 2 ]
    sort family by margin
    db.seqs[m] = { fold f, gap, energy, n = len(family), msa = first 32 of family }
'''),
('Depth calibration', 'pipeline/export_web.py', '''
for S in [16, 8, 4, 2, 1]:
    for the proteins of the unknown group:
        out = model(query + first S-1 MSA rows, n_recycle = 3)
        record exact = (snap(out.x) == native fold), mean pLDDT, mean true lDDT
    store the three means for depth S
'''),
]

# ---------------------------------------------------------------- 11. Prediction
MATH['prediction'] = r'''
<p>The browser runs the same forward pass as PyTorch and reads four things from the last recycle.</p>
<p><b>Contact probability</b>, from the first distogram class: \(P(d_{ij} < 1.25) = \operatorname{softmax}(\text{dist}_{ij})_0\).</p>
<p><b>Expected aligned error</b>, with each of the 16 classes at a representative value \(c_k\) (\(0.125\), then the bin centres
\(0.375, \dots, 3.625\), and \(4\) for the open last class):</p>
\[ \mathrm{PAE}_{ij} = \sum_{k} p_{ijk}\, c_k . \]
<p><b>pTM</b>, a single score for the whole fold, the best over reference residues \(i\) of a TM-like average (scale \(d_0 = 1\)):</p>
\[ \mathrm{pTM} = \max_i \frac1L \sum_j \sum_k \frac{p_{ijk}}{1 + c_k^2}. \]
<p><b>Snapping.</b> The predicted positions \(x\) are off-lattice. The page finds the lattice conformation closest to them after the
best rotation and translation, but no reflection. With both centred (\(\tilde x\), \(\tilde X_c\)) and</p>
\[ A_c = \sum_i \tilde X_{c,i} \cdot \tilde x_i, \qquad B_c = \sum_i \tilde X_{c,i} \times \tilde x_i
   \;\;(\text{2D cross product } a_x b_y - a_y b_x), \]
\[ \min_{R \in SO(2),\, t}\ \frac1L \sum_i \lVert R\,X_{c,i} + t - x_i \rVert^2
   = \frac{\lVert \tilde X_c \rVert^2 + \lVert \tilde x \rVert^2 - 2\sqrt{A_c^2 + B_c^2}}{L}, \]
<p>and the snapped fold is the \(c\) that minimises it, over all 30,073 conformations.</p>
'''
CODE['prediction'] = [
('Forward pass and heads', 'pipeline/engine.js · run', '''
for r in 0 .. n_recycle:
    m, z = embed(query, msa) (+ recycled m, z, distances for r > 0)
    for each Evoformer block: m, z = block(m, z)
    s, trajectory = structure_module(Linear(m[row 1]), z)
dist    = softmax(Linear((z + z^T) / 2))         # 18 distance classes
pae     = softmax(Linear(z))                     # 16 aligned-error classes
plddt   = softmax(MLP(LN(s)))                    # 10 lDDT classes
pLDDT[i]  = sum_k plddt[i,k] * (k + 0.5) / 10
PAE[i,j]  = sum_k pae[i,j,k] * c[k]
contact[i,j] = dist[i,j,0]
pTM = max over i of mean over j of sum_k pae[i,j,k] / (1 + c[k]^2)
'''),
('Snapping to the lattice', 'pipeline/af_model.py · snap', '''
p = x - mean(x)                                  # centred prediction
for each conformation c (centred: C):
    A = sum_i (C_i . p_i);  B = sum_i (C_i x p_i)          # dot and 2D cross products
    r2[c] = (|C|^2 + |p|^2 - 2*sqrt(A^2 + B^2)) / L        # best rotation, no reflection
return argmin r2
'''),
]

# ---------------------------------------------------------------- 12. Hidden truth
MATH['hidden-truth'] = r'''
<p><b>RMSD</b> after the best superposition by a rotation (no reflection), with both structures centred:</p>
\[ \mathrm{RMSD}(x, x^\ast) = \sqrt{\frac{\lVert\tilde x\rVert^2 + \lVert\tilde x^\ast\rVert^2 - 2\sqrt{A^2 + B^2}}{L}}, \qquad
   A = \sum_i \tilde x_i \cdot \tilde x^\ast_i, \quad B = \sum_i \tilde x_i \times \tilde x^\ast_i . \]
<p>In 2D the optimal angle is \(\varphi = \operatorname{atan2}(B, A)\), so no singular value decomposition is needed.</p>
<p><b>Exact fold.</b> The prediction is right when the snapped conformation is the native one,
\(\operatorname{snap}(x) = X^\ast(s)\). It is a <em>mirror image</em> when \(\operatorname{snap}(x) = \bar X^\ast(s)\), the native
fold reflected through \(y \to -y\) (a different element of \(\Omega_{12}\)).</p>
<p><b>lDDT</b> is computed as in the Losses box, from the predicted and native distances.</p>
<p><b>Rates.</b> For a group \(G\), the right-fold rate is
\(\frac{1}{|G|}\sum_{s \in G} [\operatorname{snap}(x_s) = X^\ast(s)]\); for example 496 of the 594 proteins of the unknown group,
84%.</p>
'''
CODE['hidden-truth'] = [
('Scoring a prediction', 'pipeline/af_model.py · rmsd, evaluate', '''
function rmsd(a, b):
    a = a - mean(a);  b = b - mean(b)
    A = sum_i a_i . b_i;  B = sum_i (a_i.x*b_i.y - a_i.y*b_i.x)
    return sqrt( max(0, (|a|^2 + |b|^2 - 2*hypot(A, B)) / L) )

for each protein of a group:
    out = model(query + 16 MSA rows, n_recycle = 3)
    c = snap(out.x)
    exact  = (c == native fold)
    mirror = (c == mirror(native fold))   # reflect y -> -y, look the walk up again
    record exact, mirror, rmsd(out.x, native), lddt(out.x, native), mean pLDDT
'''),
]
