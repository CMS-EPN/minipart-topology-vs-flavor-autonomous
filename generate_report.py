"""Generate a formal LaTeX report (report.tex) from metrics.json + figures."""
import json

M = json.load(open("metrics.json"))
R = M["results"]
CM = M["cms"]
AB = M["ablation"]
CN = ["Hbb", "Hcc", "QCD"]
VD = {1: "node-only (baseline)", 2: "node + pairwise (concat)",
      3: "node + pairwise (additive attention bias)",
      4: "node + pairwise (concat + bias)"}


def pct(x):  # x already in percent
    return f"{x:.2f}"


def a3(x):   # auc 3 decimals
    return f"{x:.3f}"


def esc(s):
    s = (s.replace("≈", r"$\approx$").replace("Δ", r"$\Delta$")
          .replace("—", "--").replace("≥", r"$\ge$").replace("→", r"$\to$"))
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


d_acc = (R["2"]["acc"] - R["1"]["acc"]) * 100
d_hh = R["2"]["hbb_hcc"] - R["1"]["hbb_hcc"]
d_sq = R["2"]["sig_qcd"] - R["1"]["sig_qcd"]
best = max(R, key=lambda v: R[v]["acc"])

sa1 = M["seed_acc"]["1"]; sa2 = M["seed_acc"]["2"]
import statistics as st
m1, s1 = st.mean(sa1), st.pstdev(sa1)
m2, s2 = st.mean(sa2), st.pstdev(sa2)

# ---- variant results table ----
VD_SHORT = {1: "node-only", 2: "+ pairwise (concat)",
            3: "+ pairwise (bias)", 4: "+ pairwise (concat+bias)"}
res_rows = ""
for v in ["1", "2", "3", "4"]:
    r = R[v]
    res_rows += (f"V{v} & {VD_SHORT[int(v)]} & {pct(r['acc']*100)} & {a3(r['ovr'])} & "
                 f"{a3(r['per_auc']['Hbb'])} & {a3(r['per_auc']['Hcc'])} & "
                 f"{a3(r['per_auc']['QCD'])} & {a3(r['hbb_hcc'])} & {a3(r['sig_qcd'])} \\\\\n")

# ---- ablation table (all rows) ----
abl_rows = ""
for i, row in enumerate(AB, 1):
    abl_rows += (f"{i} & \\texttt{{{esc(row['feature'])}}} & {pct(row['baseline'])} & "
                 f"{pct(row['ablated'])} & {row['delta']:+.2f} & {esc(row['reason'])} \\\\\n")

# top pairwise + node highlights for prose
top5 = AB[:5]
top5_txt = ", ".join(f"\\texttt{{{esc(r['feature'])}}} ({r['delta']:+.2f}\\,pp)" for r in top5)

verdict = "YES" if d_acc > 0.5 else ("UNCERTAIN" if abs(d_acc) <= 0.5 else "NO")

TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{longtable}
\usepackage{xcolor}
\usepackage{float}
\usepackage[labelfont=bf,font=small]{caption}
\usepackage{siunitx}
\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}
\usepackage{titlesec}
\titleformat{\section}{\large\bfseries\color{blue!30!black}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.6em}{}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}

\title{\bfseries MiniParT Three-Class Classifier:\\
A Physics-Driven Variable Study with Pairwise Dijet Interactions}
\author{CMS 2016 UL NanoAODSIM --- \texttt{ttH(bb)} / \texttt{ttH(cc)} / QCD\\
\small Report prepared for daxrpm@proton.me}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
\noindent
We reproduce and extend a compact ParticleTransformer-inspired (\emph{MiniParT})
three-class jet classifier that separates Higgs-to-$b\bar b$ (\textbf{Hbb}, label 0),
Higgs-to-$c\bar c$ (\textbf{Hcc}, label 1) and QCD multijet (\textbf{QCD}, label 2)
events, using \emph{only} kinematic and jet-composition variables --- \textbf{no
b/c-tagging discriminants of any kind}. From each event we take the two leading
anti-$k_T$ (AK4) jets and build a 20-dimensional node feature vector; we then add a
9-dimensional set of interpretable and ParT-inspired \emph{pairwise} (dijet) features.
Four model variants are compared: node-only (V1), pairwise concatenation (V2),
pairwise additive attention bias (V3), and both mechanisms combined (V4).
On a balanced, held-out test set of """ + f"{3*M['n_min']:,}".replace(",", r"\,") + r""" events
the classifier reaches an overall accuracy of """ + pct(R[best]['acc']*100) + r"""\%.
The central physics result is unambiguous: the two-jet topology is \emph{easily}
separated from QCD (one-vs-rest AUC $\approx 0.93$), whereas \textbf{Hbb versus Hcc
flavour separation is intrinsically poor} (AUC $\approx 0.53$) in the absence of
flavour taggers. Pairwise features give a small but reproducible improvement
(V1$\to$V2: """ + f"{d_acc:+.2f}" + r"""\,pp overall accuracy), acting mostly on the
event \emph{topology} rather than on flavour.
\end{abstract}

\section{Objective}
The question addressed is twofold: (i) \emph{which physically-motivated jet variables
carry the discriminating power} for the three-class problem, and (ii) \emph{do
pairwise (dijet) interaction features help}, and if so, do they help with the
hard \textbf{Hbb-vs-Hcc} flavour problem or only with the easier
\textbf{signal-vs-QCD} topology problem. All tagger branches
(\texttt{Jet\_btagDeepFlav*}, \texttt{Jet\_btagDeepB}, \texttt{Jet\_particleNet*}, \dots)
are excluded by construction, so the study isolates the information contained in
kinematics, jet composition and dijet geometry alone.

\section{Data and event selection}
Three CMS RunIISummer20UL16 NanoAODv9 samples are used, mapped to truth labels as:
\texttt{ttHTobb}$\to$0 (Hbb), \texttt{ttHTocc}$\to$1 (Hcc),
\texttt{QCD\_Pt\_80to170\_bcToE}$\to$2 (QCD). In each event we select AK4 jets with
$p_T>30$\,GeV, $|\eta|<2.4$ and tight jet ID (\texttt{Jet\_jetId}$\ge 2$); events with
fewer than two such jets are discarded, and the ordered pair
(jet$_1$ = leading $p_T$, jet$_2$ = subleading $p_T$) is retained. Each class is
truncated to the size of the smallest class (""" + f"{M['n_min']:,}".replace(",", r"\,") + r"""
events per class, """ + f"{3*M['n_min']:,}".replace(",", r"\,") + r""" total), giving a
perfectly balanced dataset. A fixed, label-stratified 70/15/15 train/validation/test
split is applied; all preprocessing (standard scaling) is fit \emph{only} on the
training fold. The baseline seed is 42; seeds $\{0,1,7,42,123\}$ are used to quantify
run-to-run variation.

\section{Feature engineering}
\subsection{Node features (20 = $2\times10$)}
For each of the two jets we compute 10 features:
$\log p_T$, $\eta$, $\phi$, $\log m$ (mass clipped at 0.1\,GeV),
\texttt{nConstituents}, charged-hadron fraction \texttt{chHEF}, neutral-hadron
fraction \texttt{neHEF}, pileup ID \texttt{puId}, quark--gluon likelihood
\texttt{qgl} (missing values set to $-1$), and charged-EM fraction \texttt{chEmEF}.
\emph{Physics rationale:} $\log m$ is the single most discriminating non-tagger
variable (Higgs daughter jets are heavier than light QCD jets; b-jets heavier than
c-jets); \texttt{nConstituents} reflects the longer b-hadron decay chain;
\texttt{chHEF}/\texttt{neHEF} are shifted by semileptonic b decays; \texttt{qgl} and
\texttt{puId} suppress gluon-initiated and pileup jets respectively.

\subsection{Pairwise dijet features (9)}
From the 4-momenta $p_1,p_2$ (reconstructed from $p_T,\eta,\phi,m$) we build four
ParT-inspired logarithmic interaction variables and five directly interpretable
dijet quantities:
\begin{align*}
\log\Delta &= \log(\Delta R_{12}+\epsilon), &
\log k_T &= \log(\min(p_{T1},p_{T2})\,\Delta R_{12}+\epsilon),\\
\log z &= \log\!\Big(\tfrac{\min(p_{T1},p_{T2})}{p_{T1}+p_{T2}}+\epsilon\Big), &
\log m^2 &= \log\big((p_1+p_2)^2+\epsilon\big),
\end{align*}
plus $\log$(dijet $p_T$), dijet $\eta$, $|\Delta\eta|$, $|\Delta\phi|$ (wrapped to
$[0,\pi]$) and the $p_T$ balance $(p_{T1}-p_{T2})/(p_{T1}+p_{T2})$. The invariant-mass
term $\log m^2$ is expected to peak near $m_H=125$\,GeV for ttH and to fall smoothly
for QCD; small $k_T$ and symmetric $z\approx0.5$ tag collinear, signal-like splittings.

\section{Model and training}
The MiniParT backbone is a 3-layer MLP with hidden dimensions
$[128,64,32]$, GELU activations and dropout 0.3 between layers, producing 3 logits
trained with cross-entropy. Optimisation uses Adam ($\text{lr}=10^{-3}$,
weight decay $10^{-4}$), cosine-annealing over 30 epochs, batch size 512, and early
stopping (patience 5 on validation loss). The four variants differ only in how the
9 pairwise features enter: \textbf{V1} ignores them; \textbf{V2} concatenates them to
the 20-dim input (29-dim input); \textbf{V3} projects them through a learned linear
layer to a 128-dim vector added to the first layer's pre-activation (additive
attention bias); \textbf{V4} uses both.

\section{Results}
Table~\ref{tab:res} summarises all four variants on the held-out test set.
Figure~\ref{fig:summary} shows the same numbers as a grouped bar chart.

\begin{table}[H]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Test-set performance of the four variants (seed 42). OvR = one-vs-rest.}
\label{tab:res}
\begin{tabular}{clcccccccc}
\toprule
 & Variant & Acc [\%] & OvR AUC & \multicolumn{3}{c}{Per-class OvR AUC} & Hbb-vs-Hcc & Sig-vs-QCD\\
\cmidrule(lr){5-7}
 & & & & Hbb & Hcc & QCD & AUC & AUC\\
\midrule
""" + res_rows + r"""\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]\centering
\includegraphics[width=0.82\textwidth]{summary_comparison.png}
\caption{Variant comparison. Test accuracy and Signal-vs-QCD AUC are essentially
flat across variants; the Hbb-vs-Hcc AUC stays near 0.53 for all variants, showing
that neither concatenation nor the attention-bias mechanism unlocks meaningful
flavour separation without taggers.}
\label{fig:summary}
\end{figure}

\subsection{ROC curves and confusion matrices}
For every variant we produce the two required deliverables: a multi-class (OvR) ROC
curve with per-class AUC, and a row-normalised confusion matrix. The pattern is the
same for all four variants, so we discuss V1 (baseline) and V2 (best pairwise gain)
in detail and provide V3/V4 for completeness.

\textbf{How to read the ROC (Fig.~\ref{fig:rocV1}--\ref{fig:rocV2}).} Each curve is
one class treated as ``signal'' against the other two. The green \textbf{QCD} curve
hugs the top-left corner (AUC $\approx0.92$--$0.93$): QCD is cleanly identified. The
blue (Hbb) and red (Hcc) curves lie close together and much nearer the diagonal
(AUC $\approx0.71$--$0.72$), and crucially they are hard to separate \emph{from each
other}.

\textbf{How to read the confusion matrix (Fig.~\ref{fig:cmV1}--\ref{fig:cmV2}).} Rows
are the true class, columns the prediction, values are row-normalised percentages.
The QCD row is strongly diagonal (""" + f"{CM['2'][2][2]:.1f}" + r"""\% correct in V2),
whereas the Hbb and Hcc rows leak heavily into each other: in V2, """ + f"{CM['2'][0][1]:.1f}" + r"""\%
of true Hbb jets are called Hcc and """ + f"{CM['2'][1][0]:.1f}" + r"""\% of true Hcc are called Hbb.
This off-diagonal Hbb$\leftrightarrow$Hcc block is the quantitative face of the
flavour-separation limitation.

\begin{figure}[H]\centering
\includegraphics[width=0.49\textwidth]{roc_V1.png}\hfill
\includegraphics[width=0.49\textwidth]{cm_V1.png}
\caption{\textbf{Variant 1 (node-only).} Left: multi-class ROC. Right: normalised
confusion matrix. QCD is well separated; Hbb and Hcc are strongly confused.}
\label{fig:rocV1}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.49\textwidth]{roc_V2.png}\hfill
\includegraphics[width=0.49\textwidth]{cm_V2.png}
\caption{\textbf{Variant 2 (node + pairwise, concatenation).} Adding the 9 dijet
features slightly sharpens all curves and lifts QCD identification, but the
Hbb/Hcc block is essentially unchanged.}
\label{fig:cmV1}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.49\textwidth]{roc_V3.png}\hfill
\includegraphics[width=0.49\textwidth]{roc_V4.png}
\caption{Multi-class ROC for \textbf{Variant 3} (additive attention bias, left) and
\textbf{Variant 4} (concat + bias, right). They are numerically indistinguishable
from V2.}
\label{fig:rocV2}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.49\textwidth]{cm_V3.png}\hfill
\includegraphics[width=0.49\textwidth]{cm_V4.png}
\caption{Confusion matrices for \textbf{Variant 3} (left) and \textbf{Variant 4}
(right).}
\label{fig:cmV2}
\end{figure}

\section{Feature ablation}
On V2 we perform a leave-one-out ablation on the test set: each feature is set to its
training mean (i.e.\ zero after scaling) and the accuracy drop $\Delta\text{acc}$ is
measured. Table~\ref{tab:abl} ranks all 29 inputs. The most impactful inputs are
""" + top5_txt + r""". The largest single contributor is the total dijet
$p_T$ (a pairwise feature), followed by the charged-EM fraction and $\log$-mass of the
jets --- consistent with the physics expectation that jet mass and dijet topology
carry most of the non-tagger discriminating power. Individual $\Delta\text{acc}$
values are small (all $<1$\,pp) because the information is highly redundant across the
20+9 correlated inputs.

{\footnotesize\setlength{\tabcolsep}{4pt}
\begin{longtable}{clcccp{5.6cm}}
\caption{Leave-one-out ablation on V2, ranked by accuracy drop.}
\label{tab:abl}\\
\toprule
\# & Feature & Base [\%] & Ablated [\%] & $\Delta$acc [pp] & Physics reason\\
\midrule
\endfirsthead
\toprule
\# & Feature & Base [\%] & Ablated [\%] & $\Delta$acc [pp] & Physics reason\\
\midrule
\endhead
""" + abl_rows + r"""\bottomrule
\end{longtable}}

\section{Flavour separation vs.\ topology separation}
To disentangle the two questions we compute, for every variant, two binary AUCs on the
test set:
\begin{itemize}\itemsep2pt
\item \textbf{Hbb-vs-Hcc AUC} --- restricted to labels $\{0,1\}$, score
$P(\text{Hbb})-P(\text{Hcc})$;
\item \textbf{Signal-vs-QCD AUC} --- all events, signal $=$ labels $0{+}1$, score
$P(\text{Hbb})+P(\text{Hcc})$.
\end{itemize}
The values (Table~\ref{tab:res}, last two columns) tell the whole story:
Signal-vs-QCD sits at $\sim0.93$ for every variant, while Hbb-vs-Hcc barely exceeds
0.53 --- only marginally above the 0.5 random baseline. Pairwise features move the
Signal-vs-QCD AUC by """ + f"{d_sq:+.3f}" + r""" and the Hbb-vs-Hcc AUC by only
""" + f"{d_hh:+.3f}" + r""" (V1$\to$V2). \textbf{The dijet features therefore act on
topology, not on flavour} --- exactly as expected, since $b$/$c$ discrimination lives
in secondary-vertex and track information that is deliberately excluded here.

\section{Run-to-run stability}
Over seeds $\{0,1,7,42,123\}$: V1 accuracy $= """ + f"{m1:.2f} \\pm {s1:.2f}" + r"""$\%,
V2 accuracy $= """ + f"{m2:.2f} \\pm {s2:.2f}" + r"""$\%. The V1$\to$V2 gain
(""" + f"{d_acc:+.2f}" + r"""\,pp) is comparable to the run-to-run spread, so it is a
real but small effect rather than a large architectural win.

\section{Conclusions}
\subsection*{Ranked variable recommendations}
Ordered by ablation impact, the highest-value inputs are:
\begin{enumerate}\itemsep1pt
""" + "".join(
    f"\\item \\texttt{{{esc(r['feature'])}}}: $\\Delta$acc $= {r['delta']:+.2f}$\\,pp --- {esc(r['reason'])}\n"
    for r in AB[:8]) + r"""\end{enumerate}

\subsection*{Do pairwise features help? --- \textbf{""" + verdict + r"""} (small, topology-only)}
\begin{itemize}\itemsep1pt
\item Overall accuracy gain V1$\to$V2: \textbf{""" + f"{d_acc:+.2f}" + r"""\,pp}.
\item Hbb-vs-Hcc AUC gain V1$\to$V2: \textbf{""" + f"{d_hh:+.3f}" + r"""} (negligible).
\item Signal-vs-QCD AUC gain V1$\to$V2: \textbf{""" + f"{d_sq:+.3f}" + r"""}.
\item Best variant overall: \textbf{V""" + best + r"""}, but V2/V3/V4 are statistically equivalent.
\end{itemize}

\subsection*{Main limitations}
\begin{enumerate}\itemsep1pt
\item \textbf{No flavour taggers by design.} $b$/$c$ identification relies on
secondary vertices and impact parameters that are excluded, so Hbb-vs-Hcc separation
is intrinsically capped near AUC $0.53$; this is the dominant limitation.
\item \textbf{Two-jet event summary.} Only the two leading jets are used, discarding
the rest of the ttH final state (additional jets, leptons, $E_T^{\text{miss}}$) and
the full particle-level substructure that a real ParticleTransformer exploits.
\item \textbf{Sample scope and weighting.} Each class is capped and balanced;
\texttt{QCD\_bcToE} is a single slice of the QCD spectrum, so absolute rates require
cross-section/luminosity weighting before any physics interpretation, and the
balanced accuracy is not a physical purity.
\end{enumerate}

\vspace{0.6em}\hrule\vspace{0.4em}
{\small All results are produced by \texttt{mini\_model\_study.py}
(\texttt{python mini\_model\_study.py}); this report is generated from
\texttt{metrics.json} by \texttt{generate\_report.py}.}

\end{document}
"""

open("report.tex", "w").write(TEX)
print("wrote report.tex")
