# CRR-Net: Complex Resonant Refinement Network

**Status:** Final / Archived — research code released *as-is*  
**Framework:** PyTorch  
**Visibility:** Intended for a public GitHub release  

---

## Project Status (Final)
This repository is released *as-is* for transparency and reproducibility.  
**No further development or maintenance is planned.**

---

## Abstract
**Semantic Resonance vs. Discrete Computation: Empirical Delimitation of CRR-Net’s Operational Domain.**

This project abandons the ontological slogan (“truth is resonance”) and instead evaluates a falsifiable hypothesis of inductive bias: representing states in $\mathbb{C}^d$ may induce a geometry distinct from the real domain, potentially advantageous for relational dependencies. We implement attention via the Hermitian inner product $\langle q,k\rangle=q^\*k$ using real-valued logits:
\[
s(q,k)=\frac{\mathrm{Re}(q^\*k)}{\sqrt{d_k}}.
\]

To falsify this hypothesis, we designed a strict iso-capacity **Bridge Protocol** (equated parameter and compute budget) comparing CRR-Net against a standard real-valued Transformer across $S=10$ seeds. In strict logic (Parity $N=12$ under OOD generalization), both models remain near chance; under this configuration, **phase provides no observable advantage** against the limits of soft aggregation (softmax) and the difficulty of generalizing global non-linear functions. In language modeling (controlled micro-corpus), CRR-Net trains stably under energy-preserving initialization, though the hypothesis “phase $\to$ semantic relations” remains open and requires validation on standard benchmarks (e.g., WikiText-2) and explicit suppression metrics beyond positive soft attention.

---

## Key Mathematical Concepts

### 1) Hermitian Attention (Real-logit)
Compatibility is scored using the real part of the Hermitian inner product:

\[
\langle q,k\rangle=q^\*k=\sum_i \overline{q_i}\,k_i,
\qquad
s(q,k)=\frac{\mathrm{Re}(q^\*k)}{\sqrt{d_k}}.
\]

Attention is defined as:

\[
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(S)\,V,
\qquad
S_{ij}=s(q_i,k_j).
\]

**Note:** Standard softmax yields non-negative weights. This implements *sign-sensitive similarity* via $\mathrm{Re}(q^\*k)$, but it does **not** guarantee explicit “destructive interference.” If phase-based cancellation is desired, the mechanism must allow it (see Limitations).

### 2) Energy-Preserving Initialization (Complex Domain)
Let $W=A+iB$, with $A,B\sim\mathcal{N}(0,1/n_{in})$. Then:

\[
\mathbb{E}|W|^2=\mathbb{E}(A^2+B^2)\approx\frac{2}{n_{in}}.
\]

This helps stabilize training in $\mathbb{C}$.

---

## Installation

```bash
git clone https://github.com/<your-username>/CRR-Net.git
cd CRR-Net
pip install -r requirements.txt
Reproducing Experiments
Bridge Protocol (Parity N=12, OOD)

To check the operational boundary on discrete logic:
from experiments import bridge_parity
bridge_parity.run_bridge_v2(seeds=10)

NLP Prototype (Toy Micro-corpus)
To check numerical stability and convergence:
from experiments import toy_nlp
toy_nlp.run()
The toy NLP experiment is intended to verify numerical stability and convergence, not to claim semantic generalization.

Experimental Results Summary:
Task	                    Domain	                      Metric    	  CRR-Net (Complex)	    Baseline (Real)	      Conclusion
Parity $N=12$ (OOD)	      Logic / global nonlinearity	  Accuracy	    $\approx 60%$	        $\approx 62%$	        No advantage observed (this configuration).
Toy NLP (micro-corpus)	  Stability / feasibility	      Loss	        converges (< 0.37)	  N/A	                  Stable training; not evidence of semantic OOD.

Limitations (Honest Boundary)

Discrete logic / arithmetic: CRR-Net is not recommended (in current form) for tasks requiring robust OOD generalization without additional mechanisms (recurrence, hard attention, explicit algorithmic bias).
NLP: Micro-corpus convergence may reflect memorization. Proper validation requires benchmarks like WikiText-2 (perplexity, splits, iso-capacity baselines, $S\ge10$ seeds).
Interference / cancellation: Softmax attention uses non-negative weights. If phase-based cancellation is the target, one must test signed/complex-weighted aggregation or phase-gated mixtures and measure suppression explicitly.
Cost: Complex ops increase compute (often ~2–4× real ops depending on implementation and iso-capacity matching).

In sum;
A reproducible implementation of Hermitian real-logit attention in a complex-valued network, evaluated under a strict iso-capacity Bridge Protocol.  
Result: no observable advantage on Parity N=12 (OOD) vs a real Transformer in this configuration. Stable training demonstrated on a toy micro-corpus. Released as-is.

AI Assistance / Transparency (Disclosure)

This project was conceived and directed by Carlos Ledesma-Alonso.
I relied heavily on LLM assistance—specifically ChatGPT (OpenAI) and Gemini (Google)—for iterative code generation, mathematical notation cleanup, and documentation structure. Without this assistance, I would not have been able to implement and present the project coherently.
All final decisions, experimental choices, claims, and responsibility for any errors remain mine.

Citation:
@misc{crrnet2026,
  title        = {CRR-Net: Complex Resonant Refinement Network},
  author       = {Carlos Ledesma-Alonso},
  year         = {2026},
  note         = {GitHub repository / research code (final, archived; released as-is)}
}
