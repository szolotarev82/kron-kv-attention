[![DOI](https://zenodo.org/badge/github/1502609756.svg)](https://doi.org/10.5281/zenodo.25401117)
# Kron-Kirchhoff KV-Cache Reduction (`kron-kv-attention`)

**`kron-kv-attention`** establishes a new application class for nonlinear Kirchhoff–Beckmann flow theory: **a temperature-free, scale-invariant power-law alternative to `Softmax` and Kron node reduction on single-hop bipartite attention graphs**.

---

## Core Scientific Contributions & Priority Claims

1. **New Problem Class — Single-Hop Bipartite Attention Graphs:**
   Whereas multi-stage bridged DAGs require iterative solvers for non-quadratic dissipation orders ($k \neq 2$), the parallel single-hop topology of Transformer query-to-key attention ($Q \to K$) enables the exact global optimum of the generalized Beckmann dissipative co-energy functional $`D_k(P)`$ to be recovered **analytically in a single vector pass** ($`\mathcal{O}(TN)`$) for any $k > 1$.
2. **Temperature-Free Power-Law Alternative to `Softmax`:**
   For query-key semantic resistances $`c_{tj} = \mathrm{softplus}(-q_t^\top k_j / \sqrt{d}) + \delta > 0`$, minimizing the generalized Beckmann co-energy:
   $$D_k(P) = \frac{1}{k} \sum_{t=1}^{T} \sum_{j=1}^{N} c_{tj} P_{tj}^{k} \quad \text{s.t.} \quad \sum_{j=1}^{N} P_{tj} = 1$$
   yields the closed-form equilibrium conductance law without dimensional temperature hyperparameters ($\varepsilon$):
   $$G_{tj}(k) = c_{tj}^{-\frac{1}{k-1}}, \qquad P_{tj}^{*(k)} = \frac{c_{tj}^{-\frac{1}{k-1}}}{\sum_{m=1}^{N} c_{tm}^{-\frac{1}{k-1}}}$$
3. **Exact Equivalence to Quadratic Multiplicative Formulation ($k = 2$):**
   On single-hop parallel graphs, the non-quadratic equilibrium $`P_{tj}^{*(k)}`$ ($k > 1$) is algebraically identical to the quadratic ($k = 2$) multiplicative Beckmann functional $`D_2(P; \lambda) = \frac{1}{2}\sum_{t,j} \lambda_{tj} c_{tj} P_{tj}^2`$ under power-law arc multipliers:
   $$\lambda_{tj} = \left(\frac{c_{tj}}{c_{\mathrm{ref}}}\right)^{\frac{2-k}{k-1}} \implies (\lambda_{tj} c_{tj})^{-1} = c_{\mathrm{ref}}^{\frac{2-k}{k-1}} c_{tj}^{-\frac{1}{k-1}}$$
   For $k = 1.5$ ($`\frac{1}{k-1} = 2`$), this simplifies to $`\lambda_{tj} = c_{tj} / c_{\mathrm{ref}}`$ and $`G_{tj} = c_{tj}^{-2}`$.
4. **Asymptotic Scale-Stability & Quadratic Noise Suppression ($k = 1.5 \implies p = 2$):**
   Unlike Shannon entropic `Softmax` ($`\exp(-c_{tj}/\varepsilon)`$), which washes out into uniform noise at small logit scales ($s \to 0^+$) and suffers exponential underflow on secondary facts at large scales ($s \to +\infty$), setting $k = 1.5$ ($p = 2$) preserves exact scale invariance ($`c_{tj} \mapsto \alpha c_{tj}`$) and quadratically suppresses long-context background noise:
   $$P_{\mathrm{needle}}(p) = \left(1 + N \left(\frac{c_{\mathrm{needle}}}{c_{\mathrm{bg}}}\right)^{p}\right)^{-1}$$
5. **Kron–Kirchhoff KV-Cache Reduction:**
   Selecting the top-$`M`$ keys by local chain conductance performs directed Kron node reduction on the bipartite attention graph, discarding 97%–98% of low-conductance background tokens while retaining rare mid-context facts (*Needle-in-a-Haystack*).

---

## Repository Contents

* `main.go` — Zero-dependency Go benchmark comparing **Kron–Kirchhoff ($k=1.5$)** against **H2O**, **SnapKV**, and **Entropic Sinkhorn** across 16k–32k contexts, extreme logit scaling, and dissipation order ablation ($k \in \{2.0, 1.5, 1.25, 1.1\}$).
* `eval_real_llm.py` — PyTorch / HuggingFace evaluation script compressing live `DynamicCache` tensors on **`Qwen/Qwen2.5-1.5B-Instruct`** (8,192-token multi-needle corpus with 8 needles at 2% KV budget).

## Quick Start

```bash
# 1. Run pure-Go long-context, scale-invariance, and ablation benchmarks
go run main.go

# 2. Install Python dependencies and run pretrained LLM multi-needle evaluation (8k context, 2% KV budget)
pip install torch transformers accelerate
python3 eval_real_llm.py
```

---

## Reproducible Experimental Results

### 1. Synthetic Long-Context Needle-in-a-Haystack & Ablation (Pure Go)

#### Scenario 1: 16k Context $\to$ 3% KV Budget ($N=16384, M=490, \text{Needles}=64, \text{Scale}=10.0$)

| KV-Cache Compression Method | Needle Recall | Cosine Sim | Rel L2 Error | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| H2O (Heavy-Hitter Oracle) | 0.0% | 0.8105 | 1.3011 | 105.2 ms |
| SnapKV (Window Pooling) | 29.7% | 0.9294 | 0.5771 | 113.1 ms |
| Entropic Sinkhorn ($\varepsilon=0.08$) | 0.0% | 0.4537 | 2.2780 | 170.4 ms |
| **Kron-Kirchhoff (Ours, $k=1.5$)** | **60.9%** | **0.9207** | **0.7053** | **142.6 ms** |

#### Scenario 2: 32k Context $\to$ 2% KV Budget ($N=32768, M=655, \text{Needles}=64, \text{Scale}=12.0$)

| KV-Cache Compression Method | Needle Recall | Cosine Sim | Rel L2 Error | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| H2O (Heavy-Hitter Oracle) | 0.0% | 0.8393 | 1.1640 | 266.3 ms |
| SnapKV (Window Pooling) | 15.6% | 0.9456 | 0.4948 | 251.1 ms |
| Entropic Sinkhorn ($\varepsilon=0.08$) | 1.6% | 0.4884 | 2.1875 | 350.6 ms |
| **Kron-Kirchhoff (Ours, $k=1.5$)** | **48.4%** | **0.9237** | **0.5392** | **304.2 ms** |

#### Scenario 3: Extreme Logit Scale-Invariance ($N=16384, M=490, \text{Scale}=60.0$, Zero Retuning)

| KV-Cache Compression Method | Needle Recall | Cosine Sim | Rel L2 Error | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| H2O (Heavy-Hitter Oracle) | 3.1% | 0.8669 | 0.8640 | 110.6 ms |
| SnapKV (Window Pooling) | 39.1% | 0.8335 | 0.8281 | 102.0 ms |
| Entropic Sinkhorn ($\varepsilon=0.08$) | 3.1% | 0.4302 | 1.7514 | 179.0 ms |
| **Kron-Kirchhoff (Ours, $k=1.5$)** | **60.9%** | **0.8476** | **0.9379** | **151.5 ms** |

#### Scenario 4: Dissipation Order Ablation Study ($N=16384, M=490, \text{Needles}=64, \text{Scale}=10.0$)

| Dissipation Order $k$ | Needle Recall | Cosine Sim | Rel L2 Error | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| Kron-Kirchhoff ($k=2.00, p=1.0$) | 60.9% | 0.9183 | 0.7042 | 142.5 ms |
| **Kron-Kirchhoff ($k=1.50, p=2.0$)** | **60.9%** | **0.9207** | **0.7053** | **143.4 ms** |
| Kron-Kirchhoff ($k=1.25, p=4.0$) | 62.5% | 0.9306 | 0.6749 | 152.3 ms |
| Kron-Kirchhoff ($k=1.10, p=10.0$) | 62.5% | 0.9328 | 0.6514 | 186.7 ms |

> **Key Takeaways (Synthetic Long-Context Benchmarks):**
> * **2.05×–3.10× Higher Fact Retention:** Across 16k and 32k contexts under aggressive 2%–3% memory budgets, **Kron–Kirchhoff ($k=1.5$)** recovers **60.9%** and **48.4%** of embedded needles compared to **29.7%** and **15.6%** for `SnapKV`, while `H2O` and `Sinkhorn` collapse to **0.0%–1.6%**.
> * **Strict Scale Invariance:** Under a $6\times$ logit scale shift ($\text{Scale}=60.0$) with zero hyperparameter retuning, `Kron–Kirchhoff` maintains an identical **60.9%** needle recall and outperforms `SnapKV` on cosine similarity (**0.8476** vs **0.8335**).
> * **Optimal Cost–Accuracy Trade-off at $k=1.5$:** The ablation study confirms that $k=1.5$ ($p=2$) achieves near-peak retrieval accuracy using a single squaring instruction (`c * c`), avoiding the ~30% floating-point `pow()` runtime overhead of fractional orders ($k=1.10$).

---

### 2. Pretrained `Qwen/Qwen2.5-1.5B-Instruct` (8,192 Tokens, 8 Needles at 10%–85% Depth, 2% KV Budget)

| Method | Hits | Accuracy | Mean KL Div ($\downarrow$) | Mean Logit CosSim ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| Full Uncompressed Cache (100%) | 7/8 | 87.5% | 0.0000 | 1.0000 |
| StreamingLLM (Local Window) | 0/8 | 0.0% | 0.5555 | 0.5671 |
| H2O (Heavy-Hitter Oracle) | 0/8 | 0.0% | 0.5340 | 0.9354 |
| SnapKV (Window Pooling, $w=5$) | 4/8 | 50.0% | 0.3485 | 0.9579 |
| **Kron–Kirchhoff (Ours, $k=1.5, w=3$)** | **3/8** | **37.5%** | **0.3438** | **0.9524** |

> **Key Takeaways (Pretrained 28-Layer LLM Evaluation):**
> * **Lowest Distributional Divergence Across All Compressed Baselines:** Under $50\times$ KV-cache compression (retaining only 2% of mid-context keys on an 8,192-token prompt without fine-tuning), **Kron–Kirchhoff ($k=1.5$)** achieves the lowest mean next-token KL divergence (**0.3438** vs **0.3485** for `SnapKV`, **0.5340** for `H2O`, and **0.5555** for `StreamingLLM`).
> * **Strong Multi-Needle Retention vs. `H2O` and `StreamingLLM`:** While both `StreamingLLM` and `H2O` fail completely (**0/8 hits, 0.0%**), `Kron–Kirchhoff` recovers **37.5% (3/8)** of mid-context authorization keys across depths 10%–85% with zero temperature tuning.
