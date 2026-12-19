# Chapter 2: Understanding Foundation Models

> Notes on *AI Engineering* by Chip Huyen, written from the video walkthrough and checked against the book.
> Where the video was wrong or incomplete, the fix is in the text. Every fix is also listed in [Corrections to the video](#corrections-to-the-video).

You rarely train a foundation model yourself, but its design choices shape how you use it. This chapter looks at a model from four angles:

| Angle | Question it answers |
|---|---|
| **1. Training data** | What did the model learn from, and where will it be weak? |
| **2. Modeling** | Architecture (transformer) and size (parameters, tokens, compute) |
| **3. Post-training** | How does a text completer become a helpful, safe assistant? |
| **4. Sampling** | How does the model choose its output, and why does it hallucinate or answer inconsistently? |

---

## 1. Training data

> A model is only as good as the data it was trained on.

- **Common Crawl:** a nonprofit crawl of billions of web pages a month. Widely used, but full of low-quality text, fake news and bias.
- **C4 (Colossal Clean Crawled Corpus):** Google's **filtered** version of Common Crawl, cleaned with heuristics.
- **Quality beats quantity:** a small model trained on high-quality data can outperform a larger model trained on low-quality data.

### Multilingual models

English is almost **half** of Common Crawl (~46%). Many widely spoken languages are **low-resource**: they have very little training data.

| Problem | Why it happens | Example |
|---|---|---|
| **Worse quality** | Under-representation in training data → underperformance | GPT-4 scores much lower on MMLU in Telugu than in English |
| **Translation is not a full fix** | You depend on translation quality, and meaning can be lost | Vietnamese pronouns encode the relationship between speakers; this is lost when translated to English |
| **Slower and more expensive** | The same meaning needs **more tokens**, and APIs charge per token; more tokens also means more latency | Median token length for the same text: English 7, Hindi 32, Burmese 72 |

### Domain-specific models

General models do poorly on domains that are rare on the internet: drug discovery, cancer screening, proteins. Models trained on **curated domain data** can beat them there.

| Model | Domain |
|---|---|
| AlphaFold (DeepMind) | Protein structure |
| BioNeMo (NVIDIA) | Biomolecular data, drug discovery |
| Med-PaLM 2 (Google) | Medical questions |

**Tip:** if you don't know a model's training data, run it on **benchmarks** for different domains to see where it is strong.

---

## 2. Modeling: the transformer

### Why transformers replaced seq2seq

![Seq2seq vs transformer attention](diagrams/ch2-seq2seq-vs-attention.png)

| | Seq2seq with RNNs (2014) | Transformer (2017, "Attention Is All You Need") |
|---|---|---|
| What the decoder sees | Only the **final hidden state** (like answering from a book's summary) | **Every input token**, weighted by **attention** |
| Input processing | Sequential, one token at a time (slow) | **Parallel** |
| Output generation | Sequential | Still **sequential** (one token at a time) |
| Training issue | **Vanishing or exploding gradients** over long sequences | Residual connections and normalization keep training stable |

> Attention was first used *with* RNNs (2014). The transformer's novelty was **dropping the RNN** and using attention alone.

### Inference has two steps

| Step | What happens | Speed |
|---|---|---|
| **Prefill** | All input (prompt) tokens are processed **in parallel**. Their key (K) and value (V) vectors are computed and stored in the **KV cache** | Fast |
| **Decode** | Output tokens are generated **one at a time**. Each new token's query attends to all cached keys and values | Slow (sequential) |

### Inside the transformer

![Decoder-only transformer](diagrams/ch2-transformer.png)

**Attention, step by step.** For an input `x` (token embeddings):

| Vector | Formula | Intuition |
|---|---|---|
| Query **Q** | `x · W_Q` | What this token is looking for |
| Key **K** | `x · W_K` | What each token offers |
| Value **V** | `x · W_V` | The content that gets passed on |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$$

1. `Q · Kᵀ` → how much each token should attend to each other token
2. Divide by `√d` → keeps numbers stable (no exploding values in the softmax)
3. **Mask** (decoder only) → a token cannot see future tokens, or it would be cheating
4. **Softmax** → turn scores into weights that sum to 1
5. Multiply by **V** → weighted mix of the token contents

**Multi-head attention:** run several attention heads in parallel, each learning a different pattern (grammar, coreference, topic, and so on). **Concatenate** the heads, then multiply by an **output projection matrix W_O** to combine them.
Example, **Llama 2-7B:** model dimension 4,096 split into **32 heads × 128** dimensions each.

**The modules of a transformer:**

| Module | Role | Shape |
|---|---|---|
| **Embedding** | Token ID → dense vector | `vocab_size × d_model` |
| **Positional information** | Attention ignores order, so position must be added | Learned table (`max_positions × d_model`) or rotary (RoPE, used by Llama, no extra parameters) |
| **Attention** | Tokens look at each other | W_Q, W_K, W_V, W_O: each `d_model × d_model` |
| **MLP (feed-forward)** | Linear → non-linear activation → linear; adds expressive power | `d_model × d_ff`, then `d_ff × d_model` |
| **Normalization and residuals** | RMSNorm before each sub-block; skip connections help gradients flow | Few parameters |
| **Output layer (unembedding)** | Vector → **logits** over the vocabulary → softmax → next-token probabilities | `d_model × vocab_size` |

One **transformer block** = attention + MLP (with norms and residuals). Stack **N** blocks (the original paper used N = 6; Llama 2-7B uses 32).

| Model | Blocks | d_model | d_ff | Vocab | Context |
|---|---|---|---|---|---|
| Llama 2-7B | 32 | 4,096 | 11,008 | 32K | 4K |
| Llama 2-13B | 40 | 5,120 | 13,824 | 32K | 4K |
| Llama 2-70B | 80 | 8,192 | 22,016 | 32K | 4K |

**Context length** = how many tokens the model can take at once. With rotary position encoding it adds **no parameters**, but a longer context needs **more memory and compute**: the KV cache grows, and attention cost grows **quadratically** with sequence length.

### Other architectures

| Architecture | Idea | Why it matters |
|---|---|---|
| **State space models (Mamba)** | Recurrent-style state instead of full attention | Inference compute scales **linearly** with sequence length, vs. quadratically for transformers |
| **RWKV** | RNN that can be trained in parallel | No fixed context limit in principle |
| **Jamba** | Hybrid of transformer and Mamba layers, plus MoE | Long context, more efficient |
| **Mixture of Experts (MoE)** | Each layer has several "expert" MLPs; a **router** sends **each token** to the top few experts | Only part of the model runs per token, so it is cheaper and faster |

**MoE example, Mixtral 8x7B:** 46.7B parameters in total, but each token uses only **12.9B active** parameters (2 of 8 experts). It runs at the speed and cost of a ~13B model.

---

## 3. Model size

Three numbers describe a model's scale:

| Number | Tells you | Example |
|---|---|---|
| **Parameters** | Learning capacity | Llama 2-7B: 7 billion |
| **Training tokens** | How much it learned. Training tokens = dataset tokens × epochs | 1B-token dataset × 2 epochs = 2B training tokens |
| **FLOPs** | Training cost (compute) | GPT-3-175B: 3.14 × 10²³ FLOPs |

> **FLOPs vs FLOP/s:** FLOPs = *number* of floating-point operations (a total). FLOP/s = operations *per second* (a hardware speed).

### Memory needed to run a model

```
memory for weights = parameters × bytes per parameter
7B × 2 bytes (FP16/BF16) = 14 GB   (before the KV cache and activations)
```

- **Sparse models** have many zero-valued parameters, so they are cheaper to store and compute. A 7B model that is 90% sparse has only 700M non-zero parameters.
- To cut memory, use **quantization** (fewer bytes per parameter, for example 8-bit or 4-bit).

### Cost of training GPT-3 (book's worked example)

| Item | Value |
|---|---|
| Compute needed | 3.14 × 10²³ FLOPs |
| Hardware | 256 H100 GPUs |
| Assumed H100 speed | 60 TFLOP/s → **5.2 × 10¹⁸ FLOPs per day** per GPU |
| Time at 100% utilization | 3.14 × 10²³ ÷ (256 × 5.2 × 10¹⁸) ≈ **236 days** |
| Cost at 70% utilization, $2/hour per H100 | $2 × 256 × 24 h × 236 days ÷ 0.7 ≈ **$4.1 million** |

**Utilization:** GPUs never run at 100% of peak, so real time and cost are higher than the theoretical numbers.

### Scaling laws (Chinchilla)

For a fixed **compute budget**, what model size and how much data give the best model?

> **Chinchilla rule:** training tokens ≈ **20 × parameters**. A 3B model should see about 60B tokens.

- For each compute budget, loss vs. model size is **U-shaped**. Too small a model can't use the compute; too big a model gets too few tokens. The best point moves to bigger models as compute grows.
- **In practice** teams often train **smaller models on more tokens** than Chinchilla suggests, because smaller models are cheaper and faster to serve. Users hate latency.

### Parameters vs hyperparameters

| Parameters | Hyperparameters |
|---|---|
| **Learned** during training (weights) | **Chosen** by you; control *how* the model learns |
| Billions of them | Number of layers, model dimension, vocabulary size, batch size, learning rate, epochs |

**Scaling extrapolation (hyperparameter transfer):** you can't afford to try every hyperparameter combination on a giant model. So you study how the best settings change on small models and **extrapolate** to the big one. It is hard because large models show **emergent abilities** that small models don't, and the number of combinations explodes.

### Scaling bottlenecks

| Bottleneck | Detail |
|---|---|
| **Training data** | Models are consuming the internet faster than people write it. **AI-generated data** is not a clean fix: training repeatedly on model output can make models **forget patterns** from the original data (**model collapse**) |
| **Electricity** | Data centers use an estimated 1–2% of global electricity; projections reach 4–20% by 2030. Power and data-center capacity limit growth |

---

## 4. Post-training

A pre-trained model only **completes text**. Ask it *"How to make pizza"* and it may continue with *"for a family of six?"* instead of answering. Its training data was also unfiltered and full of bias. Post-training fixes both.

![Post-training pipeline](diagrams/ch2-post-training.png)

| Stage | Data | Goal |
|---|---|---|
| **Pre-training** | Huge, low-quality internet text (self-supervised) | Learn language and knowledge; optimized for **completion** |
| **Supervised finetuning (SFT)** | **Demonstration data**: high-quality (prompt, response) pairs | Learn to **follow instructions** and hold a conversation |
| **Preference finetuning** (RLHF, DPO and others) | **Comparison data**: (prompt, winning response, losing response) | Align with **human preferences**: helpful, harmless, honest |

### Supervised finetuning (SFT)

- Demonstration data is written by trained labelers. InstructGPT used about **13,000** (prompt, response) pairs, and most labelers had college degrees. That makes it expensive.
- Cheaper option: use **heuristics** to find dialogue-like text on the internet (DeepMind did this for Gopher).

### Preference finetuning with RLHF

**Step A: train a reward model.** The model gives each (prompt, response) a score.

- **Why comparisons, not 1–10 scores?** People are inconsistent at absolute scores (one labeler gives 6/10, another 8/10), but much more consistent at choosing **which of two is better**.
- Loss for one example (prompt `x`, winner `y_w`, loser `y_l`):

$$\mathcal{L} = -\log \sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)$$

  If the winner scores well above the loser, σ(·) → 1 and log → 0, so the loss is small. If the loser scores higher, the loss is large. Train θ to **minimize the expected loss** over all comparisons.

**Step B: optimize the SFT model with RL.** Give the SFT model new prompts → the reward model scores its answers → update the model to **maximize reward**, using **PPO** (Proximal Policy Optimization).

| Alternative | How it works |
|---|---|
| **DPO** (Direct Preference Optimization) | Learns from comparison data directly, with **no reward model and no RL**. Simpler; Llama 3 used DPO, Llama 2 used RLHF |
| **Best-of-N** | Skip RL. Generate N answers and let the reward model **pick the best** (a test-time compute strategy, see §6) |

Why not train with the reward model from scratch? Pre-training followed by finetuning gives much better results than either step alone.

---

## 5. Sampling

The model outputs **logits** (one score per vocabulary token) → softmax → **probabilities**. **Sampling** is how it picks the next token from those probabilities.

![Sampling pipeline](diagrams/ch2-sampling.png)

| Strategy | How | Effect |
|---|---|---|
| **Greedy** | Always take the most likely token | Consistent but boring, and can get repetitive |
| **Sampling** | Draw a token according to its probability | "fox" most of the time, "dog" sometimes: more diversity |
| **Temperature T** | `softmax(logits / T)` | **Low T** → sharper and more predictable (T → 0 is greedy). **High T** → flatter and more creative, but less coherent |
| **Top-k** | Keep only the k highest logits, softmax over those (k ≈ 50–500) | Cuts junk tokens; also **saves compute** since softmax runs over k tokens instead of the whole vocabulary |
| **Top-p (nucleus)** | Keep the smallest set of tokens whose probabilities add up to p (p ≈ 0.9–0.95) | Adapts to context: few tokens when the model is confident, many when it isn't |
| **Stopping condition** | Max tokens, stop words, or the **EOS** token | Controls length, latency and cost |

### Logprobs

Providers often return **log probabilities** instead of probabilities. Multiplying many small probabilities underflows to 0 on a computer, while their logs (for example log₁₀ 0.01 = −2) stay usable. Logprobs help with classification, evaluation and debugging. Many providers **hide or limit** them: full distributions make it easier for others to copy the model.

---

## 6. Test-time compute

Generate **multiple outputs** for a query and pick the best one. You spend more compute at inference time to get better answers.

| Method | How it picks |
|---|---|
| **Best-of-N** | Generate N, pick the one with the highest reward or **verifier** score |
| **Highest average logprob** | Pick the output the model itself is most confident in. Use the **average** so long answers aren't penalized |
| **Beam search** | Keep the top few partial sequences at each step and expand only those |
| **Self-consistency** | Pick the **most common** answer. If 300 of 400 runs give the same math answer, take it |

- Raise the temperature to get more **diverse** candidates.
- **OpenAI** found that performance rose with the number of sampled outputs up to about **400**, then fell. The more outputs you sample, the more likely one is an **adversarial output that fools the verifier**.
- A verifier gave a boost comparable to a **~30× larger model**.
- **DeepMind** found that scaling test-time compute can be more efficient than scaling model parameters.
- Cost: more API calls → **higher cost and latency**.

---

## 7. Structured outputs

Needed when another program reads the output:

| Use case | Example |
|---|---|
| **Semantic parsing** | Text-to-SQL: a broken query can't fetch data. Also text-to-regex |
| **Agentic workflows** | Tools need inputs in an exact format, such as JSON arguments |
| **Classification** | Output must be one of a fixed set of labels |

| Method | How it works | Trade-off |
|---|---|---|
| **Prompting** | Ask for the format, give examples. Optionally have a second model (**AI as a judge**) validate it | Easy, not guaranteed; a validator adds latency and cost |
| **Post-processing** | **Scripts** fix common mistakes, such as a missing closing bracket | Cheap and effective. LinkedIn's defensive YAML parser raised valid outputs from 90% to 99.99% |
| **Constrained sampling** | At each step, **filter logits** so only tokens allowed by a grammar (for example JSON) can be picked | Guaranteed format; needs access to logits and a grammar per format |
| **Finetuning** | Train on examples in the target format; or add a **classifier head** for fixed classes (**feature-based transfer**) | Most reliable; costs training effort |

Tools: OpenAI's JSON mode and structured outputs, Outlines, Guidance, Instructor, llama.cpp grammars.

---

## 8. The probabilistic nature of AI

Because outputs are **sampled**, the same model can behave unpredictably. That gives two problems.

### Inconsistency

| Type | Example |
|---|---|
| Same input, different outputs | Ask twice, get two different answers |
| Slightly different input, very different outputs | Capitalizing one letter changes the answer |

**Fixes:** cache answers, fix the sampling settings (temperature, top-p, top-k) and the **seed**, write detailed prompts, and add **memory or context**, such as retrieving the needed facts with RAG. Even then, 100% consistency isn't guaranteed, because hardware can cause small differences.

### Hallucination

The model states things that are not grounded in fact. Two hypotheses for why:

| Hypothesis | Idea | Mitigation |
|---|---|---|
| **Self-delusion** (DeepMind, 2021) | The model **can't tell the data it was given from the data it generated**. A slightly wrong early token becomes "fact" and later tokens build on it. This is a **snowballing** hallucination. *Example:* the model mistakes a shampoo bottle for milk, then describes milk ingredients | **RL** that separates user prompts (observations) from model tokens (actions); training data with **factual and counterfactual** signals |
| **Knowledge mismatch** (John Schulman, OpenAI) | During **SFT**, the model imitates labelers' answers that use knowledge **the model doesn't have**. It learns to produce confident answers anyway, i.e. to make things up | **Verification:** ask the model to cite or retrieve sources. **Better reward functions** that punish making things up |

- The InstructGPT paper found that **RLHF made hallucination worse than SFT alone**. Labelers still preferred the RLHF model overall: more helpful, less toxic.
- **Prompt tricks:** "Answer as truthfully as possible; if unsure, say 'I don't know'". Asking for **shorter** answers gives fewer chances to make things up.
- The real defense is a good **evaluation pipeline** that detects failures. That is the topic of **Chapter 3**.

---

## Corrections to the video

| Video said | Correct version |
|---|---|
| Common Crawl has low representation of "Telugu or **Vietnamese**" | Telugu, yes (also Punjabi, Swahili, Urdu and others). Vietnamese appears in the book as a **translation** example (its pronouns lose meaning in English) |
| Prefill processes "the KV from the **encoder**" | GPT-style LLMs are **decoder-only**, with no encoder. Prefill computes K and V for the **prompt tokens** and stores them in the **KV cache** |
| MLP activation is "ReLU or **GLU**" | Common activations are **ReLU and GELU**. Llama uses **SwiGLU** (a gated variant), so "GLU-style" is fine for Llama |
| Parameter count doesn't depend on context length | True with **rotary** position encoding. With a **learned** positional embedding table, a longer max context adds `positions × d_model` parameters |
| MoE router picks an "**adapter**" depending on the **task** | They are **experts** (MLP blocks). The router chooses **per token, per layer**, not per task |
| Model too big (14 GB) → "that's why **sparse models / MoE**" | MoE reduces **compute per token**, not memory: all experts must still be loaded. **Quantization** reduces memory |
| Loss vs. parameters goes down then up "because of **overfitting**" | In Chinchilla's curves the U-shape is for a **fixed compute budget**: too small a model can't use the compute, too large a model gets too few tokens |
| Electricity is needed "to run inference" | Both **training and inference** consume power |
| Knowledge-mismatch hallucination comes from **preference finetuning** | Schulman's argument is about **SFT**, where the model imitates labelers who know more than it does |
| Test-time compute declines because of "**adversaries / adversarial attack**" | With many samples, it's more likely that some output **fools the verifier** |
| Post-processing = **manually** checking brackets | It means **automated scripts** that fix common format errors |
| Each H100 "delivers 5.2 × 10¹⁸ FLOPs a day" | That figure is the book's **assumption** (60 TFLOP/s sustained), used for the example |

**Added from the book:** English share of Common Crawl, token counts per language (Hindi 32, Burmese 72), domain-specific model examples, the Llama dimension table, Mixtral's active parameters, FLOPs vs FLOP/s, the reward-model loss intuition, DPO and best-of-N, verifier results, LinkedIn's post-processing numbers, and hallucination mitigations.

---

## Quick revision

| Term | One-line meaning |
|---|---|
| C4 | Cleaned version of Common Crawl |
| Low-resource language | A language with little training data → worse, slower and costlier results |
| Attention | Weighted look at all tokens: softmax(QKᵀ/√d)V |
| Prefill / decode | Parallel prompt processing / one-by-one generation |
| KV cache | Stored keys and values of earlier tokens, so they aren't recomputed |
| MoE | Router sends each token to a few experts; fewer active parameters |
| Chinchilla | ~20 training tokens per parameter for compute-optimal training |
| SFT | Finetune on (prompt, response) demonstrations |
| RLHF | Reward model from comparisons + RL (PPO) to maximize reward |
| DPO | Preference finetuning without a reward model |
| Temperature | Low = predictable, high = creative |
| Top-k / top-p | Keep the k best tokens / the tokens covering probability p |
| Test-time compute | Generate many outputs, pick the best |
| Self-consistency | Pick the most common answer |
| Constrained sampling | Mask invalid tokens so output follows a format |
| Hallucination | Confident output not grounded in fact |
