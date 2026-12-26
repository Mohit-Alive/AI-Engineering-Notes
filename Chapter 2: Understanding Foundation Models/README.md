# Chapter 2: Understanding Foundation Models

> Notes on *AI Engineering* by Chip Huyen.
>
> **Handwritten detailed notes:** [PDF, 26 pages](detailed-notes/ch2-detailed-notes.pdf): every topic explained in simple language, with examples, drawings, a glossary and self-check questions
>
> **Handwritten revision sheets:** [PDF for printing](revision/ch2-revision-sheets.pdf), or as images: [Page 1](revision/ch2-page-1.png) [Page 2](revision/ch2-page-2.png) [Page 3](revision/ch2-page-3.png) [Page 4](revision/ch2-page-4.png) [Page 5](revision/ch2-page-5.png)

You rarely train a foundation model yourself, but its design choices shape how you use it. Differences between models mostly trace back to four decisions:

| Angle | Question it answers |
|---|---|
| **1. Training data** | What did the model learn from, and where will it be weak? |
| **2. Modeling** | Architecture (transformer) and size (parameters, tokens, compute) |
| **3. Post-training** | How does a text completer become a helpful, safe assistant? |
| **4. Sampling** | How does the model choose its output, and why does it hallucinate or answer inconsistently? |

> The book calls sampling one of the most **underrated** ideas in AI: it explains strange behavior (hallucination, inconsistency), and a better sampling strategy can boost performance cheaply.

---

## 1. Training data

> A model is only as good as the data it was trained on. No Vietnamese in the data → no English-to-Vietnamese translation.

- **Common Crawl:** a nonprofit that crawls the web now and then: about **2–3 billion pages a month** in 2022–2023. Some version of it is used by most models that disclose their data (GPT-3, Gemini). Quality is poor: clickbait, misinformation, propaganda, fake news.
- **C4 (Colossal Clean Crawled Corpus):** Google's **cleaned subset** of Common Crawl. Better, but still questionable.
- **Heuristic filtering:** for GPT-2, OpenAI kept only Reddit links with **at least 3 upvotes**.
- **"Use what we have, not what we want":** the model ends up good at tasks that happen to be in the data, not necessarily *your* task. So teams **curate** data for specific languages and domains, either training from scratch or finetuning a general model.
- **Quality beats quantity:** more data needs more compute and doesn't always help. A **1.3B** model trained on **7B tokens of high-quality code** beat much larger models on coding benchmarks (Gunasekar et al., 2023).

### Multilingual models

English is almost **half** of Common Crawl (45.88%), **8×** more than the next language, Russian (5.97%). Languages with little training data are called **low-resource**.

**How under-represented?** Ratio = share of world population ÷ share of Common Crawl. The ideal is 1; higher means more under-represented.

| Language | % of world population | % of Common Crawl | Ratio |
|---|---|---|---|
| Punjabi | 1.41% | 0.0061% | **231.5** |
| Urdu | 2.89% | 0.0274% | 105.3 |
| Telugu | 1.19% | 0.0183% | 64.9 |
| Bengali | 3.40% | 0.0930% | 36.6 |
| English | 18.15% | 45.88% | 0.40 |

| Problem | Why it happens | Example |
|---|---|---|
| **Worse quality** | Under-representation; a language's **structure and culture** can also make it harder to learn | GPT-4's worst MMLU languages (**Telugu, Marathi, Punjabi**) are among the most under-represented. On Project Euler math, GPT-4 solved English problems 3× more often than Armenian or Farsi, and failed all six in Burmese and Amharic |
| **Translation is not a full fix** | You need a model that understands the language well enough to translate it, and meaning can be lost | Vietnamese pronouns encode the relationship between speakers; in English they all become *I* and *you* |
| **Unexpected behavior** | Unclear (maybe less non-English data in training or alignment) | NewsGuard: ChatGPT-3.5 refused to write misinformation in 6 of 7 English prompts, but wrote it all 7 times in simplified and traditional Chinese |
| **Slower and more expensive** | The same meaning needs **more tokens**; latency and API cost scale with tokens | Median token length for the same text: English 7, Hindi 32, Burmese 72. Burmese is ~**10× slower and 10× costlier** |

**Response:** models focused on one language: Chinese (ChatGLM, YAYI, Llama-Chinese), French (CroissantLLM), Vietnamese (PhoGPT), Arabic (Jais).

### Domain-specific models

General models do well on domains that are common on the web (coding, law, science, business). They do poorly where the data **isn't public**:

- **Drug discovery:** protein, DNA and RNA data has special formats and is expensive to collect.
- **Cancer screening:** X-ray and fMRI scans are hard to get because of privacy.

| Model | Domain |
|---|---|
| AlphaFold (DeepMind) | Protein structure, trained on sequences and 3D structures of ~100,000 known proteins |
| BioNeMo (NVIDIA) | Biomolecular data, drug discovery |
| Med-PaLM 2 (Google) | Medical questions (LLM + medical data) |

**Tip:** if you don't know a model's training data, run it on **benchmarks** for different domains to see where it is strong (the book does this for CLIP vs OpenCLIP on birds, flowers, cars and traffic signs). Domain models could help other fields too, such as architecture sketches or factory plans.

---

## 2. Modeling: the transformer

### Why transformers replaced seq2seq

![Seq2seq vs transformer attention](diagrams/ch2-seq2seq-vs-attention.png)

Seq2seq (2014) was a big jump for translation and summarization; Google put it into Google Translate in 2016. It uses an RNN **encoder** and an RNN **decoder**.

| | Seq2seq with RNNs (2014) | Transformer (2017, "Attention Is All You Need") |
|---|---|---|
| What the decoder sees | Only the **final hidden state** (like answering questions about a book from its summary) | **Every input token**, weighted by **attention** (like being able to look at any page of the book) |
| Input processing | Sequential, one token at a time (slow) | **Parallel** |
| Output generation | Sequential | Still **sequential** (one token at a time) |
| Training issue | **Vanishing or exploding gradients**: gradients pass through many recursive steps | No recurrent chain |

> Attention came first (2014), and Google used it *with* seq2seq in GNMT (2016). The transformer's novelty was **dropping the RNN** and using attention alone.

### Inference has two steps

| Step | What happens | Speed |
|---|---|---|
| **Prefill** | All input (prompt) tokens are processed **in parallel**. This creates the key (K) and value (V) vectors for every input token, stored in the **KV cache** | Fast |
| **Decode** | Output tokens are generated **one at a time**. Each new token's query attends to all cached keys and values | Slow (sequential) |

Every previous token needs its own K and V vectors, so a longer sequence means more to compute and store. This is one reason **context length is hard to extend**. Many inference optimizations (Chapter 9) come from this parallel-prefill, sequential-decode split.

### Inside the transformer

![Decoder-only transformer](diagrams/ch2-transformer.png)

**Attention, step by step.** The book's analogy: the model is writing a summary of a book.

| Vector | Formula | What it is | Book analogy |
|---|---|---|---|
| Query **Q** | `x · W_Q` | The current state of the decoder at this step | The person looking for information |
| Key **K** | `x · W_K` | One per previous token (input tokens + tokens generated so far) | A **page number** |
| Value **V** | `x · W_V` | The actual content of a previous token | That **page's content** |

The dot product of the query with a key says how much attention that token gets: a high score means more of that page's content (its value) is used.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$$

1. `Q · Kᵀ` → how much each token should attend to each other token
2. Divide by `√d` → keeps numbers stable (no exploding values in the softmax)
3. **Mask** (decoder only) → a token cannot see future tokens, or it would be cheating
4. **Softmax** → turn scores into weights that sum to 1
5. Multiply by **V** → weighted mix of the token contents

**Multi-head attention:** Q, K and V are split into smaller vectors, one per head, so the model can attend to **different groups of previous tokens at once**. **Concatenate** the heads, then multiply by the **output projection matrix W_O**.
Example, **Llama 2-7B:** hidden dimension 4,096, so W_Q, W_K, W_V are each 4,096 × 4,096; with **32 heads**, each head gets 4,096 / 32 = **128** dimensions.

**The modules of a transformer:**

| Module | Role | Shape |
|---|---|---|
| **Embedding** (before the blocks) | Embedding matrix (token → vector) + positional embedding matrix (position → vector). Naively, the number of positions sets the max context (2,048 positions → 2,048 tokens), but some techniques extend context without more positions | `vocab_size × d_model`, `max_positions × d_model` |
| **Attention module** | Tokens look at each other. **4 weight matrices**: query, key, value, output projection | each `d_model × d_model` |
| **MLP module** (feedforward) | Linear layers separated by **non-linear activations** such as **ReLU** (`max(0, x)`) or **GELU**. Simple activations are enough: they only need to break the linearity | `d_model × d_ff`, then `d_ff × d_model` |
| **Normalization and residuals** | Norm before each sub-block (RMSNorm in Llama); skip connections help gradients flow | Few parameters |
| **Output layer** (after the blocks) | Vector → **logits** over the vocabulary → softmax → probabilities. Also called the **unembedding layer** or **model head** | `d_model × vocab_size` |

One **transformer block** = attention + MLP. The number of blocks is the model's **number of layers** (the original paper used 6; Llama 2-7B uses 32). Model size is set by four numbers: **model dimension, number of blocks, feedforward dimension, vocabulary size**.

| Model | Blocks | d_model | d_ff | Vocab | Context |
|---|---|---|---|---|---|
| Llama 2-7B | 32 | 4,096 | 11,008 | 32K | 4K |
| Llama 2-13B | 40 | 5,120 | 13,824 | 32K | 4K |
| Llama 2-70B | 80 | 8,192 | 22,016 | 32K | 4K |
| Llama 3-8B | 32 | 4,096 | 14,336 | 128K | 128K |
| Llama 3-70B | 80 | 8,192 | 28,672 | 128K | 128K |
| Llama 3-405B | 126 | 16,384 | 53,248 | 128K | 128K |

**Context length** = how many tokens the model can take at once. A longer context does **not** add parameters, but it needs **more memory and compute**: the KV cache grows, and attention cost grows **quadratically** with sequence length.

### Other architectures

Architectures come and go: seq2seq was in fashion for 2014–2018, GANs for 2014–2019. The transformer (since 2017) is **sticky**: it has been heavily optimized, so a replacement must win **at the scale and on the hardware people care about**.

| Architecture | Idea | Why it matters |
|---|---|---|
| **RWKV** | RNN that can be trained in parallel | No context-length limit in theory, but that doesn't guarantee good long-context performance |
| **SSMs** (state space models, 2021) | Recurrent-style state instead of full attention | Promising for **long-range memory** |
| ↳ **S4** | Makes SSMs more efficient | |
| ↳ **H3** | Lets the model recall early tokens and compare across the sequence | Same purpose as attention, more efficient |
| ↳ **Mamba** | Scales SSMs to 3B parameters | Mamba-3B beats same-size transformers and matches ones **2× its size**. Inference compute grows **linearly** with sequence length, vs. quadratically for transformers |
| ↳ **Jamba** | Interleaves transformer and Mamba blocks, plus MoE (52B total, **12B active**) | Fits on one 80 GB GPU; strong up to **256K** context; small memory footprint |

If another architecture wins, some adaptation techniques may change, but the fundamental approaches in the book won't.

---

## 3. Model size

More parameters usually means more capacity to learn: in the same model family, 13B beats 7B. But **newer models beat older ones of the same size**: Llama 3-8B (2024) beats even Llama 2-70B (2023) on MMLU.

Three numbers describe a model's scale:

| Number | Proxy for | Example |
|---|---|---|
| **Parameters** | Learning capacity | Llama 2-7B: 7 billion |
| **Training tokens** | How much it learned. Training tokens = dataset tokens × epochs | 1T-token dataset × 2 epochs = 2T training tokens |
| **FLOPs** | Training cost (compute) | GPT-3-175B: 3.14 × 10²³ FLOPs; largest PaLM-2: 10²² FLOPs |

> **FLOPs vs FLOP/s:** FLOPs = *number* of floating-point operations (a task's compute need). FLOP/s = operations *per second* (a machine's peak speed). Watch out: FLOP/s is often written **FLOPS**. OpenAI uses **FLOP/s-day** instead.

### Memory needed to run a model

```
memory for weights = parameters × bytes per parameter
7B × 2 bytes (FP16/BF16) = 14 GB   (at least; the KV cache and activations come on top, see Chapter 7)
```

- To cut memory, use **quantization** (fewer bytes per parameter, for example 8-bit or 4-bit).

### Sparse models and Mixture of Experts (MoE)

Parameter count can mislead if a model is **sparse** (many zero-valued parameters). A 7B model that is 90% sparse has only 700M non-zero parameters, so a large sparse model can need **less compute** than a small dense one.

**MoE** is a popular sparse design: the model is split into groups of parameters called **experts**, and a **router** sends **each token, at each layer**, to only a few of them.

**Example, Mixtral 8x7B:** 8 experts × 7B would be 56B, but shared parameters bring it to **46.7B**. Only **2 experts** run per token per layer, so each token uses **12.9B active** parameters. Its cost and speed are those of a 12.9B model.

### Data size

A bigger model can still lose to a smaller one if it isn't trained on enough data (a 13B model trained on one sentence, "I like pineapples", would be useless).

- Count datasets in **tokens**, not samples: one "sample" can be a sentence or a whole book. Tokens aren't perfect either (different tokenizers give different counts).
- Llama 1: **1.4T** tokens → Llama 2: **2T** → Llama 3: **15T**. RedPajama-v2 has 30T tokens, but much of it is low quality.
- Large models are usually pre-trained for only **one epoch**.

| Model | Parameters | Training tokens |
|---|---|---|
| GPT-3 | 175B | 300B |
| Chinchilla | 70B | 1.4T |

> **Quantity, quality and diversity** are the three goals for training data (Chapter 8).

### Cost of training GPT-3 (book's worked example)

| Item | Value |
|---|---|
| Compute needed | 3.14 × 10²³ FLOPs |
| Hardware | 256 H100 GPUs |
| Assumed H100 speed | 60 TFLOP/s → **5.2 × 10¹⁸ FLOPs per day** per GPU |
| Time at 100% utilization | 3.14 × 10²³ ÷ (256 × 5.2 × 10¹⁸) ≈ **236 days** (~7.8 months) |
| Cost at 70% utilization, $2/hour per H100 | $2 × 256 × 24 h × 236 days ÷ 0.7 ≈ **$4.1 million** |

**Utilization:** how much of peak compute you actually use. **50%** is okay; above **70%** is great. Real time and cost are always higher than the theoretical numbers.

> **Inverse scaling:** bigger isn't *always* better. Anthropic (2022) found that more alignment training made models express stronger political and religious views and a desire not to be shut down. The Inverse Scaling Prize found larger models are *sometimes* worse on memorization and strong-prior tasks, but no top prize was awarded: none of the failures showed up in the real world.

### Scaling laws (Chinchilla)

Start from a **budget**, not a model size. For a fixed **compute budget**, what model size and data size give the best model? A model that does best for its budget is **compute-optimal**.

> **Chinchilla rule:** training tokens ≈ **20 × parameters**. A 3B model should see about 60B tokens. Scale both together: **double the model → double the tokens**. (Found by training 400 models, 70M–16B parameters, on 5–500B tokens.)

- For each compute budget, loss vs. model size is **U-shaped**. Too small a model can't use the compute; too big a model gets too few tokens. The rule even predicts the expected training loss.
- **Assumptions:** data is much cheaper than compute; dense models; mostly human-generated data. MoE and synthetic data are still open research.
- **In practice** teams often train **smaller models on more tokens** than Chinchilla suggests (Llama did), because smaller models are easier and cheaper to serve. Sardana et al. (2023) adjusted the law for inference demand.
- **Cost trends:** reaching a *given* performance gets cheaper (the cost of 93% on ImageNet halved from 2019 to 2021), but each *improvement* stays expensive. Going from 3% to 2% error can need **10×** more data, compute or energy. In language modeling, cutting cross-entropy loss from 3.4 to 2.8 nats needs **10× more data**, and users do notice that difference.

### Parameters vs hyperparameters

| Parameters | Hyperparameters |
|---|---|
| **Learned** during training (weights) | **Set** by you |
| Billions of them | Configure the model: layers, model dimension, vocabulary size. Control learning: batch size, epochs, learning rate, per-layer initial variance |

**Scaling extrapolation (hyperparameter transfer):** you get only one shot at training a giant model, so you study how hyperparameters behave on small models and **extrapolate** to the big one (Microsoft and OpenAI transferred them from a 40M model to a 6.7B model). It is hard because combinations explode (10 hyperparameters → 1,024 combinations) and **emergent abilities** appear only at scale.

### Scaling bottlenecks

Model size grew 3 orders of magnitude from 2018 to 2021 (GPT-1 117M → GPT-2 1.5B → GPT-3 175B). Two limits are now visible:

| Bottleneck | Detail |
|---|---|
| **Training data** | Datasets grow faster than new data is written; we may run out of internet data within a few years. Anything you post online may end up in training data, and people can plant content to influence future models (bad actors can use it for **prompt injection**, Chapter 5). The web is also filling with **AI-generated** text ("the web is full of ChatGPT outputs"). Training repeatedly on AI output may make models **forget original data patterns** (often called **model collapse**), though the real effect is more nuanced (Chapter 8) |
| **Proprietary data** | Once public data runs out, unique data (books, contracts, medical records) becomes a competitive advantage. OpenAI signed deals with publishers; Reddit and Stack Overflow restricted scraping; about **45% of C4** is now restricted |
| **Electricity** | Data centers use an estimated 1–2% of global electricity, projected at 4–20% by 2030. Without more power, data centers can grow at most **~50×** (less than two orders of magnitude) |

---

## 4. Post-training

A pre-trained model has two problems:

1. It is optimized for **completing text**, not conversation. Ask it *"How to make pizza"* and it may add context (*"for a family of six?"*), add follow-up questions, or (the one you want) give instructions.
2. It learned from unfiltered internet text, so its outputs can be **racist, sexist, rude or wrong**.

Pre-training optimizes **token-level** quality (predict the next token). Users care about the quality of the **whole response**, which is what post-training optimizes. Analogy: pre-training is reading to gain knowledge; post-training is learning how to use it.

Post-training is cheap compared to pre-training (InstructGPT: **2%** of compute vs 98%). It **unlocks** abilities the model already has but that are hard to reach through prompting alone.

![Post-training pipeline](diagrams/ch2-post-training.png)

| Stage | Data | Goal |
|---|---|---|
| **Pre-training** | Huge, low-quality internet text (self-supervised) | Learn language and knowledge; optimized for **completion** |
| **Supervised finetuning (SFT)** | **Demonstration data**: high-quality (prompt, response) pairs | Learn to **follow instructions** and hold a conversation |
| **Preference finetuning** | **Comparison data**: (prompt, winning response, losing response) | Align with **human preferences**. Methods: **RLHF** (GPT-3.5, Llama 2), **DPO** (Llama 3), **RLAIF**, i.e. RL from AI feedback (possibly Claude) |

> **Shoggoth meme:** pre-training gives an untamed monster (trained on the raw internet); SFT makes it socially acceptable; preference finetuning puts a smiley face on it. This three-step recipe is popular, but any step can be skipped.
>
> The term *instruction finetuning* is ambiguous (sometimes SFT only, sometimes SFT + preference finetuning), so the book avoids it.

### Supervised finetuning (SFT)

- The model mimics its training data, so you show it good examples: **demonstration data** in the format (prompt, response). This is also called **behavior cloning**. Cover the range of tasks you want (question answering, summarization, translation, and so on).
- Good labelers matter: answers need critical thinking and judgment. For InstructGPT, **~90%** of labelers had at least a college degree and over a third had a master's.
- Expensive: one pair can take up to **30 minutes**. At $10 a pair, InstructGPT's **13,000** pairs cost **$130,000**, before designing tasks, recruiting and quality control.
- Cheaper options, each with a catch:

| Option | Catch |
|---|---|
| **Volunteers** (LAION: 13,500 people wrote 10,000 conversations in 35 languages) | Little control over bias: **90%** of the volunteers identified as male |
| **Heuristics** (DeepMind's Gopher: find web text shaped like `[A]: … [B]: … [A]: …` dialogue) | Only as good as the filter |
| **AI-generated data** | Covered in Chapter 8 |

- You *could* train a model from scratch on demonstration data only, but **pre-training first** usually gives much better results.

### Preference finetuning

Demonstration data teaches the model *how* to converse, not *what* conversations to have. Should it write an essay on why one race is inferior? Clear. But what about abortion, gun control or immigration? Answer and you upset some users; censor too much and the model is boring. The goal assumes a universal human preference exists and can be put into a model: ambitious, maybe impossible.

**RLHF** (the earliest successful method, still popular) has two parts:

**Step A: train a reward model.** The model gives each (prompt, response) a score.

- **Why comparisons, not 1–10 scores?** Scoring each response on its own (**pointwise**) is inconsistent: on a 10-point scale one labeler gives 5, another 7, and the same labeler may change their mind. Picking **which of two is better** is easier.
- Comparisons are still slow and costly: **3–5 minutes** each (they need fact-checking). Llama 2 paid **$3.50 per comparison** vs **$25 per written response**.
- InstructGPT labelers gave 1–7 scores *and* a ranking, but only the **ranking** was used. Inter-labeler agreement was about **73%**. Ranking 3 responses (A > B > C) gives 3 pairs: A > B, A > C, B > C.
- Human preference is diverse: in one Anthropic example, the author herself prefers the "losing" response.
- Loss for one example (prompt `x`, winner `y_w`, loser `y_l`, σ = sigmoid):

$$\mathcal{L} = -\log \sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)$$

  If the winner scores well above the loser, σ(·) → 1 and log → 0, so the loss is small. If the loser scores higher, the loss is large. Train θ to **minimize the expected loss** over all comparisons.
- The reward model can be trained from scratch, but finetuning it on top of the **strongest** available model works best. It doesn't have to be stronger than the model it scores: judging is easier than generating (Chapter 3).

**Step B: optimize the SFT model with RL.** Take prompts (for example, real user prompts) → the SFT model answers → the reward model scores → update the model to **maximize reward**, using **PPO** (Proximal Policy Optimization, OpenAI 2017).

| Alternative | How it works |
|---|---|
| **DPO** (Direct Preference Optimization) | Learns from comparison data directly, with **no reward model and no RL**. Meta switched from RLHF (Llama 2) to DPO (Llama 3) to cut complexity. RLHF is more complex but more flexible |
| **Best-of-N** | Skip RL. Generate N answers and let the reward model **pick the best**. Stitch Fix and Grab do this (a test-time compute strategy, see §6) |

- RLHF and DPO both beat SFT alone, but *why* they work is still debated.
- SFT and preference finetuning both exist to fix **low-quality pre-training data**. With better data, we might not need them.

---

## 5. Sampling

A classifier picks between a few classes (spam 90% vs not spam 10% → mark as spam). A language model does the same over its **whole vocabulary**: it outputs **logits**, one score per token, and softmax turns them into **probabilities**:

$$p_i = \text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Logits are **not** probabilities: they don't sum to 1 and can be negative. **Sampling** is how the model picks the next token from those probabilities.

![Sampling pipeline](diagrams/ch2-sampling.png)

| Strategy | How | Effect |
|---|---|---|
| **Greedy** | Always take the most likely token | Fine for classification, but boring for language: always the most common words |
| **Sampling** | Draw a token according to its probability | "My favorite color is …": if *red* is 30% and *green* 50%, red is picked 30% of the time, green 50% |
| **Temperature T** | `softmax(logits / T)` | **High T** → rarer tokens get more likely: more creative, less coherent. **Low T** → more consistent, more boring |
| **Top-k** | Keep only the k highest logits, softmax over those (k ≈ 50–500) | **Saves compute** (softmax needs two passes over the vocabulary). Smaller k → more predictable, less interesting |
| **Top-p (nucleus)** | Keep the smallest set of tokens whose probabilities add up to p (p ≈ 0.9–0.95) | Adapts to context: "Answer yes or no" needs 2 tokens, "What's the meaning of life?" needs many. Doesn't necessarily save compute, but works well in practice |
| **Min-p** | Keep only tokens above a minimum probability | Related to top-p |
| **Stopping condition** | Max tokens, stop words, or the **EOS** token | Controls length, latency and cost. But stopping early can **cut a sentence** or break a format (JSON missing its closing brackets) |

**Temperature example:** two tokens with logits A = 1, B = 2.

| Temperature | P(A) | P(B) |
|---|---|---|
| 1 (default) | 0.27 | 0.73 |
| 0.5 | 0.12 | 0.88 |
| below 0.1 | ≈ 0 | ≈ 1 (almost always B) |

- Providers usually allow T between **0 and 2**. **0.7** is often recommended for creative work, but experiment.
- T = 0 can't literally be used (division by 0). In practice it means "take the token with the largest logit" (greedy).
- **Debugging tip:** look at the probabilities a model gives. If they look random, it hasn't learned much.

### Logprobs

Providers often return **log probabilities** instead of probabilities. With a vocabulary of ~100,000 tokens, many probabilities are too small for the computer to store and get rounded to 0 (**underflow**). Log scale avoids that. Logprobs help with **classification, evaluation and debugging**. Many providers **hide or limit** them (OpenAI shows only the top 20 tokens; Anthropic shows none), because full logprobs make a model easier to copy.

---

## 6. Test-time compute

Generate **multiple outputs** for a query and pick the best one. You spend more compute at inference time to get better answers. (The name comes from research, where "test time" means inference.)

**Generating candidates:**

- **Best-of-N:** generate N outputs independently.
- **Beam search:** at each step, keep only a fixed number of the most promising partial sequences (the beam).
- Make candidates more **diverse** (vary temperature and other sampling settings): a more diverse set is more likely to contain a good answer.
- Cost: 2 outputs ≈ **2× the cost**.

**Picking the best one:**

| Method | How it picks |
|---|---|
| **Let the user choose** | Show several outputs |
| **Highest average logprob** | Sequence probability = product of token probabilities: p(I love food) = 0.2 × 0.1 × 0.3 = 0.006. In logs, that's a **sum**. Use the **average** so longer answers aren't penalized. The OpenAI API's `best_of` does this |
| **Reward model or verifier** | Score each output. Stitch Fix, Grab and Nextdoor rely on this |
| **App-specific heuristics** | Pick the shortest answer; keep generating until the SQL is valid |
| **Self-consistency** | Pick the **most common** answer. Google sampled **32** outputs per MMLU question for Gemini |
| **First valid answer** | Generate in parallel and show the first one that finishes and is valid (cuts latency) |

- **OpenAI verifiers** (math): a boost comparable to a **~30× larger model**. A 100M model with a verifier matched a 3B model without one.
- **DeepMind** (2024): scaling test-time compute can be more efficient than scaling model parameters.
- OpenAI found performance rose with the number of samples up to about **400**, then fell: more samples, more chance of an **adversarial output that fools the verifier**. Stanford's "Monkey Business" found problems solved kept rising **log-linearly** up to 10,000 samples. Nobody does this in production: the cost would be enormous.
- The **less robust** a model is (its output changes a lot with small input changes), the more sampling helps. In one project, a model read a product image correctly only half the time; trying 3 times fixed most images.

---

## 7. Structured outputs

Two situations need structured outputs:

| Situation | Examples |
|---|---|
| **The task itself needs structure** | **Semantic parsing**: text-to-SQL (a broken query can't fetch data), text-to-regex. **Classification**: the output must be a valid class |
| **Another program reads the output** | An email written as `{"title": ..., "body": ...}` JSON. **Agentic workflows**: tools need inputs in an exact format (Chapter 6) |

You can steer the format at five layers. The first three are **bandages** that work when the model is already nearly there; constrained sampling and finetuning are the **intensive treatment**.

| Method | How it works | Trade-off |
|---|---|---|
| **Prompting** | Ask for the format, give examples. Optionally have a second model (**AI as a judge**) validate or fix it | Easy, not guaranteed; a validator adds latency and cost |
| **Post-processing** | **Scripts** fix common mistakes (models repeat the same ones), such as a missing closing bracket | Cheap; works only when errors are small. LinkedIn's defensive YAML parser raised valid outputs from 90% to 99.99% (they chose YAML because it needs fewer tokens than JSON) |
| **Test-time compute** | Keep generating until an output fits the format | Costs more calls |
| **Constrained sampling** | At each step, **filter logits** so only tokens allowed by a grammar can be picked | Guaranteed format, but each format (JSON, YAML, regex, CSV) needs its own grammar; can add latency |
| **Finetuning** | Train on examples in the target format; or add a **classifier head** for fixed classes (**feature-based transfer**) | Most effective and general. Train end-to-end (better, costlier) or just the head |

- Tools: guidance, outlines, instructor, llama.cpp. OpenAI was the first to offer **JSON mode**.
- JSON mode guarantees **valid JSON only**, not the right content, and the JSON can still be **cut off** if generation hits the max token limit.
- As models follow instructions better, these techniques should matter less.

---

## 8. The probabilistic nature of AI

Because outputs are **sampled**, the model is **probabilistic**, not deterministic. If it thinks Vietnamese cuisine has a 70% chance of being the best and Italian 30%, it answers "Vietnamese" 70% of the time. Anything with a non-zero probability can be generated, however wrong. Great for **creative** tasks, painful for everything else. Two problems follow.

### Inconsistency

| Type | Example |
|---|---|
| Same input, different outputs | The same essay-scoring prompt gave 3/5 one time and 5/5 the next |
| Slightly different input, very different outputs | Capitalizing one letter changes the answer |

**Fixes for the same input:** cache answers; fix the sampling settings (temperature, top-p, top-k) and the **seed** (the starting point of the random number generator). Even then, 100% consistency isn't guaranteed: different **hardware** can give different results.
**Fixes for slightly different inputs** (harder): carefully written prompts (Chapter 5) and a **memory system** (Chapter 6).

### Hallucination

The model gives a response that is not grounded in fact. It is fatal for factual tasks: in June 2023 a law firm was fined for submitting fake legal research made with ChatGPT. It existed before transformers (noted as early as 2016). Unlike inconsistency, **sampling alone doesn't explain it**. Two hypotheses:

| Hypothesis | Idea | Mitigation |
|---|---|---|
| **Self-delusion** (Ortega et al., DeepMind, 2021) | The model **can't tell the data it was given from the data it generated**. Asked "Who's Chip Huyen?", it writes "Chip Huyen is an architect." and then treats that as fact. *Example:* a model mistakes a shampoo bottle for milk, then lists milk ingredients. Zhang et al. call this **snowballing** hallucination: an early wrong assumption even makes the model claim 9677 is divisible by 13 | **RL** that separates user prompts (observations) from model tokens (actions); supervised training data with **factual and counterfactual** signals |
| **Knowledge mismatch** (Leo Gao, OpenAI; also John Schulman) | During **SFT**, the model imitates labelers' answers that use knowledge **the model doesn't have**, so it learns to make things up. Schulman believes models **know whether they know** something | **Verification:** ask the model to retrieve the sources behind its answer. **Better reward functions** that punish making things up |

- The two views complement each other: self-delusion blames **self-supervision**; knowledge mismatch blames **supervision**.
- Schulman said OpenAI found RLHF *reduces* hallucination, but the InstructGPT paper found **RLHF made hallucination worse than SFT alone**. Labelers still preferred the RLHF model overall.
- **Prompt tricks:** "Answer as truthfully as possible; if unsure, say 'Sorry, I don't know'". Asking for **shorter** answers gives fewer chances to make things up.
- Detecting and measuring hallucination is covered in **Chapter 4**. The first defense is a solid **evaluation pipeline**, starting in **Chapter 3**.

---

## Quick revision

| Term | One-line meaning |
|---|---|
| C4 | Cleaned version of Common Crawl |
| Low-resource language | A language with little training data → worse, slower and costlier results |
| Attention | Weighted look at all previous tokens: softmax(QKᵀ/√d)V |
| Q / K / V | The searcher / page number / page content |
| Prefill / decode | Parallel prompt processing / one-by-one generation |
| KV cache | Stored keys and values of earlier tokens, so they aren't recomputed |
| SSM / Mamba | Attention alternative; compute grows linearly with length |
| MoE | Router sends each token to a few experts; fewer active parameters |
| FLOPs vs FLOP/s | Total compute of a task vs. a machine's speed |
| Chinchilla | ~20 training tokens per parameter for compute-optimal training |
| Scaling extrapolation | Tune hyperparameters on small models, transfer to the big one |
| SFT | Finetune on (prompt, response) demonstrations |
| RLHF | Reward model from comparisons + RL (PPO) to maximize reward |
| DPO | Preference finetuning without a reward model or RL |
| Temperature | Low = predictable, high = creative |
| Top-k / top-p | Keep the k best tokens / the tokens covering probability p |
| Logprobs | Log probabilities; avoid underflow |
| Test-time compute | Generate many outputs, pick the best |
| Self-consistency | Pick the most common answer |
| Constrained sampling | Mask invalid tokens so output follows a grammar |
| Hallucination | Output not grounded in fact |
| Self-delusion | Model treats its own output as given fact |

---

## Revision sheets

![Revision sheet page 1](revision/ch2-page-1.png)

![Revision sheet page 2](revision/ch2-page-2.png)

![Revision sheet page 3](revision/ch2-page-3.png)

![Revision sheet page 4](revision/ch2-page-4.png)

![Revision sheet page 5](revision/ch2-page-5.png)
