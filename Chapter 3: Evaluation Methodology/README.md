# Chapter 3: Evaluation Methodology

> Notes on *AI Engineering* by Chip Huyen.
>
> **Handwritten detailed notes:** [PDF, 20 pages](detailed-notes/ch3-detailed-notes.pdf): every topic explained in simple language, with examples, drawings, a glossary and self-check questions
>
> **Handwritten revision sheets:** [PDF for printing](revision/ch3-revision-sheets.pdf), or as images: [Page 1](revision/ch3-page-1.png) [Page 2](revision/ch3-page-2.png) [Page 3](revision/ch3-page-3.png) [Page 4](revision/ch3-page-4.png) [Page 5](revision/ch3-page-5.png)

The more AI is used, the more room there is for catastrophic failure: a chatbot encouraged a man who later took his own life, lawyers submitted evidence an AI had made up, and Air Canada had to pay damages after its chatbot gave a passenger false information. For many teams, **evaluation is the biggest hurdle** between a demo and a real product, and it can take up most of the development effort.

Evaluation exists to **reduce risk** and **find opportunities**. Start by finding where your system is likely to fail, then design the evaluation around those failure points. "Someone said model X is good" (word of mouth) and eyeballing a few outputs (a "vibe check") are not enough.

This chapter covers the methods. Chapter 4 uses them to pick models and build an evaluation pipeline.

![The evaluation toolbox](diagrams/ch3-eval-methods.png)

| Part | Question it answers |
|---|---|
| **1. Challenges** | Why are foundation models harder to evaluate than classic ML models? |
| **2. Language modeling metrics** | Cross entropy, perplexity, BPC, BPB: how well does the model predict text? |
| **3. Exact evaluation** | Functional correctness, and similarity to reference answers |
| **4. AI as a judge** | Using a model to grade outputs (subjective evaluation) |
| **5. Comparative evaluation** | Ranking models by comparing their outputs side by side |

---

## 1. Why evaluating foundation models is hard

| Challenge | What it means | Example |
|---|---|---|
| **Smarter models are harder to grade** | You can't judge an answer by how it sounds. You have to fact-check, reason and bring domain expertise, so evaluation takes longer | Anyone can spot a wrong first-grade math answer; few can check a PhD-level proof. To check a coherent book summary, you may need to read the book |
| **Open-ended outputs** | Classic ML tasks are close-ended: a classifier picks from fixed classes, so you compare with the right label. An open-ended task has many correct answers, and you can't list them all | Many good summaries exist for one article |
| **Black boxes** | Providers often hide architecture, training data and training process, so you can only judge a model by its outputs | |
| **Benchmarks saturate fast** | A benchmark is *saturated* once models reach a perfect score, and then it stops telling models apart | GLUE (2018) saturated within a year → SuperGLUE (2019). NaturalInstructions (2021) → Super-NaturalInstructions (2022). MMLU (2020) → largely replaced by MMLU-Pro (2024) |
| **Wider scope** | For general-purpose models, you also have to **discover** what they can do, possibly beyond human ability, not just measure known tasks | |

**Investment lags behind.** Papers on LLM evaluation grew from about 2 to about 35 a month in the first half of 2023. But tools for evaluation are still few compared with tools for modeling, training and orchestration. DeepMind researchers noted that evaluation gets "little systematic attention" compared with algorithms, and Anthropic asked policymakers for more government funding for evaluation research. With poor infrastructure, many teams just eyeball results or use an ad hoc set of favorite prompts. That can get a project started, but it isn't enough to iterate on.

---

## 2. Language modeling metrics

Most foundation models have a language model inside, and the language model's quality tends to correlate with downstream performance. These four metrics measure how well a model predicts the next token. They are all related: know one and you can compute the others. They work for any token sequence, not only text.

![Language modeling metrics](diagrams/ch3-lm-metrics.png)

### Entropy

**Entropy** = how much information a token carries on average. Higher entropy → each token carries more information → more bits to represent it → **harder to predict**.

| Language for a position in a square | Tokens | Bits needed | Entropy |
|---|---|---|---|
| (a) upper / lower | 2 | 1 | 1 |
| (b) upper-left, upper-right, lower-left, lower-right | 4 | 2 | 2 |

Language (b) tells you more per token but is harder to predict. If you can predict perfectly what someone says next, what they say carries no new information.

### Cross entropy

A model's **cross entropy** on a dataset = how hard it is for the model to predict what comes next in that dataset. With **P** = the true distribution of the data and **Q** = the distribution the model learned:

$$H(P, Q) = H(P) + D_{KL}(P \parallel Q)$$

| Term | Meaning |
|---|---|
| `H(P)` | Entropy of the data itself: how predictable the data is |
| `D_KL(P ‖ Q)` | KL divergence: how far the model's distribution is from the true one |

- Training **minimizes** cross entropy. If the model learned the data perfectly, the KL divergence is 0 and cross entropy equals the data's entropy.
- Cross entropy is **not symmetric**: H(P, Q) ≠ H(Q, P).

### Bits-per-character (BPC) and bits-per-byte (BPB)

Cross entropy in **bits** = bits needed per token. Models tokenize differently, so bits per token can't be compared across models.

| Step | Calculation (book's example) |
|---|---|
| Bits per token | 6 |
| **BPC** = bits per token ÷ characters per token | 6 ÷ 2 = **3** |
| **BPB** = BPC ÷ bytes per character | ASCII uses 7 bits = ⅞ byte per character → 3 ÷ ⅞ = **3.43** |

- BPC depends on the character encoding (ASCII: 7 bits per character; UTF-8: 8 to 32 bits), so **BPB is the more standard metric**.
- Cross entropy also measures **compression**: BPB 3.43 means each original byte (8 bits) is stored in 3.43 bits, so the model can compress text to **less than half** its size.

### Perplexity (PPL)

**Perplexity** = the exponential of (cross) entropy. It measures the model's **uncertainty** when predicting the next token: how many options it is effectively choosing among.

| Unit | Formula |
|---|---|
| Bits (log base 2) | `PPL = 2^H(P,Q)` |
| Nats (natural log, used by PyTorch and TensorFlow) | `PPL = e^H(P,Q)` |

- The model in the square example (b), trained perfectly, has cross entropy 2 bits → perplexity 2² = **4** (four options).
- Because of the bits vs nats confusion, people often report perplexity instead of cross entropy.
- **For a sequence** x₁ … xₙ: `PPL = (1 / P(x₁, …, xₙ))^(1/n) = (∏ 1 / P(xᵢ | x₁, …, xᵢ₋₁))^(1/n)`. You need the model's **logprobs**, which many commercial APIs don't expose.

### Reading perplexity

Lower perplexity = more accurate prediction. What counts as "good" depends on the data:

| Factor | Effect on perplexity | Why |
|---|---|---|
| **More structured data** | Lower | HTML is more predictable than everyday text: after `<head>` you expect `</head>` |
| **Bigger vocabulary** | Higher | More possible tokens. Lower on a children's book than on *War and Peace*; character-level PPL is lower than word-level |
| **Longer context** | Lower | More context, less uncertainty. Shannon (1951) used up to 10 previous tokens; today 500 to 10,000+ |

A perplexity of **3** means (if all options were equally likely) a 1-in-3 chance of guessing the next token. With vocabularies of tens or hundreds of thousands of tokens, that is very good.

### What perplexity is used for

| Use | How |
|---|---|
| **Proxy for capability** | A model bad at next-token prediction is usually bad downstream. GPT-2: bigger models had lower perplexity (LAMBADA PPL 35.1 for 117M → 8.6 for 1.5B) |
| **Detect data contamination** | **Low** perplexity on a benchmark → the model probably saw it in training, so its score there is less trustworthy |
| **Deduplicate training data** | Add new data only if its perplexity is **high** (the model hasn't effectively seen it) |
| **Detect abnormal text** | Perplexity is highest for unpredictable text: odd ideas ("my dog teaches quantum physics in his free time") or gibberish ("home cat go eye") |

> **Warning:** perplexity is a weaker proxy for **post-trained** models. SFT and RLHF teach a model to do tasks, not to predict the next token, so perplexity usually **goes up** after post-training ("post-training collapses entropy"). **Quantization** can also change perplexity in unexpected ways.

---

## 3. Exact evaluation

| | Exact evaluation | Subjective evaluation |
|---|---|---|
| Verdict | No ambiguity | Depends on who judges |
| Example | Multiple-choice: the answer is A, you picked B → wrong | Essay grading: graders differ; the same grader may differ on another day |
| Methods | Functional correctness, similarity to reference data | AI as a judge (depends on the judge model and prompt) |

This section is about **open-ended** outputs. Close-ended tasks (like intent classification inside a system) are common but already well understood.

### 3.1 Functional correctness

Does the system **do what it is supposed to do**? Did the generated website meet the requirements? Did the agent book the restaurant? This is the **ultimate metric**, but most tasks can't be checked automatically.

**Code is the classic case** (also called *execution accuracy*): run the generated code against **unit tests**. If `gcd(15, 20)` doesn't return 5, it's wrong. LeetCode and HackerRank grade this way.

| Benchmarks | Task |
|---|---|
| HumanEval (OpenAI), MBPP (Google) | Python code generation |
| Spider, BIRD-SQL, WikiSQL | Text-to-SQL |

**pass@k:** generate **k** code samples per problem. A problem is solved if **any** of the k samples passes **all** its test cases. pass@k = solved problems ÷ all problems.

- Example: 10 problems, 5 solved with k = 3 → **pass@3 = 50%**.
- More samples → more chances → in expectation pass@1 ≤ pass@3 ≤ pass@10.

Other tasks with measurable goals work too: a **game bot's** score (Tetris), or **energy saved** by an AI that schedules workloads.

### 3.2 Similarity to reference data

When you can't check function automatically, compare the output with **reference responses** (also called ground truths or canonical responses). Each example is `(input, reference responses)`, and one input can have several references (for example, several valid translations).

- Metrics that need references are **reference-based**; those that don't are **reference-free**.
- References are made by humans (human performance becomes the gold standard) or, more and more, by AI with human review, which is far less work than writing them from scratch.

| Way to measure similarity | Question | Score |
|---|---|---|
| **Ask an evaluator** (human or AI) | Are these two texts the same? | Judgment (see §4) |
| **Exact match** | Is the output identical to a reference? | Binary |
| **Lexical similarity** | Do they **look** alike (shared tokens)? | Sliding scale, e.g. 0 to 1 |
| **Semantic similarity** | Do they **mean** the same thing? | Sliding scale, e.g. −1 to 1 |

> Similarity measures are also used for **retrieval and search**, **ranking**, **clustering**, **anomaly detection** and **data deduplication**. They come back throughout the book.

#### Exact match

Works for short, exact answers: *"What's 2 + 3?"*, *"Who was the first woman to win a Nobel Prize?"*, trivia, simple math.

- **Variation:** accept any output that **contains** the reference ("The answer is 5"). Risky: for *"What year was Anne Frank born?"* (1929), the output *"September 12, 1929"* contains the year but the date is wrong (she was born on June 12).
- **Beyond simple tasks it fails:** "Comment ça va?" can be "How are you?", "How is everything?", "How are you doing?"… A correct "How is it going?" is marked wrong if it isn't in the list.

#### Lexical similarity

Measures how much two texts **overlap**.

| Method | How | Example |
|---|---|---|
| **Token overlap** | Count shared tokens | Reference "My cats scare the mice": "My cats eat the mice" shares 4 of 5 words (80%); "Cats and mice fight all the time" shares 3 of 5 (60%) |
| **Fuzzy matching (edit distance)** | Count edits to turn one text into the other: **deletion** (brad → bad), **insertion** (bad → bard), **substitution** (bad → bed). Some count **transposition** (mats → mast) as one edit | "bad" is 1 edit from "bard", 3 from "cash" |
| **n-gram similarity** | Overlap of sequences of n tokens | Bigrams of "My cats scare the mice": my cats, cats scare, scare the, the mice |

Common metrics: **BLEU, ROUGE, METEOR++, TER, CIDEr**. They were standard for translation before foundation models; fewer benchmarks use them now (examples that do: WMT, COCO Captions, GEMv2).

| Drawback | Evidence |
|---|---|
| Needs a **comprehensive** reference set | Adept's Fuyu got low scores on correct image captions that just weren't in the references |
| References can be **wrong** | WMT 2023 organizers found many bad reference translations |
| Higher overlap ≠ better answer | On HumanEval, OpenAI found **BLEU** scores were similar for correct and incorrect code. Optimizing BLEU isn't optimizing correctness |

#### Semantic similarity

Lexical similarity checks how texts **look**, not what they **mean**. "What's up?" and "How are you?" look different but mean nearly the same. "Let's eat, grandma" and "Let's eat grandma" look almost identical but mean very different things.

Semantic similarity first turns each text into an **embedding** (a vector), then compares the vectors, usually with **cosine similarity**:

$$\text{cosine}(A, B) = \frac{A \cdot B}{\|A\|\,\|B\|}$$

`A · B` is the dot product and `‖A‖` the Euclidean (L2) norm. Identical embeddings score **1**, opposite ones **−1**. Also called **embedding similarity**; for text, **semantic textual similarity**.

- Metrics: **BERTScore** (BERT embeddings), **MoverScore** (a mix of algorithms).
- Needs a less exhaustive reference set than lexical similarity.
- **Drawbacks:** only as good as the embedding model (bad embeddings → same meaning, low score), and embedding models can cost real compute and time.
- It is "exact" only once the embeddings exist: different embedding models give different embeddings, so there is a subjective element.

---

## 4. Embeddings in brief

An **embedding** is a vector that tries to capture the **meaning** of the original data. Real embeddings typically have **100 to 10,000** dimensions, which is still far smaller than the raw data.

| Model | Embedding size |
|---|---|
| Google BERT | base 768, large 1024 |
| OpenAI CLIP | image 512, text 512 |
| OpenAI Embeddings API | text-embedding-3-small 1536, text-embedding-3-large 3072 |
| Cohere Embed v3 | embed-english-v3.0 1024, embed-english-light-3.0 384 |

- LLMs like GPT and Llama have an embedding layer too, but embeddings from specialized embedding models are usually better.
- **A good embedding model** puts similar texts close together: "the cat sits on a mat" should be closer to "the dog plays on the grass" than to "AI research is super fun". You can also judge embeddings by how well they work for your task (classification, topic modeling, recommendations, RAG). Benchmark: **MTEB** (Massive Text Embedding Benchmark).
- Any data can be embedded: products (Criteo, Coveo), and at Pinterest, images, graphs, queries and even users.

### Multimodal (joint) embeddings

| Model | Modalities in one shared space |
|---|---|
| **CLIP** (OpenAI, 2021) | Text and images; one of the first major ones |
| **ULIP** | Text, images and 3D point clouds |
| **ImageBind** (Meta) | Six modalities, including text, images and audio |

**How CLIP trains:** take (image, text) pairs, such as an image and its caption. A **text encoder** makes a text embedding and an **image encoder** makes an image embedding, and both are projected into a **joint embedding space**. Training pulls each image's embedding close to its own text's embedding. Result: an image of a man fishing lands near "a fisherman", far from "fashion show". This enables things like **text-based image search**.

---

## 5. AI as a judge

Using an AI model to evaluate AI outputs is called **AI as a judge** (or LLM as a judge). It became practical around 2020 with GPT-3 and is now one of the most common evaluation methods in production. LangChain's 2023 State of AI report said **58%** of evaluations on its platform were done by AI judges.

![AI as a judge](diagrams/ch3-ai-judge.png)

### Why use it

| Advantage | Detail |
|---|---|
| **Fast, easy, cheap** | Much cheaper and faster than human evaluators |
| **No reference data needed** | Works in production, where there are no references |
| **Any criterion** | Correctness, repetitiveness, toxicity, hallucination, wholesomeness, "does this sound like Gandalf?" |
| **Agrees with humans** | On MT-Bench, GPT-4 agreed with humans **85%** of the time, more than humans agreed with each other (**81%**). AlpacaEval's judges had a **0.98** correlation with LMSYS Chatbot Arena |
| **Explains itself** | It can give reasons, which helps when auditing results |

### Three ways to ask

| Mode | Prompt asks | Output | Used for |
|---|---|---|---|
| **1. Grade one response** | Given the question, how good is this answer? | Score, e.g. 1 to 5 | Quality checks without references |
| **2. Compare with a reference** | Is the generated answer the same as the reference? | True / False | An alternative to hand-designed similarity metrics |
| **3. Compare two responses** | Which answer is better, or which will users prefer? | A or B | Preference data for post-training, test-time compute, comparative ranking |

Tools ship built-in criteria, for example Azure AI Studio (groundedness, relevance, coherence, fluency, similarity), MLflow (faithfulness, relevance), LangChain (conciseness, correctness, harmfulness and more) and Ragas (faithfulness, answer relevance). **These criteria aren't standardized**: Azure's "relevance" may score very differently from MLflow's.

### Writing a judge prompt

A good judge prompt states:

1. **The task**, e.g. score the relevance of the generated answer to the question.
2. **The criteria**, e.g. does the answer contain enough information to address the question, according to the ground truth? The more detail, the better.
3. **The scoring system**:

| Scoring system | Example |
|---|---|
| Classification | good / bad; relevant / irrelevant / neutral |
| Discrete numbers | 1 to 5 (a special case of classification) |
| Continuous numbers | 0 to 1, e.g. degree of similarity |

**Tips:** language models are better with text than numbers, so **classification tends to beat numeric scores**. Among numeric scores, **discrete beats continuous**, and **the wider the range, the worse** the judge does; 1 to 5 is typical. **Add examples** of what each score looks like and why.

> **An AI judge = model + prompt (+ sampling settings).** Change any one of them and you have a different judge.

### Limitations

| Limitation | Detail | Mitigation |
|---|---|---|
| **Inconsistency** | AI is probabilistic: the same judge can give the same input different scores, from a reworded prompt or even from running it twice | Fix sampling settings; add examples. Examples raised GPT-4's consistency from **65% to 77.5%** (Zheng et al.), but consistent isn't the same as accurate, and the longer prompts **quadrupled** GPT-4 spending |
| **Criteria ambiguity** | No standard definitions. "Faithfulness" is scored **1–5** in MLflow, **0/1** in Ragas and **YES/NO** in LlamaIndex, so the scores can't be compared. Judges also change over time: if coherence goes from 90% to 92%, did the app improve, or did someone edit the judge's prompt? | Fix the judge while tracking an app. **Don't trust any AI judge if you can't see its model and prompt** |
| **Cost and latency** | Using GPT-4 to generate and to judge doubles API calls; judging 3 criteria (quality, factual consistency, toxicity) means **4×** the calls. Judging before replying adds latency | Use cheaper judges; **spot-check** a sample (fewer failures caught, lower cost). Still far cheaper than humans |
| **Privacy and IP** | A proprietary judge sees your data; if its training data is undisclosed, you can't be sure it's commercially safe | Self-hosted or specialized judges |

### Biases

| Bias | What happens | Evidence or fix |
|---|---|---|
| **Self-bias** | A model favors its own responses | GPT-4 favored itself with a 10% higher win rate, Claude-v1 with 25% |
| **First-position bias** | Favors the first answer in a pair or list. Humans show the opposite, **recency bias** (favoring the last) | Repeat the test with the order swapped |
| **Verbosity bias** | Favors longer answers regardless of quality | GPT-4 and Claude-1 preferred ~100-word answers **with factual errors** over correct ~50-word ones. GPT-4 is less prone than GPT-3.5, so this may fade |

AI judges should be **backed up by exact evaluation and/or human evaluation**.

### Which model can be the judge?

| Judge | Pros | Cons and notes |
|---|---|---|
| **Stronger than the generator** | Better judgments; can help improve the weaker model. Common pattern: a cheap in-house model generates, GPT-4 judges **1%** of responses; or a fast model answers while a slow strong model checks in the background | The strongest model has no eligible judge; you still need another way to decide which model is strongest |
| **The same model (self-evaluation, self-critique)** | Good **sanity check**, and can nudge the model to revise: "What's 10+3?" → "30" → "Is this answer correct?" → "No, it's 13." | Self-bias |
| **Weaker than the generator** | Judging may be easier than generating (anyone can rate a song; few can write one). The reverse pattern (strong model generates, weak model checks in the background) is common | Zheng et al. found stronger judges correlate better with humans. Still an open question |

### Specialized judges

Small judges trained for one specific judgment can beat large general-purpose ones at it.

| Type | Input → output | Examples |
|---|---|---|
| **Reward model** | (prompt, response) → score | Google's **Cappy**: 360M parameters, score 0 to 1 for how correct the response is |
| **Reference-based judge** | (response, reference) → similarity or quality score | **BLEURT**: similarity score (range about −2.5 to 1.0). **Prometheus**: (prompt, response, reference, rubric) → quality 1 to 5, with the reference counted as a 5 |
| **Preference model** | (prompt, response 1, response 2) → which is better | **PandaLM**, **JudgeLM**. Preference data is expensive to collect, so predicting it is very useful |

---

## 6. Ranking models with comparative evaluation

Often you don't care about a model's score, only **which model is best for you**.

![Comparative evaluation](diagrams/ch3-comparative.png)

| | Pointwise evaluation | Comparative evaluation |
|---|---|---|
| How | Score each model on its own, then sort | Show outputs side by side; an evaluator (human or AI) picks the winner |
| Analogy | Each dancer performs alone and gets a score | Dancers perform together; judges pick a favorite |
| Hard part | Designing the benchmark and metrics | Both collecting signals and computing the ranking |

For subjective quality, comparing is easier: it's simpler to say which of two songs is better than to give each a score.

- First used for AI by **Anthropic in 2021**; powers **LMSYS Chatbot Arena**. ChatGPT sometimes shows two answers and asks you to pick one.
- Many setups allow **ties**, so a winner isn't picked at random when both are equally good or bad.
- **Not everything should be decided by preference.** Questions of fact ("Is there a link between cell phone radiation and brain tumors?") need **correctness**, not votes; preference votes there can train a model into wrong behavior. Asking users to pick an answer to a math question they don't know is also frustrating. Preference voting works when voters know the subject, e.g. when AI acts as an assistant on tasks the user could do.
- **Not the same as A/B testing:** in A/B testing each user sees **one** model's output; in comparative evaluation a user sees **several at once**.

### From matches to a ranking

1. Each comparison is a **match** (model A vs model B, winner).
2. **Win rate** of A over B = share of A-vs-B matches that A wins. With two models, ranking is easy; with many it isn't obvious (in the book's example, model 1 beats model 2 90% of the time and model 2 beats model 3 60% of the time, yet model 1 beats model 3 only 40% of the time).
3. A **rating algorithm** turns comparisons into a score per model: **Elo**, **Bradley–Terry**, **TrueSkill** (from sports and games). Chatbot Arena started with Elo but switched to Bradley–Terry because Elo was sensitive to the order of evaluators and prompts.
4. Sort by score. A ranking is **correct** if a higher-ranked model beats a lower-ranked one **more than half the time**. So ranking is a **prediction** problem: a good ranking predicts future match outcomes.

### Challenges

| Challenge | Detail |
|---|---|
| **Scalability** | Model pairs grow **quadratically** with the number of models. LMSYS (Jan 2024): 57 models, 1,596 pairs, 244,000 comparisons → only ~153 per pair |
| **Transitivity may not hold** | Rankers assume A > B and B > C means A > C. Human preference isn't always transitive, and different pairs are judged by different people on different prompts |
| **New and private models** | A new model must be compared with existing ones (which can reshuffle the ranking). A private model needs your own comparisons, or a paid private evaluation |
| **Quality control** | Crowdsourced prompts are often trivial: 180 of 33,000 Arena prompts (0.55%) were "hello" or "hi", and one brainteaser was asked 44 times. Volunteers rarely fact-check, some vote maliciously, and preferences in the wild may not fit your use case (a user may downvote a refusal you'd want). No RAG-style context, so it doesn't reflect your system |
| **Better ≠ good enough** | B beating A doesn't say whether either is good. If A resolves 70% of support tickets and B beats A 51% of the time, how many will B resolve? Unknown, so cost–benefit decisions are hard |

**Fixes:** a smarter **matching algorithm** that picks the matches that reduce ranking uncertainty most; **filtering to hard prompts** (what LMSYS does); **trained evaluators** (Scale's private leaderboard, expensive); **comparisons inside your product** (users may click randomly, but the careful few can be enough); or **AI evaluators**.

### Why comparative evaluation still matters

- Comparing is easier than scoring, and may stay possible even when models outperform humans (Llama 2: annotators could still compare answers beyond their own writing ability).
- It measures what we care about, **human preference**, and **never saturates** as long as new models arrive.
- It is **hard to game** (you can't train on the reference answers), so many trust public comparative leaderboards most.
- Offline it complements benchmarks; online it complements **A/B testing**.

---

## Quick revision

| Term | One-line meaning |
|---|---|
| Saturated benchmark | Models score perfectly, so it no longer separates them |
| Entropy | Average information per token; higher = harder to predict |
| Cross entropy | H(P) + KL(P‖Q): how hard the data is for the model to predict |
| BPC / BPB | Bits per character / per byte; BPB is the standard one |
| Perplexity | 2^cross entropy (or e^ in nats); the model's uncertainty |
| Low PPL on a benchmark | Possible data contamination |
| Exact vs subjective | Unambiguous verdict vs depends on the judge |
| Functional correctness | Does it work? (e.g. unit tests) |
| pass@k | Share of problems where any of k samples passes all tests |
| Exact match | Output identical to a reference |
| Lexical similarity | Token overlap: edit distance, n-grams, BLEU, ROUGE |
| Semantic similarity | Cosine similarity of embeddings, BERTScore |
| Embedding | Vector that captures meaning; good ones put similar items close |
| CLIP | Text and images in one joint embedding space |
| AI judge | Model + prompt that grades outputs |
| Judge biases | Self, first-position, verbosity |
| Specialized judges | Reward model, reference-based judge, preference model |
| Comparative evaluation | Rank models from side-by-side matches |
| Win rate | Share of A-vs-B matches that A wins |
| Elo / Bradley–Terry | Rating algorithms that turn matches into scores |

---

## Revision sheets

![Revision sheet page 1](revision/ch3-page-1.png)

![Revision sheet page 2](revision/ch3-page-2.png)

![Revision sheet page 3](revision/ch3-page-3.png)

![Revision sheet page 4](revision/ch3-page-4.png)

![Revision sheet page 5](revision/ch3-page-5.png)
