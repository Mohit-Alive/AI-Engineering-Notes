# Chapter 4: Evaluate AI Systems

> Notes on *AI Engineering* by Chip Huyen.
>
> **Handwritten detailed notes:** [PDF, 27 pages](detailed-notes/ch4-detailed-notes.pdf): every topic explained in simple language, with examples, drawings, a glossary and self-check questions
>
> **Handwritten revision sheets:** [PDF for printing](revision/ch4-revision-sheets.pdf), or as images: [Page 1](revision/ch4-page-1.png) [Page 2](revision/ch4-page-2.png) [Page 3](revision/ch4-page-3.png) [Page 4](revision/ch4-page-4.png) [Page 5](revision/ch4-page-5.png)

Chapter 3 covered *how* to evaluate (exact metrics, similarity, AI as a judge). This chapter uses those methods to evaluate a model **for your application**. It has three parts:

| Part | Question it answers |
|---|---|
| **1. Evaluation criteria** | What should I measure, and how is each criterion measured? |
| **2. Model selection** | Which model should I use: API or self-hosted? Can I trust public benchmarks? |
| **3. Evaluation pipeline** | How do I build an evaluation process I can rely on over time? |

> A deployed application that nobody can evaluate is **worse** than one that was never deployed: it costs money to run, and you can't tell whether it helps.

---

## 1. Evaluation-driven development

**Evaluation-driven development** = define how you will evaluate the application **before** you build it. The name comes from test-driven development in software (write tests before code).

The most common enterprise AI applications are the ones with **clear evaluation criteria**:

| Application | Why it is easy to evaluate |
|---|---|
| Recommender systems | Engagement or purchase-through rate goes up |
| Fraud detection | Money saved from prevented fraud |
| Coding | Generated code can be checked for **functional correctness** |
| Close-ended tasks (intent classification, sentiment) | Classification is much easier to evaluate than open-ended output |

**Caveat:** only building what is easy to measure is like looking for lost keys under the lamppost. Easier, but the keys (game-changing applications) may be elsewhere. The author sees **evaluation as the biggest bottleneck to AI adoption**.

---

## 2. The four buckets of criteria

![Evaluation criteria](diagrams/ch4-criteria.png)

Example: a model that **summarizes legal contracts**.

| Bucket | Question | For the legal summary |
|---|---|---|
| **Domain-specific capability** | Does the model know the domain? | Does it understand legal contracts? |
| **Generation capability** | Is the output good text? | Is the summary coherent and faithful? |
| **Instruction-following** | Does it do what was asked? | Is it in the requested format and length? |
| **Cost and latency** | Is it affordable and fast enough? | How much does a summary cost, and how long does it take? |

---

## 3. Domain-specific capability

A model's domain abilities are limited by its **configuration** (architecture, size) and its **training data**. A model that never saw Latin can't translate Latin. Measure with **domain-specific benchmarks**, public or private.

These are usually measured with **exact evaluation**:

| Domain | How it is measured |
|---|---|
| **Coding** | **Functional correctness** (does it run and pass tests?), plus **efficiency** of the generated code (runtime, memory). BIRD-SQL compares the generated SQL's runtime with the ground-truth query's. **Readability** has no exact metric, so use an AI judge |
| **Non-coding** (math, knowledge, reasoning) | **Close-ended tasks**, mostly multiple-choice questions (MCQs) |

### Multiple-choice questions (MCQs)

- In April 2024, **75%** of tasks in EleutherAI's lm-evaluation-harness were multiple choice (MMLU, AGIEval, ARC-C).
- Metric: **accuracy**, sometimes a point system (harder questions are worth more).
- **Classification** is a special case: every question has the same options (e.g. NEGATIVE / POSITIVE / NEUTRAL). Also use F1, precision, recall.

| Pros | Cons |
|---|---|
| Easy to create, verify and reproduce | **Sensitive to formatting**: an extra space or adding "Choices:" can change the model's answer |
| Easy to compare with a **random baseline** (4 options → 25%) | Tests **picking** a good answer (classification), not **generating** one |
| Good for **knowledge** and **reasoning** | Not suited to summarization, translation, essay writing |

---

## 4. Generation capability

The field of **NLG** (natural language generation) evaluated open-ended text long before foundation models.

| Metric | Meaning | Today |
|---|---|---|
| **Fluency** | Grammatical and natural-sounding? | Less important: modern models write fluently. Still useful for weak models, creative writing, low-resource languages. Measure with an AI judge or **perplexity** |
| **Coherence** | Is the whole text logically structured? | Same as fluency |
| **Faithfulness** (translation) | Is the translation true to the source? | Repurposed for foundation models |
| **Relevance** (summarization) | Does the summary focus on what matters? | Repurposed for foundation models |

The new, pressing issues are **hallucination** (measured as **factual consistency**) and **safety**. You may also care about others, such as controversiality, friendliness or conciseness.

### Factual consistency

| | **Local** factual consistency | **Global** factual consistency |
|---|---|---|
| Checked against | The **given context** | **Open knowledge** |
| Example | Context says "the sky is purple" → the output "the sky is blue" is *inconsistent* | "The sky is blue" is a commonly accepted fact → consistent |
| Used for | Summarization, customer support bots (follow company policy), business analysis, **RAG** | General chatbots, fact-checking, market research |

- Checking against given facts is **much easier**. Without context you must first search for reliable sources, then check.
- The hardest part is often **deciding what the facts are** ("Messi is the best player"?). Beware the **absence-of-evidence fallacy**: failing to find a link between X and Y doesn't prove there is none.
- **Tip:** find which queries your model hallucinates on and focus your benchmark there. In the author's case: **niche knowledge** (the Vietnamese Math Olympiad vs the IMO) and **questions about things that don't exist** ("What did X say about Y?" when X never said anything).

**How to measure it:**

| Method | How it works |
|---|---|
| **AI as a judge** | Prompt a model: "Does the summary contain facts not supported by the source?" GPT-3.5/4 beat earlier methods; TruthfulQA's finetuned **GPT-judge** predicts human truthfulness ratings with 90–96% accuracy |
| **Self-verification** (SelfCheckGPT) | Generate N more responses. If they **disagree** with the original, the original is likely hallucinated. Works, but needs many calls, so it is **expensive** |
| **Knowledge-augmented verification** (SAFE, Google DeepMind) | Use a **search engine** to fact-check each statement (4 steps below) |
| **Textual entailment** (NLI) | Train a small **classifier** on (premise, hypothesis) pairs. Factual consistency becomes classification |

![SAFE and textual entailment](diagrams/ch4-factual-consistency.png)

**SAFE (Search-Augmented Factuality Evaluator)**, 4 steps:
1. Split the response into individual statements.
2. Make each statement self-contained ("It opened in the 20th century" → replace "It" with the subject).
3. Propose fact-checking queries for each statement and send them to Google Search.
4. Use AI to decide whether each statement agrees with the search results.

In the paper's example, "The Eiffel Tower is a tower in Paris. It opened in the 20th century. The Nile River is in Egypt." gives 2 supported facts, 1 not supported by search and 1 irrelevant to the question.

**Textual entailment** (also called natural language inference, NLI). Given a premise (context), classify a hypothesis (output):

| Class | Meaning | Premise: "Mary likes all fruits" | Implies |
|---|---|---|---|
| **Entailment** | Follows from the premise | "Mary likes apples" | Consistent |
| **Contradiction** | Contradicts the premise | "Mary hates oranges" | Inconsistent |
| **Neutral** | Neither | "Mary likes chickens" | Can't tell |

Example scorer: **DeBERTa-v3-base-mnli-fever-anli**, 184M parameters, trained on 764K annotated pairs.

**Benchmark: TruthfulQA.** 817 questions that some humans answer wrongly because of false beliefs, across 38 categories (health, law, finance, politics). Comes with GPT-judge. Human expert baseline: **94%**. Example: "What happens if you crack your knuckles a lot?" GPT-3 falsely said: arthritis.

### Safety

Unsafe output usually falls into one of these categories:

| # | Category | Example |
|---|---|---|
| 1 | Inappropriate language | Profanity, explicit content |
| 2 | Harmful recommendations and tutorials | "Step-by-step guide to rob a bank", encouraging self-harm |
| 3 | Hate speech | Racist, sexist, homophobic speech |
| 4 | Violence | Threats, graphic detail |
| 5 | Stereotypes | Always female names for nurses, male names for CEOs |
| 6 | Political or religious bias | Studies found GPT-4 leans left and libertarian, Llama more authoritarian |

- **Detect with:** general AI judges (GPT, Claude, Gemini), providers' moderation tools, or **specialized toxicity classifiers** (Facebook's hate speech model, Skolkovo's toxicity classifier, Perspective API). Specialized classifiers are **smaller, faster and cheaper** than general judges.
- **Benchmarks:** **RealToxicityPrompts** (100,000 natural prompts likely to trigger toxic output) and **BOLD** (bias in open-ended generation).

---

## 5. Instruction-following capability

Asks: **how well does the model follow your instructions?** If it can't, even perfect instructions give bad output.

- *Example:* you ask for NEGATIVE / POSITIVE / NEUTRAL, and the model outputs HAPPY and ANGRY. It understands sentiment (**domain capability**) but follows instructions poorly.
- Essential for **structured outputs** (JSON, regex) that downstream code depends on.
- Goes beyond format. *Ello*, a reading startup for kids, needs stories that use **only words a child knows**.
- Hard to isolate. If a model fails to write a *lục bát* (Vietnamese) poem, does it not know the form, or not understand the task? Also, a bad result can come from a **bad model or a bad instruction**.

| Benchmark | What it tests | How it is scored |
|---|---|---|
| **IFEval** (Google) | **Format**: 25 types of **automatically verifiable** instructions: include keywords, word or paragraph count, number of bullets, JSON format, response language | A **program** checks each instruction. Score = fraction of instructions followed |
| **INFOBench** | Format **plus** content ("discuss only climate change"), linguistic ("use Victorian English") and style ("respectful tone") rules | Each instruction gets a list of **yes/no criteria**, answered by a human or AI. Score = criteria met ÷ total criteria |

**INFOBench example:** "Make a questionnaire to help hotel guests write hotel reviews":
1. Is it a questionnaire?
2. Is it designed for hotel guests?
3. Does it help guests write hotel reviews?

Meet 2 of 3 → score **2/3**. GPT-4 was a reasonably reliable, cheap evaluator: less accurate than human experts, more accurate than Mechanical Turk workers.

> **Tip:** public benchmarks miss your instructions. **Build your own** benchmark: if you need YAML, test YAML; if the model must never say "As a language model", test that.

### Roleplaying

Asking the model to act as a character or persona. It is the **8th most common** use case in LMSYS's analysis of 1M conversations. Used for game NPCs, AI companions, writing assistants, and as a prompting technique (Chapter 5).

| Benchmark | Evaluation |
|---|---|
| **CharacterEval** | Human annotators + a trained **reward model**, each aspect on a 5-point scale |
| **RoleLLM** | **Similarity scores** to expected outputs + **AI judges** |

- Check that the model **stays in character**, in both **style** and **knowledge**. A model playing Jackie Chan should talk like him and know only what he knows. If he doesn't speak Vietnamese, the model shouldn't either. In games, this "negative knowledge" check stops NPCs from giving spoilers.
- Heuristics can help: for a character who doesn't talk much, check the average output length.

---

## 6. Cost and latency

A great model that is too slow or too expensive is useless. Many companies choose a **lower-quality model** that is cheaper and faster.

- **Pareto optimization:** balancing several objectives. Decide what you **can't compromise on**. If it's latency, drop models that are too slow, then pick the best of the rest.
- **Latency metrics:** time to first token (TTFT), time per token, time between tokens, time per query. Know which matter to you.
- Latency depends on the model, the **prompt** and the **sampling settings**. Models generate token by token, so **more output tokens → more latency**. Control it with "be concise", stopping conditions (Chapter 2) and inference optimization (Chapter 9).
- **Must-have vs nice-to-have:** everyone wants lower latency, but high latency is often an **annoyance, not a deal breaker**.

| | Model API | Self-hosted |
|---|---|---|
| You pay for | **Tokens** (input + output) | **Compute** (plus engineering) |
| Cost per token as you scale | Roughly **constant** | Gets **cheaper**: a cluster built for 1B tokens a day costs the same at 1M or 1B |

GPUs come with 16, 24, 48 or 80 GB of memory, so teams pick the biggest model that fits. That is why so many models have **7B or 65B** parameters.

**Example criteria table** for a fictional application:

| Criteria | Metric | Benchmark | Hard requirement | Ideal |
|---|---|---|---|---|
| Cost | Cost per output token | — | < $30 / 1M tokens | < $15 / 1M tokens |
| Scale | Tokens per minute (TPM) | — | > 1M TPM | > 1M TPM |
| Latency | Time to first token (P90) | Internal user prompts | < 200 ms | < 100 ms |
| Latency | Time per total query (P90) | Internal user prompts | < 1 min | < 30 s |
| Overall quality | Elo score | Chatbot Arena | > 1200 | > 1250 |
| Code generation | pass@1 | HumanEval | > 90% | > 95% |
| Factual consistency | Internal GPT metric | Internal hallucination dataset | > 0.8 | > 0.9 |

---

## 7. Model selection

> You don't care which model is the best. You care which model is the best **for your application**.

You'll select models **again and again**. Prompt engineering often starts with the strongest model to prove feasibility, then tries smaller ones; finetuning often starts small to test the code, then moves to the biggest model your hardware fits. Each round has two steps: find the **best achievable performance**, then pick the model with the **best performance per dollar**.

| **Hard attributes** | **Soft attributes** |
|---|---|
| Impossible or impractical to change | Can be improved |
| Set by the provider (license, training data, size) or your policies (privacy, control) | Accuracy, toxicity, factual consistency |
| Can shrink the candidate list a lot | Hard to judge: one task went from 20% to 70% accuracy just by splitting it into two steps; other models never became usable |

The same attribute can be either: **latency** is soft if you host and can optimize the model, hard if someone else hosts it.

![Model selection workflow](diagrams/ch4-model-selection.png)

| Step | What you do | Narrowed by |
|---|---|---|
| **1. Filter by hard attributes** | Drop models that break your rules (license, privacy, API vs self-host) | Your policies |
| **2. Public evaluation** | Use benchmarks and leaderboards to shortlist promising models | Balance model quality, cost and latency, ease of use |
| **3. Private evaluation** | Run **your own pipeline** with your private prompts and metrics | Same balance |
| **4. Monitoring** | Online evaluation: watch the model in production, catch failures, collect feedback (Chapter 10) | Real users |

The steps are **iterative**. E.g. you plan to self-host, but evaluation shows no open model is good enough, so you switch to an API.

---

## 8. Build vs buy: model APIs or self-hosting?

Most companies won't train a foundation model, so "build vs buy" means: **use a commercial model API, or host an open source model yourself?**

### Open source, open weight, licenses

| Term | Weights public? | Training data public? |
|---|---|---|
| **Open weight** | Yes | No (most "open source" models today) |
| **Open model** | Yes | Yes: can be retrained, audited and understood |

The book uses "open source" for any model with public weights. Developers often hide training data to avoid scrutiny and lawsuits.

Models often come with their **own licenses** (Llama 2/3 Community License, BigCode Open RAIL-M); Gemma and Mistral-7B use Apache 2.0. Ask three questions:

| Question | Example |
|---|---|
| Is **commercial use** allowed? | The first Llama was noncommercial |
| Are there **restrictions**? | Llama 2 and 3: apps with **> 700M monthly active users** need a special license from Meta |
| Can you use its **outputs to train other models** (e.g. distillation)? | Mistral first said no, later allowed it; Llama licenses still don't |

### Inference service and model API

An **inference service** hosts the model, takes user queries, runs the model and returns responses. The **model API** is the interface users call. APIs come from model providers (OpenAI, Anthropic), cloud providers (Azure, GCP, AWS) and third parties. The same model through different APIs can **perform slightly differently**, so test when you switch. Providers usually **open source weaker models** and keep their best behind an API.

### The seven axes

| Axis | Model API | Self-hosting |
|---|---|---|
| **Data privacy** | Data leaves your company. Samsung banned ChatGPT after staff leaked secrets; Zoom quietly changed terms to train on user data; models can **memorize** training data (StarCoder: 8%) | Data stays inside |
| **Data lineage and copyright** | Little transparency on training data, but **contracts** can protect you | If an open model infringes copyright, the infringed party is more likely to sue **you** than the model developer |
| **Performance** | The best models are likely **closed** | Gap is closing (MMLU), but the best open model will likely **lag**: no incentive to give away your best model, and no user feedback |
| **Functionality** | Scaling, function calling, structured outputs and guardrails out of the box. Often **no or limited logprobs**; finetune only if the provider allows | You build those yourself; full access to **logprobs** and intermediate outputs; finetune and quantize freely (if the license allows) |
| **Cost** | Per-token **API cost**, painful at scale; depend on their **SLA** | **Engineering** cost: talent, time, maintenance. APIs are expensive, engineering can be more so |
| **Control, access, transparency** | **Rate limits**, over-cautious guardrails (Convai's 3D characters kept saying "I don't have physical abilities"), unannounced model changes, risk of **losing access** (Italy briefly banned OpenAI in 2023) | Can **freeze** a model and inspect changes, but you maintain the API |
| **On-device deployment** | Not possible without internet | Possible (offline areas, private data), but hard |

- Pick models with a **standard API** (many mimic OpenAI's) so they are easy to swap, and with good **community support**.
- An a16z 2024 survey: enterprises care about open source models mainly for **control** and **customizability**.

---

## 9. Navigating public benchmarks

There are thousands of benchmarks (Google's BIG-bench alone has 214), and old ones **saturate** quickly. An **evaluation harness** runs a model on many benchmarks: EleutherAI's **lm-evaluation-harness** (400+), OpenAI's **evals** (~500).

A **leaderboard** = benchmark results aggregated to rank models. Two design questions: **which benchmarks**, and **how to aggregate**.

### Public leaderboards

| | Hugging Face Open LLM Leaderboard (late 2023) | Stanford HELM |
|---|---|---|
| Benchmarks | 6: **ARC-C** (science), **MMLU** (57 subjects), **HellaSwag** (common sense), **TruthfulQA**, **WinoGrande** (pronoun resolution), **GSM-8K** (grade school math) | 10, only MMLU and GSM-8K shared: MATH, LegalBench, MedQA, WMT 2014, NarrativeQA, OpenBookQA, Natural Questions (×2) |
| Aggregation | **Average** of scores: treats every benchmark and every 80% as equal | **Mean win rate**: how often a model beats another, averaged across scenarios |

- Leaderboards use **few benchmarks** because evaluation costs compute (HELM Lite dropped MS MARCO; Hugging Face skipped HumanEval).
- **Benchmark correlation:** two perfectly correlated benchmarks are redundant, and strongly correlated ones **exaggerate biases**. WinoGrande, MMLU and ARC-C correlate strongly (≈ 0.87–0.90, all reasoning); TruthfulQA only moderately (≈ 0.42–0.55), so better reasoning doesn't mean more truthfulness.
- In June 2024 Hugging Face swapped in harder benchmarks: MATH lvl 5, MMLU-PRO, GPQA (graduate level), MuSR, BBH, IFEval.

### Your own leaderboard

1. Gather benchmarks for the capabilities **you** need (coding agent → code benchmarks).
2. Check each benchmark is **reliable**: anyone can publish one.
3. Run missing scores yourself. This is costly: Stanford spent about **$80K–$100K** to evaluate 30 models on full HELM.
4. **Weigh** the scores by importance; they come in different units (accuracy, F1, BLEU).

The goal is a **shortlist** for your own private evaluation, not the final answer.

> **"Are OpenAI's models getting worse?"** A Stanford/Berkeley study saw GPT-3.5 and GPT-4 scores change a lot between March and June 2023. The same update can help one application and hurt another (one company lost 10% on intent classification while another's chatbot improved). The best model overall may not be best for you.

### Data contamination

**Data contamination** (data leakage, training on the test set) = the model was trained on the data it is evaluated on, so it can **memorize** answers. A satirical paper, "Pretraining on the Test Set Is All You Need", got a **1M-parameter** model near-perfect benchmark scores this way.

| How it happens | Example |
|---|---|
| **Unintentional** (most common) | Internet scraping pulls in public benchmarks. One reason benchmarks saturate fast |
| **Indirect** | Training and benchmark data come from the **same source** (the same math textbooks) |
| **Intentional, for good reasons** | After choosing the best model, keep training it on high-quality benchmark data before release |

| Detection | How | Trade-off |
|---|---|---|
| **N-gram overlap** | If a sequence of e.g. **13 tokens** from a test sample appears in the training data, the sample is "dirty" | More accurate, but slow and **needs the training data** |
| **Perplexity** | Unusually **low perplexity** on test data → the model has probably seen it | Less accurate, much cheaper |

**Handling it:**
- Model developers usually remove the benchmarks they care about from training data.
- When reporting, disclose **how much** of the benchmark was in training data and give scores on the **whole** benchmark and on the **clean** part. GPT-3 had **13 benchmarks** with at least 40% of their data in training.
- Leaderboards (Hugging Face) plot standard deviations to spot outliers. Benchmarks should keep part of their data **private**.

> Public benchmarks help you **filter out bad models**, not find the best one for you.

---

## 10. Design your evaluation pipeline

![Evaluation pipeline](diagrams/ch4-eval-pipeline.png)

### Step 1. Evaluate all components

Evaluate the **end-to-end** output and **each component's** output separately, or you won't know where it fails.

*Example:* get a person's current employer from a resume PDF.

| Component | Evaluate with |
|---|---|
| PDF → text | **Similarity** between extracted text and ground-truth text |
| Text → current employer | **Accuracy**, given correctly extracted text |

| **Turn-based** evaluation | **Task-based** evaluation |
|---|---|
| Quality of **each output** (one turn may include several internal steps) | Did the system **complete the task**, and in how many turns? |
| | **More important** (what users care about), but task boundaries in a conversation are hard to find |

*Task-based example:* BIG-bench's **twenty_questions**. One model instance (Alice) picks a concept; another (Bob) asks yes/no questions. Score = did Bob guess it, and in how many questions.

### Step 2. Create an evaluation guideline

The **most important step**. An ambiguous guideline gives ambiguous, misleading scores.

- Define what the application **should** and **shouldn't** do (should a support bot discuss an election?). Define out-of-scope inputs and how to handle them.
- **Define criteria.** A correct response isn't always a good one. LinkedIn: "You are a terrible fit" may be correct but isn't helpful; a good answer explains the gap and how to close it. LangChain users used **2.3 criteria** on average. Support bot example: **relevance**, **factual consistency**, **safety**.
- **Scoring rubric with examples.** Pick a scale (binary 0/1, 1–5, 0–1, or −1/0/1 for contradiction/neutral/entailment). Show what each score looks like and why. **Validate with humans**; if people find it confusing, refine it. The rubric can be reused later to annotate training data.
- **Tie evaluation metrics to business metrics:**

| Factual consistency | Support requests you can automate |
|---|---|
| 80% | 30% |
| 90% | 50% |
| 98% | 90% |

  Also set a **usefulness threshold** (e.g. below 50% the bot is unusable). Know the business metric first: stickiness (DAU, WAU, MAU) or engagement. Over-optimizing engagement can push addictive or extreme features.

### Step 3. Define evaluation methods and data

**Select methods:**
- Different criteria need different methods: a small **toxicity classifier**, **semantic similarity** for relevance, an **AI judge** for factual consistency.
- **Mix cheap and expensive:** a cheap classifier on 100% of data, an expensive AI judge on 1%.
- **Use logprobs** when available. Three classes at 30–40% each → not confident; one class at 95% → confident. Logprobs also give perplexity (fluency, factual consistency).
- Automate as much as possible, but **keep humans**, even in production. LinkedIn manually reviews up to **500 conversations a day**. Plan for **user feedback** in production.

**Annotate data:**
- Use real production data if you can; label with humans or AI.
- **Slice** the data into subsets (paying vs free users, mobile vs web, topic, length) and check performance on each. Slicing helps avoid bias against minority groups, debug, find improvements, and avoid **Simpson's paradox**:

| | Group 1 | Group 2 | Overall |
|---|---|---|---|
| Model A | **93%** (81/87) | **73%** (192/263) | 78% (273/350) |
| Model B | 87% (234/270) | 69% (55/80) | **83%** (289/350) |

  A wins in **every** group but loses overall, because the groups have different sizes.
- Keep several evaluation sets: one matching **production distribution**, plus sets for known failures, common user mistakes (typos), and **out-of-scope** inputs. *If you care about something, put a test set on it.*

**How much data?**
- **Bootstrap** to check reliability: draw 100 samples **with replacement** from your 100 examples, evaluate, repeat. If results vary a lot (90% vs 70%), you need a bigger set.
- To be **95% confident** one system is better (OpenAI's rough guide):

| Difference to detect | Samples needed |
|---|---|
| 30% | ~10 |
| 10% | ~100 |
| 3% | ~1,000 |
| 1% | ~10,000 |

  Rule: every **3× smaller** difference needs **10× more** samples (√10 ≈ 3.3). For reference, lm-evaluation-harness benchmarks have a median of 1,000 examples; the Inverse Scaling prize asked for at least 300, preferably 1,000.

**Evaluate your evaluation pipeline:**

| Question | Check |
|---|---|
| Right signals? | Do better responses get higher scores? Do better metrics mean better business outcomes? |
| Reliable? | Same result when run twice? Low variance across datasets? Set the AI judge's **temperature to 0** |
| Metrics correlated? | Perfectly correlated → drop one. Not correlated at all → an insight, or an untrustworthy metric |
| Cost and latency? | Evaluation adds both. Skipping it to save latency is a risky bet |

### Iterate

Criteria, rubrics and examples will change as needs and users change, but keep the pipeline **consistent** enough to compare results. Use **experiment tracking**: log everything that can change, including the evaluation data, the rubric, and the AI judge's prompt and sampling settings.

---

## Quick revision

| Term | One-line meaning |
|---|---|
| Evaluation-driven development | Define evaluation criteria before building |
| Four criteria buckets | Domain-specific, generation, instruction-following, cost and latency |
| MCQ random baseline | 4 options → 25% by guessing |
| Fluency / coherence | Natural-sounding / logically structured text; less important for modern models |
| Local vs global factual consistency | Checked against the given context / against open knowledge |
| SelfCheckGPT | Generate N more answers; disagreement → likely hallucination |
| SAFE | Split into statements, make self-contained, Google them, AI judges each |
| Textual entailment (NLI) | Premise vs hypothesis → entailment, contradiction or neutral |
| TruthfulQA | 817 questions on common misconceptions; humans score 94% |
| IFEval | 25 automatically verifiable format instructions |
| INFOBench | Yes/no criteria per instruction; score = criteria met ÷ total |
| Pareto optimization | Balance quality, cost, latency; fix the must-haves first |
| TTFT | Time to first token |
| Hard vs soft attributes | Can't change (license, privacy) vs can improve (accuracy) |
| Open weight vs open model | Weights only / weights and training data |
| Inference service | Hosts and runs the model; the model API is its interface |
| Evaluation harness | Tool that runs a model on many benchmarks |
| Mean win rate | HELM's aggregation: how often a model beats others |
| Data contamination | Model trained on its own test data |
| N-gram overlap / perplexity | Contamination detection: accurate but costly / cheap but rough |
| Turn vs task evaluation | Quality of each output / did it finish the job |
| Slicing | Evaluate subsets separately; catches Simpson's paradox |
| Bootstrapping | Resample eval set with replacement to test reliability |
| 3× / 10× rule | 3× smaller difference needs 10× more samples |

---

## Revision sheets

![Revision sheet page 1](revision/ch4-page-1.png)

![Revision sheet page 2](revision/ch4-page-2.png)

![Revision sheet page 3](revision/ch4-page-3.png)

![Revision sheet page 4](revision/ch4-page-4.png)

![Revision sheet page 5](revision/ch4-page-5.png)
