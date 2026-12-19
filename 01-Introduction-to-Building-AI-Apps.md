# Chapter 1: Introduction to Building AI Applications with Foundation Models

> Notes on *AI Engineering* by Chip Huyen, written from the video walkthrough and checked against the book.
> Where the video was wrong or incomplete, the fix is in the text. Every fix is also listed in [Corrections to the video](#corrections-to-the-video).

---

## 1. What is AI engineering?

**AI engineering** means building applications on top of **foundation models**: large models trained by someone else (OpenAI, Anthropic, Google, Meta and others) that you use through an API or as open weights.

| | ML engineering | AI engineering |
|---|---|---|
| Main job | Develop and train your own model | **Adapt** an existing foundation model |
| Starting point | Data | Product idea |
| Model output | Mostly **close-ended**, such as a class label | **Open-ended** text, code or images |
| Evaluation | Easy: compare with a ground-truth label | Hard: how do you score a summary? |
| Model size and compute | Smaller models | Huge models: more compute, more latency, so inference optimization matters more |

---

## 2. Why AI engineering took off

Models got bigger (more data, parameters and compute, following **scaling laws**) and became general purpose. Only a few big labs can afford to train them, so they offer them as a service. That is **model-as-a-service**.

| Driver | What it means |
|---|---|
| **General-purpose capabilities** | One model can translate, summarize, code, classify and more |
| **More investment** | Money poured into AI companies after ChatGPT |
| **Low entry barrier** | You call an API; no GPUs, no ML training, often you can start with plain-English prompts |
| **Self-supervision** | Models learn from unlabeled text, so training data can scale to trillions of tokens (see §4) |

> ✏️ **Correction:** The video says AI engineering lets you "build apps without writing code". More precisely, you can **start** without ML expertise and prototype with natural-language prompts. Production apps still need normal software engineering.

---

## 3. Language model basics

A **language model** encodes statistical information about one or more languages. In practice it tells you how likely a token is to appear in a given context.

### Tokens and tokenization

A **token** is the basic unit a model reads and writes: a word, part of a word or a character. For example, `cooking` → `cook` + `ing`. On average 1 token ≈ ¾ of an English word (100 tokens ≈ 75 words).

| Why use tokens instead of whole words? | Example |
|---|---|
| Tokens split words into **meaningful parts** | `cook` + `ing` |
| **Smaller vocabulary**: fewer unique tokens than unique words, so the model is more efficient | GPT-4's vocabulary is about 100K tokens |
| Handles **unknown words** by splitting them into known pieces | `chatgpting` → `chatgpt` + `ing` |

A common tokenization algorithm is **Byte Pair Encoding (BPE)**.

### Two types of language models

| | Masked language model | Autoregressive language model |
|---|---|---|
| Predicts | A **missing token anywhere** in the sequence | The **next token** |
| Context used | Tokens **before and after** the gap | **Only the preceding** tokens |
| Example | `My favorite __ is blue` → `color` | `The quick brown` → `fox` |
| Famous model | **BERT** (Bidirectional Encoder Representations from Transformers) | GPT, Claude, Llama |
| Used for | Non-generative tasks: classification, sentiment analysis, code debugging | **Text generation**: the default for generative AI today |

A model's outputs are **open-ended**: it can generate an endless variety of responses, not a fixed set of labels.

---

## 4. Self-supervision

**Problem:** supervised learning needs labeled data, and labeling is slow and expensive. That limits how big a model can get.
**Fix:** in **self-supervised learning** the model takes its labels **from the data itself**.

The sentence *"I love street food."* gives 6 training examples for free:

| Input (context) | Output (next token) |
|---|---|
| `<BOS>` | I |
| `<BOS>` I | love |
| `<BOS>` I love | street |
| `<BOS>` I love street | food |
| `<BOS>` I love street food | . |
| `<BOS>` I love street food . | `<EOS>` |

`<BOS>` and `<EOS>` mark the beginning and end of a sequence. If the model predicts the wrong token, the **loss** penalizes it.

**Parameters** are the values a model learns during training, the weights updated by gradient descent. "7B model" means 7 billion parameters.

---

## 5. From LLMs to foundation models

| Term | Meaning |
|---|---|
| **LLM** | Large language model: text in, text out |
| **LMM / multimodal model** | Also handles images, audio or video. The next token is conditioned on text **and** other inputs such as images |
| **Foundation model** | Umbrella term for both. These are big general-purpose models you build on top of, hence "foundation" |

**How multimodal models learn:** **CLIP** (Contrastive Language-Image Pre-training, OpenAI, 2021) was trained on about 400 million (image, caption) pairs from the internet. The caption acts as the label for the image. This is **natural language supervision**, so nobody had to label the images by hand.

- CLIP is an **embedding model**: it maps images and text into the same vector space. It does not generate text.
- **Embedding** = a vector that captures the **meaning** of the data. Similar meanings give nearby vectors.

> ✏️ **Correction:** The video calls these "multimodel" LLMs. The term is **multimodal** (many modalities), not "multi-model".

---

## 6. Three ways to adapt a foundation model

| Technique | What you do | Changes model weights? | Effort |
|---|---|---|---|
| **Prompt engineering** | Give clear instructions and examples in the input | No | Lowest |
| **RAG** (Retrieval-Augmented Generation) | Retrieve relevant information from a database or documents and add it to the prompt. This is **context construction**; it reduces hallucination | No | Medium |
| **Finetuning** | Train the model further on your own data | Yes | Highest |

> ✏️ **Correction:** The video says finetuning "keeps most weights frozen and trains a part". That describes **parameter-efficient finetuning (PEFT)**, such as LoRA. **Full finetuning** updates all weights. Both are types of finetuning.

Foundation models make AI apps **cheaper and faster to build**: time to market drops from months to days.

---

## 7. Use cases

| Category | Examples |
|---|---|
| **Coding** | Code completion, code review, writing tests |
| **Image and video production** | Ads, design, editing |
| **Writing** | Emails, marketing copy, reports |
| **Education** | Tutoring, quizzes, lesson plans |
| **Conversational bots** | Customer support, assistants |
| **Information aggregation** | Summarize Slack, email and documents |
| **Data organization** | Extract structured data from documents |
| **Workflow automation** | Agents that book, fill in forms, plan |

Enterprises tend to start with **lower-risk, internal** use cases (privacy, compliance) before customer-facing ones.

---

## 8. Planning an AI application

### Step 1: Use-case evaluation (why build it?)

| Reason (highest risk first) | Example |
|---|---|
| If you don't, **competitors with AI could make you obsolete** | AI-first rivals in document processing |
| If you don't, you **miss opportunities** to boost profit or productivity | AI sales emails, support automation |
| You're **unsure** where AI fits but **don't want to be left behind** | Experiment and learn |

Also decide **the role of AI and humans**:

| Question | Options |
|---|---|
| Is AI critical or complementary? | Is the app useless without AI, or does AI only improve it? |
| Reactive or proactive? | Answers when asked (chatbot) vs. acts on its own (alerts) |
| How much human involvement? | **Human-in-the-loop**. Microsoft's **Crawl → Walk → Run**: humans approve everything → AI talks to internal users → more automation, even with external users |

### Step 2: Set expectations (metrics)

Start from **business metrics**, such as the share of support tickets resolved, then map them to **AI metrics**. Also define a **usefulness threshold**: how good it must be to be worth shipping.

| Metric type | What to measure |
|---|---|
| **Quality** | Correctness, helpfulness, how often it fails |
| **Latency** | **TTFT** (time to first token), **TPOT** (time per output token), **total latency** (query to full response) |
| **Cost** | Cost per inference request (tokens × price, or GPU time if self-hosted) |
| **Other** | Interpretability, fairness, safety |

### Step 3: Milestone planning

Getting a demo working is easy; making it production-grade is hard. In the book's example, LinkedIn reached 80% of the experience they wanted in 1 month, then took 4 more months to get past 95%. Plan for this **last mile**.

### Step 4: Maintenance

Models, prices and APIs change fast. Keep re-checking **cost vs. benefit** and **build vs. buy**.

---

## 9. The AI engineering stack

![The AI engineering stack](diagrams/ch1-ai-stack.png)

| Layer | Components | Note |
|---|---|---|
| **Application development** | Evaluation, prompt engineering, context construction (RAG, agents), AI interface | Most new work happens here |
| **Model development** | Modeling and training, dataset engineering, inference optimization, model evaluation | Frameworks: PyTorch, TensorFlow, Hugging Face Transformers |
| **Infrastructure** | Model serving, compute management, data management, monitoring | Changed least since classic ML |

**A closer look at key pieces:**

| Component | Why it matters in AI engineering |
|---|---|
| **Evaluation** | Open-ended outputs are hard to score. Evaluation reduces risk (bias, wrong answers) and shows where to improve |
| **Prompt engineering and context** | A good prompt plus the right context makes the model do the task and reduces **hallucination** (the model making things up) |
| **AI interface** | The layer between user and model (chat UI, plugin, API). A good interface means a good user experience |
| **Dataset engineering** | Curating, generating and annotating data for open-ended outputs is hard; also deduplication and tokenization |
| **Inference optimization** | Making models **faster and cheaper** to run |

> **Hallucination preview:** autoregressive models condition each token on the tokens before it. If an early token is made up, later tokens build on it. More in Chapter 2.

---

## 10. How the workflow changed

![ML engineering vs AI engineering workflow](diagrams/ch1-ml-vs-ai-workflow.png)

| | ML engineering | AI engineering |
|---|---|---|
| Order | **Data → Model → Product** | **Product → Data → Model** |
| Why | You need data and a model before you can build anything | A model API lets you test the product idea first |
| Who owns what | Data scientists work on data and model, not the product | One engineer can see and own the **whole stack** |

So AI engineering is closer to **full-stack** work. Front-end skills (for example JavaScript frameworks for AI apps) matter more than they did in ML engineering.

---

## Corrections to the video

| Video said | Correct version |
|---|---|
| AI engineering lets you build apps "without writing code" | You can **start** without ML expertise using prompts; production apps still need code |
| LLM + modalities = foundation model | "Foundation model" covers both LLMs and multimodal models |
| "Multimodel" LLM | **Multimodal** |
| Finetuning = freeze most weights, train some | That is **PEFT**; **full finetuning** updates all weights |
| Human-in-the-loop is there because AI engineering is iterative | Human-in-the-loop is about **how much the AI acts on its own** (Crawl-Walk-Run). The iterative product → data → model loop is a separate idea |
| Latency metrics "TTF, TTT, TPOT" | **TTFT** (time to first token), **TPOT** (time per output token), **total latency** |
| AI engineering always needs multiple GPU clusters | **Training and serving** big models needs a lot of compute; app builders using APIs usually don't manage GPUs |
| "OpenAI and Claude" offer models | **Anthropic** is the company; Claude is its model |

**Added from the book:** the token ≈ ¾ word rule, MLM use cases, the CLIP dataset size, the three levels of use-case risk, the role of AI and humans (Crawl-Walk-Run), the usefulness threshold, and the "last mile" milestone example.

---

## Quick revision

| Term | One-line meaning |
|---|---|
| Foundation model | Big general-purpose model (LLM or multimodal) that you build on |
| Model-as-a-service | Using a model through an API instead of training your own |
| Token | Unit of text the model reads and writes (≈ ¾ word) |
| Self-supervision | Labels come from the data itself (next-token prediction) |
| Autoregressive | Predicts the next token using only the past tokens |
| Embedding | Vector that captures meaning |
| RAG | Retrieve relevant information and add it to the prompt |
| TTFT / TPOT | Time to first token / time per output token |
| AI engineering stack | Application → Model → Infrastructure |
