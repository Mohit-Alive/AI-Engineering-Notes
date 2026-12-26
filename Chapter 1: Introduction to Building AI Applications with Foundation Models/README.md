# Chapter 1: Introduction to Building AI Applications with Foundation Models

> Notes on *AI Engineering* by Chip Huyen.
>
> **Handwritten detailed notes:** [PDF, 23 pages](detailed-notes/ch1-detailed-notes.pdf): every topic explained in simple language, with examples, drawings, a glossary and self-check questions
>
> **Handwritten revision sheets:** [PDF for printing](revision/ch1-revision-sheets.pdf), or as images: [Page 1](revision/ch1-page-1.png) [Page 2](revision/ch1-page-2.png) [Page 3](revision/ch1-page-3.png) [Page 4](revision/ch1-page-4.png)

---

## 1. What is AI engineering?

**AI engineering** means building applications on top of **foundation models**: large models trained by someone else (OpenAI, Anthropic, Google, Meta and others) that you use through an API or as open weights.

The book sums up AI after 2020 in one word: **scale**. Scaling up models had two effects:

| Effect of scale | Result |
|---|---|
| Models became **more capable** and can do more tasks | More applications, more demand |
| Training them needs data, compute and talent that **only a few organizations** can afford | **Model as a service**: those few offer their models to everyone else through APIs |

Demand for AI apps went up while the barrier to build them went down, so AI engineering became one of the fastest-growing engineering disciplines.

At a high level, AI engineering differs from ML engineering in three ways:

| | ML engineering | AI engineering |
|---|---|---|
| Main job | Develop and train your own model | **Adapt** a model someone else trained: less modeling and training, more **model adaptation** |
| Model size and compute | Smaller models | Bigger models: more compute, more latency, so more pressure for **inference optimization** and more need for engineers who can work with GPUs and big clusters |
| Model output | Mostly **close-ended**, such as a class label | **Open-ended** text, code or images |
| Evaluation | Easier: compare with a ground-truth label | Much harder: how do you score a summary? |
| Starting point | Data | Product idea (see §10) |

In short, AI engineering is **less about model development and more about adapting and evaluating models**.

---

## 2. Why AI engineering took off

Language models only grew to today's size thanks to **self-supervision** (see §4). Only a few big labs can afford to train such models, so they offer them as a service. On top of that, the book names **three factors** that together made AI engineering grow fast:

| Factor | What it means |
|---|---|
| **1. General-purpose AI capabilities** | One model can translate, summarize, code, classify and more. Apps once thought impossible are now possible, so there are more users and more demand |
| **2. More AI investment** | Money poured in after ChatGPT. AI apps got cheaper and faster to build, so the return on investment looks better. In Q2 2023, one in three S&P 500 companies mentioned AI in earnings calls |
| **3. Low entry barrier** | Model as a service: one API call gives you a powerful model, with no hosting. You can work in plain English, and AI can even write the code for you |

> **Why "AI engineering" and not "MLOps" or "LLMOps"?** Working with foundation models differs enough from classic ML that "ML engineering" doesn't capture it, and the work is more about engineering (tweaking) models than operations. Most practitioners the author surveyed preferred "AI engineering".

---

## 3. Language model basics

A **language model** encodes statistical information about one or more languages. In practice it tells you how likely a token is to appear in a given context. Given "My favorite color is __", an English language model should predict "blue" more often than "car".

The idea is old: Sherlock Holmes decoded stick figures using letter frequencies (1905 story), and Claude Shannon's 1951 paper on predicting English introduced ideas like **entropy** that are still used today.

### Tokens and tokenization

A **token** is the basic unit a model reads and writes: a character, a word or part of a word (like `-tion`). Breaking text into tokens is **tokenization**. GPT-4 splits "I can't wait to build AI applications" into 9 tokens; `can't` becomes `can` + `'t`. For GPT-4, 1 token ≈ ¾ of a word on average (100 tokens ≈ 75 words).

The set of all tokens a model can use is its **vocabulary**. The model developer picks the tokenization method and vocabulary size.

| Model | Vocabulary size |
|---|---|
| Mixtral 8x7B | 32,000 |
| GPT-4 | 100,256 |

| Why use tokens instead of whole words or characters? | Example |
|---|---|
| Unlike characters, tokens split words into **meaningful parts** | `cooking` → `cook` + `ing` |
| **Smaller vocabulary**: fewer unique tokens than unique words, so the model is more efficient | A few letters make many words; a few tokens do too |
| Handles **unknown words** by splitting them into known pieces | `chatgpting` → `chatgpt` + `ing` |

So tokens sit in the middle: **fewer units than words, more meaning than characters**. A common tokenization algorithm is **Byte Pair Encoding (BPE)**.

### Two types of language models

| | Masked language model | Autoregressive language model |
|---|---|---|
| Predicts | A **missing token anywhere** in the sequence (fill in the blank) | The **next token** |
| Context used | Tokens **before and after** the gap | **Only the preceding** tokens |
| Example | `My favorite __ is blue` → `color` | `My favorite color is` → `blue` |
| Famous model | **BERT** (Bidirectional Encoder Representations from Transformers, 2018) | GPT, Claude, Llama |
| Used for | Non-generative tasks: classification, sentiment analysis, code debugging (needs code before **and** after the bug) | **Text generation**, so far more popular today |

Autoregressive models are also called **causal** language models. In the book, "language model" means autoregressive unless it says otherwise.

A model's outputs are **open-ended**: from a fixed, finite vocabulary it can build infinite possible outputs. A model that can generate open-ended outputs is called **generative**, hence **generative AI**.

### A language model is a completion machine

Given a text (the **prompt**), the model tries to **complete** it: "To be or not to be" → ", that is the question."

| Task | Framed as completion |
|---|---|
| Translation | "How are you in French is ..." → "Comment ça va" |
| Spam classification | "Is this email likely spam? Here's the email: ... Answer:" → "Likely spam" |

- Completions are **predictions based on probabilities**, not guaranteed to be correct (more in Chapter 2).
- **Completion is not conversation.** Asked a question, a plain completion model may add another question instead of answering. **Post-training** fixes this (Chapter 2).

---

## 4. Self-supervision

**Why language models, and not other ML models, became the center of scaling:** they can be trained with self-supervision.

| | Supervision | Self-supervision | Unsupervised learning |
|---|---|---|---|
| Labels | Labeled by people | **Inferred from the input data itself** | No labels needed at all |
| Example | Fraud detection: transactions labeled "fraud" or "not fraud"; AlexNet (2012) on ImageNet: 1M+ images, 1,000 categories | Language modeling: each next token is the label | |
| Downside | Labeling is slow and expensive | | |

**The labeling bottleneck:** at 5 cents per image, labeling 1 million images costs $50,000 (double if two people label each image to cross-check). Scaling to 1 million categories would cost $50 million. Harder labels (Latin translations, cancer on CT scans) cost far more.

The sentence *"I love street food."* gives 6 training examples for free:

| Input (context) | Output (next token) |
|---|---|
| `<BOS>` | I |
| `<BOS>` I | love |
| `<BOS>` I love | street |
| `<BOS>` I love street | food |
| `<BOS>` I love street food | . |
| `<BOS>` I love street food . | `<EOS>` |

`<BOS>` and `<EOS>` mark the beginning and end of a sequence, so the model can work with many sequences. Each is usually one special token. **`<EOS>` matters most: it tells the model when to stop its response.** If the model predicts the wrong token, the **loss** penalizes it.

Text is everywhere (books, blogs, articles, Reddit), so self-supervision lets you build huge training sets and scale language models up to **LLMs**.

### How large is "large"?

"Large" is not a scientific term. Model size is measured in **parameters**: variables in the model that are updated during training (today "weights" usually means all parameters). "7B model" means 7 billion parameters. In general, more parameters means more capacity to learn.

| Model | Parameters | Seen as |
|---|---|---|
| GPT (June 2018) | 117 million | Large at the time |
| GPT-2 (Feb 2019) | 1.5 billion | Made 117M look small |
| When the book was written | 100 billion | Large |

**Bigger models need more data.** They have more capacity to learn, so they need more data to reach their best performance. Training a big model on a small dataset wastes compute; a smaller model could do as well.

---

## 5. From LLMs to foundation models

Language models are limited to text, but people perceive the world through vision, hearing and touch too. So language models are being extended to more **data modalities** (GPT-4V and Claude 3 understand images and text).

| Term | Meaning |
|---|---|
| **LLM** | Large language model: text in, text out |
| **Multimodal model** | Works with more than one data modality. The next token is conditioned on text **and** image tokens (or whatever modalities it supports) |
| **LMM** | Large multimodal model: a **generative** multimodal model |
| **Foundation model** | Umbrella term for LLMs and LMMs. "Foundation" because they are important to AI apps and can be **built upon** for different needs |

**Two shifts foundation models brought:**

| Before | After |
|---|---|
| AI research split by modality: NLP (text only), computer vision (images only), audio (speech-to-text, text-to-speech) | One model handles several modalities |
| **Task-specific** models: a sentiment model can't translate | **General-purpose** models: one LLM does sentiment analysis and translation, and you can tweak it for a specific task |

**How multimodal models learn:** self-supervision works here too. **CLIP** (OpenAI, 2021) used a variant called **natural language supervision**: OpenAI collected 400 million (image, text) pairs that already appeared together on the internet, **400× larger than ImageNet**, with no manual labeling. CLIP was the first model to generalize to many image classification tasks without extra training.

- CLIP is an **embedding model**, not a generative one: it maps images and text into the same vector space.
- **Embedding** = a vector that captures the **meaning** of the data. Similar meanings give nearby vectors.
- Multimodal embedding models like CLIP are the **backbones of generative multimodal models** such as Flamingo, LLaVA and Gemini.

---

## 6. Three ways to adapt a foundation model

Book example: a retailer wants product descriptions. An out-of-the-box model may write accurate text but miss the brand's voice.

| Technique | What you do (product-description example) | Changes model weights? | Effort |
|---|---|---|---|
| **Prompt engineering** | Write detailed instructions with examples of good descriptions | No | Lowest |
| **RAG** (Retrieval-Augmented Generation) | Connect the model to a database (for example customer reviews) to supplement the instructions. This is **context construction** | No | Medium |
| **Finetuning** | Further train the model on a dataset of high-quality descriptions | Yes | Highest |

The book groups adaptation into **two categories**, depending on whether the weights change:

| | Prompt-based techniques (incl. prompt engineering) | Finetuning |
|---|---|---|
| How | Give the model instructions and context | Change the model itself |
| Data and effort | Less data, easy to start; lets you try **more models** | More data, more complicated |
| Strength | Many successful apps use only prompting | Can greatly improve **quality, latency and cost**; needed for tasks the model never saw in training |
| Limit | May not be enough for complex tasks or strict performance needs | |

Adapting a strong model is much easier than building one from scratch: roughly **ten examples and one weekend vs. 1 million examples and six months**. Foundation models make AI apps cheaper to build and cut time to market. Task-specific models still have a place: they can be much smaller, so faster and cheaper. Whether to build your own model or use an existing one is a classic **buy-or-build** question.

### Training, pre-training, finetuning, post-training

| Term | Meaning |
|---|---|
| **Pre-training** | Training **from scratch** (random weights). For LLMs, usually text completion. By far the most expensive step: up to **98%** of the compute and data for InstructGPT |
| **Finetuning** | **Continuing** to train an already trained model. Needs fewer resources. Usually what **application developers** do |
| **Post-training** | Training after pre-training. Same idea as finetuning, but the term is used when **model developers** do it (for example OpenAI making a model follow instructions before release) |

- **Training always changes weights, but not every weight change is training.** Quantization (lowering weight precision) changes weights but isn't training.
- **Teaching a model through the prompt is prompt engineering, not training or finetuning.**

---

## 7. Use cases

Use cases can be grouped in many ways (AWS: customer experience, employee productivity, process optimization). The book uses eight categories, based on 205 open source apps and interviews with 50 companies:

| Category | Consumer examples | Enterprise examples |
|---|---|---|
| **Coding** | Coding | Coding |
| **Image and video production** | Photo and video editing, design | Presentations, ad generation |
| **Writing** | Email, social media and blog posts | Copywriting, SEO, reports, memos, design docs |
| **Education** | Tutoring, essay grading | Employee onboarding, upskill training |
| **Conversational bots** | General chatbot, AI companion | Customer support, product copilots |
| **Information aggregation** | Summarization, talk-to-your-docs | Summarization, market research |
| **Data organization** | Image search, Memex | Knowledge management, document processing |
| **Workflow automation** | Travel and event planning | Data extraction, entry and annotation, lead generation |

**Highlights from the book:**

| Use case | Key point |
|---|---|
| Coding | Most popular use case. McKinsey: AI makes developers about **2× faster at documentation** and **25–50% faster at code generation and refactoring**, but gives little gain on highly complex tasks. AI seems better at frontend than backend |
| Image and video | AI's probabilistic nature suits creative work (Midjourney, Runway, Sora). Ads can be generated in many variations |
| Writing | We write a lot and tolerate mistakes. MIT study: with ChatGPT, time taken fell **40%** and quality rose **18%**, and the gap between workers narrowed |
| Education | Personalize material for each student, roleplay for language learning, generate and grade quizzes |
| Conversational bots | Customer support bots and product copilots (taxes, insurance claims); also voice and 3D bots such as smart NPCs in games |
| Information aggregation | Summarize emails, Slack, meetings. Instacart's popular "Fast Breakdown" prompt turns notes into facts, open questions and action items |
| Data organization | Extract structured data from unstructured data (receipts, contracts, IDs) |
| Workflow automation | Booking, refunds, forms, data entry. AIs that **plan and use tools** are **agents** (Chapter 6) |

- A task is **exposed** to AI if AI can cut the time to do it by at least 50% (Eloundou et al., 2023). Interpreters, writers, tax preparers and web designers are highly exposed; cooks, stonemasons and athletes are not.
- Enterprises prefer **lower-risk** apps: **internal-facing** ones (knowledge management) ship faster than external ones (customer support chatbots). This builds expertise while limiting privacy, compliance and failure risks.
- Many apps built on open-ended models are still **close-ended** (such as classification), because they are easier to evaluate.

---

## 8. Planning an AI application

It's easy to build a cool demo with foundation models. It's hard to create a profitable product.

### Step 1: Use-case evaluation (why build it?)

| Reason (highest risk first) | Example |
|---|---|
| If you don't, **competitors with AI could make you obsolete** | Document processing, financial analysis, insurance, ads, web design. In a 2023 Gartner survey, 7% cited **business continuity** |
| If you don't, you **miss opportunities** to boost profit or productivity | Better copy and support, lead generation, market research |
| You're **unsure** where AI fits but **don't want to be left behind** | Kodak, Blockbuster and BlackBerry waited too long. Fund exploration (R&D) if you can afford it |

**Build or buy?** If AI is an existential threat, do it in-house rather than outsource to a possible competitor. If it's for profit and productivity, buying may save time and money and perform better.

**The role of AI in the product** (from Apple's guidelines):

| Question | Options | What it means for you |
|---|---|---|
| **Critical or complementary?** | Face ID can't work without AI; Gmail works without Smart Compose | The more critical AI is, the more accurate and reliable it must be |
| **Reactive or proactive?** | A chatbot answers when asked; Google Maps traffic alerts appear on their own | Reactive usually needs to be **fast**. Proactive can be precomputed, but needs a **higher quality bar** or it feels intrusive |
| **Dynamic or static?** | Face ID updates as your face changes; Google Photos object detection updates with app upgrades | Dynamic can mean a model per user or memory features (ChatGPT memory); static means one shared model updated now and then |

**The role of humans** (customer support example):

| Level | AI's role |
|---|---|
| Low | AI suggests responses; human agents use them to reply faster |
| Medium | AI answers simple requests and routes complex ones to humans |
| High | AI answers all requests with no human involvement |

Involving humans in AI's decisions is **human-in-the-loop**. Microsoft's **Crawl → Walk → Run**: human involvement is mandatory → AI talks directly to internal employees → more automation, possibly with external users. Move up as quality improves, for example when human agents use 95% of AI suggestions for simple requests verbatim.

### AI product defensibility (moats)

The low entry barrier is a blessing and a curse: if it's easy for you to build, it's easy for competitors. And if the base models get better, your layer on top of them can be **subsumed** (a PDF-parsing app becomes pointless once the model parses PDFs well).

| Competitive advantage | Who usually has it |
|---|---|
| **Technology** | Mostly similar for everyone building on foundation models |
| **Distribution** (getting the product in front of users) | Big companies |
| **Data** | Big companies have more, but a startup that ships first and gathers **usage data** to keep improving can make data its moat |

Startups can still win: Calendly, Mailchimp and Photoroom all started as "features" that bigger products overlooked.

### Step 2: Set expectations (metrics)

Start from **business metrics**. For a support chatbot: what share of messages to automate, how many more messages you can handle, how much faster you respond, how much human labor it saves. Also track **customer satisfaction**, since answering more messages doesn't mean happier users.

Then define a **usefulness threshold**: how good it must be before it goes in front of customers.

| Metric type | What to measure |
|---|---|
| **Quality** | Quality of the responses |
| **Latency** | **TTFT** (time to first token), **TPOT** (time per output token), **total latency** (query to full response). What's acceptable depends on the use case: if humans now take a median of one hour, anything faster may be good enough |
| **Cost** | Cost per inference request |
| **Other** | Interpretability, fairness |

### Step 3: Milestone planning

- **Evaluate existing models first.** The stronger the off-the-shelf model, the less work. Goal: automate 60% of tickets; if a model already does 30%, you have less to do than starting from zero.
- **Goals can change after evaluation**: you may find the cost of reaching the threshold is more than the return, and drop the project.
- **The last mile:** a demo can take a weekend; a product takes months or years. UltraChat (2023): "0 to 60 is easy, 60 to 100 is exceedingly challenging." LinkedIn reached 80% of the experience they wanted in 1 month, then took 4 more months to get past 95%, much of it fighting product kinks and hallucinations.

### Step 4: Maintenance

Building on foundation models means riding a **bullet train** of change.

| Kind of change | Example | What to do |
|---|---|---|
| Good changes | Longer context, better outputs, **inference** (computing an output from an input) getting faster and cheaper | Still causes friction: keep running **cost-benefit** checks. You build in-house to save money, then providers halve their prices |
| Easier to adapt | Providers converge on the same API, so swapping models is easier | Each model has quirks, so prompts and data need adjusting. Have **versioning and evaluation** in place |
| Harder to adapt | **Regulation**: GDPR cost businesses an estimated $9B to comply; compute export rules can cut off your GPU supply | Watch policy risk |
| Possibly fatal | **IP** rules for models trained on other people's data are still unsettled | IP-heavy firms (game studios) hesitate to use AI |

---

## 9. The AI engineering stack

![The AI engineering stack](diagrams/ch1-ai-stack.png)

Every AI application stack has three layers. You usually **start at the top and move down as needed**.

| Layer | Components | Note |
|---|---|---|
| **Application development** | Evaluation, prompt engineering, context construction (RAG, agents), AI interface | Most action in the last two years; still changing fast |
| **Model development** | Modeling and training, dataset engineering, inference optimization, evaluation | Frameworks: PyTorch, TensorFlow, Hugging Face Transformers |
| **Infrastructure** | Model serving, compute management, data management, monitoring | Grew the least: core needs stayed the same |

**What stays the same as classic ML:** map business metrics to ML metrics, experiment systematically (now with models, prompts, retrieval algorithms and sampling variables instead of only hyperparameters), make models faster and cheaper, and keep a feedback loop with production data.

### How the work changed

| Responsibility | Traditional ML | Foundation models |
|---|---|---|
| **Modeling and training** | ML knowledge required to train from scratch | ML knowledge is **nice to have**, not a must (still useful for troubleshooting) |
| **Dataset engineering** | Mostly feature engineering on tabular data | Deduplication, tokenization, context retrieval, quality control (remove sensitive and toxic data). Annotating open-ended outputs is much harder |
| **Inference optimization** | Important | **Even more important** |
| **AI interface** | Less important | Important |
| **Prompt engineering** | Not applicable | Important |
| **Evaluation** | Important | **More important** |

With traditional ML, model quality was the differentiator. When everyone uses the same models, **differentiation comes from the application layer**.

**A closer look at key pieces:**

| Component | Why it matters in AI engineering |
|---|---|
| **Evaluation** | Mitigates risks and uncovers opportunities. Needed to pick models, track progress, decide if an app is ready to ship, and find issues in production. Harder because outputs are open-ended (no single ground truth for a chatbot) and because so many adaptation techniques exist |
| **Prompt engineering and context** | Gets the behavior you want from the input alone. Not just instructions: also the **context and tools** the model needs, and memory for long tasks. Reduces **hallucination** (the model making things up) |
| **AI interface** | Standalone web, desktop and mobile apps; browser extensions; bots in Slack, Discord, WhatsApp; plug-ins via product APIs (VSCode, Shopify, Microsoft 365). Also voice and embodied (AR/VR). Chat makes feedback easy to give but hard to extract |
| **Dataset engineering** | Curating, generating and annotating data. Many argue data will be the main differentiator now that models are commodities. Data needs: from scratch > finetuning > prompting |
| **Inference optimization** | Making models **faster and cheaper**. Autoregressive models generate one token at a time: at 10 ms per token, 100 tokens take 1 second, while users expect about 100 ms from internet apps |

**Why evaluation is tricky, the Gemini example:** Google reported Gemini Ultra beating GPT-4 on the MMLU benchmark, but Gemini was tested with **CoT@32** (32 examples) while GPT-4 got **5 examples**. With 5 examples each, GPT-4 won:

| | Gemini Ultra | GPT-4 |
|---|---|---|
| 5-shot | 83.7% | **86.4%** |
| CoT@32 | **90.04%** | 87.29% |

Same model, different prompt: Gemini Ultra went from 83.7% to 90.04%. Prompts matter, and comparisons must use the same setup.

> **Hallucination preview:** autoregressive models condition each token on the tokens before it. If an early token is made up, later tokens build on it. More in Chapter 2.

---

## 10. How the workflow changed

![ML engineering vs AI engineering workflow](diagrams/ch1-ml-vs-ai-workflow.png)

| | ML engineering | AI engineering |
|---|---|---|
| Order | **Data → Model → Product** | **Product → Data → Model** |
| Why | You need data and a model before you can build anything | A model API lets you test the product idea first, and invest in data and models only once it shows promise |
| Who owns what | ML engineers rarely involved in product decisions | AI engineers are much more involved in building the product |

So AI engineering is closer to **full-stack** work, and full-stack engineers can turn ideas into demos, get feedback and iterate fast. ML was Python-centric; now there is growing **JavaScript** support too (LangChain.js, Transformers.js, OpenAI's Node library, Vercel's AI SDK).

---

## Quick revision

| Term | One-line meaning |
|---|---|
| Foundation model | Big general-purpose model (LLM or LMM) that you build on |
| Model as a service | Using a model through an API instead of training your own |
| Token | Unit of text the model reads and writes (≈ ¾ word for GPT-4) |
| Vocabulary | All the tokens a model can use (GPT-4: 100,256) |
| Autoregressive (causal) LM | Predicts the next token using only the past tokens |
| Completion machine | A language model completes the prompt; completions are probabilistic |
| Self-supervision | Labels come from the data itself (next-token prediction) |
| Parameters | Values the model learns in training; size of a model |
| LMM | Large multimodal model: generative, more than one modality |
| Embedding | Vector that captures meaning |
| Prompt-based vs finetuning | Adapt without vs with changing the weights |
| Pre-training / post-training / finetuning | From scratch / further training by model developers / further training by app developers |
| RAG | Retrieve relevant information and add it to the prompt |
| Crawl-Walk-Run | Humans approve all → AI talks to staff → AI talks to customers |
| Moats | Technology, distribution, data |
| TTFT / TPOT | Time to first token / time per output token |
| Last mile | Demo is easy; going from 80% to 95%+ takes most of the time |
| AI engineering stack | Application → Model → Infrastructure |

---

## Revision sheets

![Revision sheet page 1](revision/ch1-page-1.png)

![Revision sheet page 2](revision/ch1-page-2.png)

![Revision sheet page 3](revision/ch1-page-3.png)

![Revision sheet page 4](revision/ch1-page-4.png)
