# The Signal Desk

A research-paper classifier that reads a raw arXiv abstract, predicts its subject area, and reports how well it holds up when the data changes.

**Live demo:** https://huggingface.co/spaces/huggingfacingjoining/signal-desk-demo

**Model on the Hub:** https://huggingface.co/huggingfacingjoining/signal-desk-classifier

## What I built

1. A dataset of arXiv abstracts that I collected myself through the arXiv API.
2. A cleaning and exploration pipeline (tokenisation, stop-word removal, duplicate check, class distribution).
3. Three models trained on the same split and compared with macro-F1:
   - A. Classical baseline: TF-IDF + Logistic Regression
   - B. RNN: Keras TextVectorization + Embedding + SimpleRNN
   - C. Fine-tuned Transformer: DistilBERT (distilbert-base-uncased)
4. A stress test on a second, time-shifted test set.
5. An error analysis of the best model.
6. A Gradio app on Hugging Face Spaces.

## Task and classes

Given an abstract, predict its primary arXiv category.

| Label | Category |
|---|---|
| cs.AI | Artificial Intelligence |
| cs.CL | Computation and Language |
| cs.CV | Computer Vision and Pattern Recognition |
| cs.LG | Machine Learning |

The label comes from the source itself (the paper's primary category). Papers whose primary category differs from the queried one are skipped.

## Data sources

| Set | Source | Period | Size |
|---|---|---|---|
| Main (train / val / test) | arXiv API via the arxiv Python package | 2022-01-01 to 2025-12-31 | 500 per class, 2,000 total |
| Shifted test | arXiv API, same classes | 2026-01-01 to 2026-11-28 | 50 per class, 200 total |

- Data was collected with my own script. No ready-made Kaggle or Hugging Face dataset was used.
- Only paper titles, abstracts, primary category and submission date are stored. No personal data (author names, emails) is collected.
- Collection follows the arXiv API Terms of Use: https://info.arxiv.org/help/api/tou.html
- Source: arXiv (https://arxiv.org). Thank you to arXiv for use of its open access interoperability.

## Cleaning and exploration

- Lower-casing, NLTK word tokenisation, removal of punctuation-only tokens.
- NLTK English stop-word removal, keeping "not", "no", "nor".
- Duplicate check by title per class.
- Class distribution is balanced by construction (500 per class).
- Split into train / test with a fixed seed (random_state=42).

| Split | Size |
|---|---|
| Train | 80% |
| Test | 20% |

## Models

| Model | Details |
|---|---|
| A. Classical baseline | TfidfVectorizer (defaults) + LogisticRegression(max_iter=1000) |
| B. RNN | TextVectorization (10k vocab, 100 tokens), Embedding(64), SimpleRNN(16), Dense(4, softmax); Adam, 5 epochs, batch 32 |
| C. Transformer | distilbert-base-uncased, max length 256, lr 2e-5, batch 8, 3 epochs, Hugging Face Trainer |

All three models are trained on the same training split.

## Results

### Macro-F1: original test set vs shifted test set

| Model | Original test | Shifted test (2026) | Change |
|---|---|---|---|
| A. TF-IDF + LogReg | 0.660 | 0.914 | +0.254 |
| B. RNN | 0.380 | 0.905 | +0.524 |
| C. DistilBERT | 0.684 | 0.725 | +0.041 |

### Stress test discussion

No model dropped on the shifted set: all three scored higher than on the original test, the opposite of what a distribution shift should produce.

- The RNN changed most (0.380 to 0.905), then TF-IDF + LogReg (0.660 to 0.914). DistilBERT changed least (0.684 to 0.725) and is now the lowest scorer, the reverse of the original ranking.
- Probable cause, to be verified: the shifted set is not independent of the training data. The 2026 papers may overlap with the 2022 to 2025 training set, and DistilBERT was scored on raw abstracts on the shifted set but trained on cleaned text.
- So this table cannot yet show which model is most robust to drift.

## Error analysis

The 10 misclassified shifted-set examples from the best model, each with a one-line guess for why it failed, are in the notebook (final section). Common patterns:

The errors are from the best model on the shifted set (TF-IDF + LogReg). Most sit on the boundaries between cs.AI, cs.CL and cs.LG: 4 of the 10 abstracts are about LLMs, whose vocabulary is shared across cs.AI and cs.CL, and the rest are application or methods papers with little class-specific wording. The guesses below come from the truncated abstracts and should be checked against the full text.

| # | Abstract starts with | True | Predicted | Likely reason |
|---|---|---|---|---|
| 1 | llm agents increasingly rely external memory | cs.AI | cs.CL | LLM-heavy wording pulls it toward language-model papers, though the topic is agents. |
| 13 | aviation accident narratives contain safety knowledge | cs.AI | cs.CL | Text-mining of narratives looks like an NLP paper; the safety-knowledge angle is the AI part. |
| 23 | providers watermark outputs large language models | cs.AI | cs.CL | "large language models" and "outputs" are strong cs.CL cues. |
| 30 | automated decision systems learned policies | cs.AI | cs.LG | "Learned policies" is common ML vocabulary, and AI vs ML is a blurry boundary. |
| 44 | optimizing indoor climate systems | cs.AI | cs.LG | Application-domain paper with generic optimization words, so it falls to the biggest generic class. |
| 49 | cart follow reference trajectory cargo floats | cs.AI | cs.CV | Control/robotics vocabulary is rare in training; the model guessed the nearest class. |
| 60 | fully online on-policy distillation | cs.CL | cs.AI | RL/training-method terms ("policy", "distillation") are not language-specific. |
| 62 | poetry-to-video generation | cs.CL | cs.CV | Genuinely multimodal: "video generation" outweighs "poetry". |
| 84 | llm-based interactive learner simulators | cs.CL | cs.AI | Simulator and agent wording reads as AI, though the work is language-based. |
| 93 | large language models llms shown strong performance | cs.CL | cs.AI | Generic opening sentence with no distinguishing words; LLM terms are shared by both classes. |

## Live demo

The Gradio app (app.py) loads the fine-tuned model from the Hub and returns the top 3 predicted classes with confidence.

1. Paste an abstract into the text box.
2. Read the top-3 categories and their probabilities.

The model repo is read with a Space secret named HF_token.

## Repository structure

```
.
├── NLP_Project.ipynb
├── app.py
├── requirements.txt
├── data/
│   ├── signal_desk_main.csv
│   └── signal_desk_shifted_main.csv
└── README.md
```

## How to run

Notebook (Colab or Kaggle, a free GPU is enough):

```
pip install arxiv pandas datasets transformers scikit-learn tensorflow nltk torch
```

1. Open NLP_Project.ipynb and run all cells. Data collection takes a few minutes because of arXiv rate limits.
2. Or skip collection and load the CSVs in data/.

Gradio app locally:

```
pip install -r requirements.txt
export HF_TOKEN=<your_token>
python app.py
```

Then open http://localhost:7860.

## Limitations

- Only 4 closely related computer-science categories, so labels overlap.
- Small dataset (2,000 texts), so scores have noticeable variance.
- The shifted set covers a different time period of the same source, not a different source.
- Only the primary category is used as the label, even though many papers are cross-listed.

## Acknowledgements

- Data: arXiv (https://arxiv.org)
- Tooling: Hugging Face Transformers, Datasets and Spaces; Gradio; scikit-learn; TensorFlow/Keras; NLTK
