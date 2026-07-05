# TIL-AI 2026 Finals — BenBotV3

Code for our team's (**NeuralNetanyahwork**, later censored to **BenBotV3**) entry to Today I Learned AI at BrainHack 2026, organised by AngelHack and DSTA. We placed 5th in the advanced track and were one of two winning teams in the surprise challenge.

For the full write-up, the world of Clairos, and how each solution actually got built, see [til2026.mdx](til2026.mdx).

## Layout

| Folder | Task | Final result |
|---|---|---|
| [`ae_final/advshp_ffh3x`](ae_final/advshp_ffh3x) | Autonomous Exploration — 6-player Bomberman-style arena | **0.71** real leaderboard (rule-based planner + adversarial safety-net search) |
| [`asr_final`](asr_final) | Automatic Speech Recognition — English/Malay/Tamil/Chinese | **87.1%** accuracy, 77.8% speed score |
| [`cv_final`](cv_final) | Computer Vision — land/air/sea vehicle detection | **~0.49** blind mAP50-95 (WBF ensemble) |
| [`nlp_final`](nlp_final) | NLP — retrieval-augmented QA over a private corpus | **0.893** on the grader |
| [`surprise`](surprise) | Surprise challenge — free-for-all economy/strategy game | One of two winning teams |

Each folder is a self-contained service (`Dockerfile` + `requirements.txt`), matching the challenge's per-task container format.

## Model weights

Model weights and training checkpoints are **not** included in this repo (the ASR CT2 checkpoint alone is ~1.6GB, well past what a plain git repo should carry). Each service's `Dockerfile` documents where it expects weights to live if you want to reproduce a container locally; you'll need to either retrain from the recipes described in `til2026.mdx` or source the weights separately.

## Quick facts

- **AE**: rule-based EV planner (no RL at inference) with a cluster-harvest bomb-routing override and a short adversarial BFS safety net bolted on at the end.
- **ASR**: `whisper-large-v3-turbo` full fine-tune on TIL + FLEURS data, served via faster-whisper/CT2 with adaptive per-language windowing.
- **CV**: WBF ensemble of two YOLO variants trained with RFS oversampling and offline noise augmentation, served via TensorRT FP16.
- **NLP**: pure BM25 (`bm25s`) plus a dual doc-level/chunk-level index, lexical augmentation, and regex heuristics — no embedding model, reranker, or LLM at inference.
- **Surprise**: deterministic, survival-first rule-based agent with an optional bounded LLM layer for diplomacy chat only.
