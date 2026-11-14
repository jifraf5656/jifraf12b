# jifraf12b

JIFRAF-12B is an independent research project: a from-scratch, Turkish-first and English mixture-of-experts (MoE) language model (12B parameters in total, about 2B active) designed to run in roughly 4-8 GB of memory.

**Research question.** Can we train the experts with 2-bit quantization-aware training, and combine this with document-level routing locality and expert paging, so that a 12B model fits consumer hardware without losing quality?

## Design

24 layers (4 dense, 20 MoE), 64 fine-grained experts per MoE layer (top-4 plus a shared expert); experts hold about 89% of the parameters. An early-exit head enables self-speculative decoding, and a typed decision head and safety layer are built into the architecture.

## Results so far (80M-parameter prototype, free Kaggle T4 GPUs)

At 16,000 steps the validation loss is 3.697 for the full-precision baseline and 3.753 for the model whose experts are trained with 2-bit QAT (+0.056). Post-training 2-bit quantization of the baseline is much worse (about +0.65 loss). Self-speculative decoding with the early-exit head gives an estimated 1.45-1.68x speedup.

Open question: routing locality does not emerge on its own yet (about 35% of experts cover 90% of traffic). A locality-loss experiment is in progress.

These are small-scale results. The 500M-scale validation and the full 12B training are planned and depend on compute access.

## Status

Code is not published yet; it will be released together with a technical report.
