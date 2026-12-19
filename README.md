# JIFRAF: open, Turkish-first language models

JIFRAF is an independent research project building an open, Turkish-first and English language model family, trained so far on free Kaggle TPU v5e-8 time. Weights, the tokenizer and data recipes will be released under Apache-2.0 together with a technical report.

## Where the code is

The current training code is on the [`tpu-2b`](https://github.com/jifraf5656/jifraf12b/tree/tpu-2b) branch:

- `kaggle/`: Kaggle notebooks (with `.py` versions) for data preparation (`hazirlik`), Phase 1 training (`tpu`), evaluation (`deger`), Phase 2 MoE upcycling and training (`faz2`), fresh data (`taze`) and quantization (`nicem`). The Python package and scripts are embedded in each notebook as a zipped archive.
- `raporlar/faz2_moe_plan.md`: the Phase 2 design (Turkish).

## JIFRAF-2B

**Phase 1 (done):** continued pre-training of Qwen3-0.6B on 3B tokens (Turkish web, English educational, math, code) with MaxText, Muon and a WSD schedule, using a custom 64K-vocabulary Turkish-English tokenizer.

| Benchmark (Turkish) | Qwen3-0.6B base | JIFRAF Phase 1 |
|---|---|---|
| XCOPA-tr | 0.558 | **0.616** (+0.058, paired bootstrap 95% CI [0.014, 0.100]) |
| Belebele-tr | 0.384 | 0.384 |
| Answer-format compliance | 0.903 | **0.981** |

**Phase 2 (in progress):** upcycling the dense model into a fine-grained MoE: 64 experts x 384, top-8, Drop-Upcycling, about 2.4B total and 0.57B active parameters. The design targets 6B tokens; the current run on free TPU time stops at about 4B tokens (15,210 steps) because of the weekly quota. The data mix includes 1.5B fresh tokens.

## Earlier work: JIFRAF-12B prototype

An 80M-parameter MoE prototype on Kaggle T4 GPUs tested 2-bit quantization-aware training of the experts: +0.056 validation loss against full precision at 16,000 steps, against about +0.65 for post-training 2-bit quantization. Later runs moved the expert recipe to 3-bit weights with 8-bit activations. A larger model remains the long-term goal and depends on compute access.
