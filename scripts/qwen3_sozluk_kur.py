"""ggml-vocab-qwen2.gguf (llama.cpp deposundaki gerçek Qwen2 sözlüğü) + Qwen3'ün eklediği özel tokenlar -> tokenizer.json.
Yalnız çevrimdışı test için (gerçek Qwen3 tokenizer.json indirilemediğinde; q3moe_dogrula.py --sozluk).
Kullanım: python scripts/qwen3_sozluk_kur.py LLAMA_DIZINI CIKIS_DIZINI
Denetim: llama.cpp'nin models/ggml-vocab-qwen2.gguf.inp/.out test vektörleri HF tokenizers ile 47/47 aynı çıktı."""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/gguf-py")
import gguf
r = gguf.GGUFReader(sys.argv[1] + "/models/ggml-vocab-qwen2.gguf")
toks = r.fields["tokenizer.ggml.tokens"].contents()
merges = r.fields["tokenizer.ggml.merges"].contents()
N = 151643
vocab = {toks[i]: i for i in range(N)}
EK = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
      "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
      "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
      "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
      "<think>", "</think>"]
added = [{"id": N + i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
          "special": t.startswith("<|")} for i, t in enumerate(EK)]
regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
      "normalizer": {"type": "NFC"},
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
          {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False},
          {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
      "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
      "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
      "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                "vocab": vocab, "merges": [m.split(" ") for m in merges]}}
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
(out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False))
dec = {str(a["id"]): {k: a[k] for k in ("content", "lstrip", "normalized", "rstrip", "single_word", "special")} for a in added}
tc = {"add_bos_token": False, "add_prefix_space": False, "added_tokens_decoder": dec, "bos_token": None,
      "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "errors": "replace", "model_max_length": 131072,
      "split_special_tokens": False, "tokenizer_class": "Qwen2Tokenizer", "unk_token": None,
      "chat_template": "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"}
(out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False, indent=1))
print("tamam", len(vocab), len(merges), len(added))
