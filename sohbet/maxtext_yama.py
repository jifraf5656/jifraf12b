"""MaxText (4b5b24c) yamaları, idempotent. Kullanım: python maxtext_yama.py MAXTEXT_KOK

1) logits_dense bias (faz 1 ile aynı yama; tohumun logit bias'ı).
2) Ön-belirteçlenmiş, maskesi hazır SFT: use_sft=true + tokenize_train_data=false + train_data_columns=['inputs','targets']
   olduğunda sohbet şablonu ve SFTPromptMasking atlanır; satırlar doğrudan paketlenir (first_fit), kaydırılır ve
   hedefi maske kimliğine eşit konumlar kayıptan çıkar (ShiftData). Maske kimliği JIFRAF_SFT_MASKE ortam
   değişkeninden gelir (hazirla_sft.py meta.json "maske"); MaxText'in SentencePiece pad_id'si -1 olabildiği için
   tokenizer'a bırakılmaz.
   Ayrıca değerlendirme yineleyicisi global_batch_size_to_load_eval kullanır (özgün kod gradyan biriktirme dahil
   eğitim boyutunu kullanıyordu; ga>1 iken doğrulama kümesinin bir kısmı atlanıyordu).
"""
import os
import sys

ISARET = "# JIFRAF ön-belirteçlenmiş SFT"
ISARET2 = "# JIFRAF SFT eval toplu boyutu"


def yama_bias(mt):
    p = os.path.join(mt, "src/maxtext/layers/nnx_decoders.py")
    s = open(p).read()
    a = "self.logits_dense = linears.DenseGeneral(\n"
    if "use_bias=True,  # JIFRAF" in s:
        return "bias: zaten var"
    assert s.count(a) == 1, "maxtext bias yama noktası bulunamadı"
    open(p, "w").write(s.replace(a, a + "          use_bias=True,  # JIFRAF logit bias\n"))
    return "bias: eklendi"


def yama_sft(mt):
    p = os.path.join(mt, "src/maxtext/input_pipeline/grain_data_processing.py")
    s = open(p).read()
    if ISARET2 in s:
        return "sft: zaten var"
    if ISARET in s:
        raise SystemExit("[maxtext_yama] eski sürüm yama bulundu; MaxText'i temiz kurup yeniden çalıştırın")
    a = ('  """Use grain pipeline to pre-process the dataset and return iterators for sft fine-tuning"""\n'
         "  dataset = data_processing_utils.parse_and_keep_features(dataset, config, data_columns, tokenize)\n")
    assert s.count(a) == 1, "maxtext sft yama noktası bulunamadı"
    ek = (
        f"  if not tokenize and tuple(data_columns) == ('inputs', 'targets'):  {ISARET}\n"
        "    dataset = data_processing_utils.parse_and_keep_features(dataset, config, list(data_columns), tokenize)\n"
        "    tokenizer_model, _ = data_processing_utils.get_tokenizer_and_pad_id(config, add_bos=False, add_eos=False)\n"
        "    pad_id = int(os.environ['JIFRAF_SFT_MASKE'])\n"
        "    if jifraf_eval:\n"
        "      batch_size = config.global_batch_size_to_load_eval // jax.process_count()\n"
        "    else:\n"
        "      batch_size = data_processing_utils.get_local_batch_size(config)\n"
        "    dataset = data_processing_utils.format_and_batch(dataset, config, batch_size, pad_id, ('inputs', 'targets'),\n"
        "                                                     tokenizer_model)\n"
        "    return data_processing_utils.apply_multiprocessing_and_prefetch(\n"
        "        dataset, config, grain_worker_count, grain_per_worker_buffer_size)\n"
    )
    yeni = a.replace("  dataset = data_processing_utils.parse_and_keep_features", ek + "  dataset = data_processing_utils.parse_and_keep_features")
    s = s.replace(a, yeni)
    # imza: değerlendirme hattını ayırt eden bayrak
    b = ("def sft_preprocessing_pipeline(\n    dataset,\n    config,\n    data_columns,\n    tokenize,\n"
         "    grain_worker_count,\n    grain_per_worker_buffer_size,\n):\n")
    assert s.count(b) == 1, "maxtext sft imza noktası bulunamadı"
    s = s.replace(b, b.replace("    grain_per_worker_buffer_size,\n):", "    grain_per_worker_buffer_size,\n    jifraf_eval=False,\n):"))
    # değerlendirme yineleyicisi kendi (biriktirmesiz) toplu boyutunu kullansın; özgün kod eğitim boyutunu
    # (gradient_accumulation dahil) kullandığından ga>1 iken doğrulama verisinin bir kısmı atlanıyordu.
    c = "  preprocessing_fn = functools.partial(\n      pipeline_fn,\n      **eval_preprocessing_fn_kwargs,\n"
    assert s.count(c) == 1, "maxtext eval yama noktası bulunamadı"
    s = s.replace(c, f"  if pipeline_fn is sft_preprocessing_pipeline:  {ISARET2}\n"
                     "    pipeline_fn = functools.partial(pipeline_fn, jifraf_eval=True)\n" + c)
    if "\nimport os\n" not in s:
        s = s.replace("\nimport functools\n", "\nimport functools\nimport os\n", 1)
    assert "\nimport os\n" in s and "\nimport jax\n" in s
    open(p, "w").write(s)
    return "sft: eklendi"


if __name__ == "__main__":
    mt = sys.argv[1]
    print("[maxtext_yama]", yama_bias(mt), "|", yama_sft(mt), flush=True)
