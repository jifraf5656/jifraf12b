#!/usr/bin/env bash
# JIFRAF-2B sohbet SFT hattının CPU'da uçtan uca denemesi (yerine geçen küçük veri ve küçük model ile).
#
# Gerekenler (ortam değişkeni):
#   MT    : MaxText kökü (commit 4b5b24c; bu betik yamayı kendisi uygular)
#   MTV   : MaxText sanal ortamı (jax[cpu] 0.12.1, orbax-checkpoint 0.12.13; torch gerekmez)
#   TPY   : torch + transformers + peft + sentencepiece + pyarrow olan python (değerlendirme ve LoRA)
#   DUET  : messages biçimli jsonl klasörü (yerine geçen sohbet verisi kaynağı), ör. /mnt/project-files/jifraf-duet
#   KOK   : çalışma klasörü (varsayılan /tmp/sft_uctan_uca)
#
# Akış: yerine geçen veri + küçük tohum -> faz 1 benzeri kısa ön eğitim (sentetik veri, 6 adım) -> sahte Kaggle girdisi
#       -> TPU defteri (MaxText SFT, CPU kipinde) -> T4 defteri (LoRA, CPU kipinde). Her defter kendi değerlendirmesini yapar.
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
: "${MT:?MaxText kökü}" "${MTV:?MaxText ortamı}" "${TPY:?torch python}" "${DUET:?duet klasörü}"
KOK="${KOK:-/tmp/sft_uctan_uca}"
MTPY="$MTV/bin/python"
rm -rf "$KOK"; mkdir -p "$KOK"

"$MTPY" "$R/sohbet/maxtext_yama.py" "$MT"
"$TPY" "$R/sohbet/cpu_deneme/yerine_gecen.py" --duet "$DUET" --out "$KOK/deneme"
D="$KOK/deneme"
JAX_PLATFORMS=cpu "$MTPY" "$R/scripts/hf2mt.py" "$D/tohum_hf" "$D/tohum_mt" "$D/tohum_hf/logit_bias.npy"

# faz 1 yerine: tohumdan 6 adımlık ön eğitim (sentetik veri), kayıtlar 0, 3, 5
JAX_PLATFORMS=cpu "$MTPY" -u -m maxtext.trainers.pre_train.train "$MT/src/maxtext/configs/base.yml" \
  model_name=qwen3-0.6b vocab_size=3000 logits_via_embedding=false override_model_config=True scan_layers=true \
  base_emb_dim=64 base_num_query_heads=4 base_num_kv_heads=2 base_mlp_dim=192 base_num_decoder_layers=2 head_dim=16 \
  hardware=cpu run_name=faz1 base_output_directory="$D/run" steps=6 dataset_type=synthetic \
  tokenizer_type=sentencepiece tokenizer_path="$D/tok/tok_64k.model" max_target_length=128 per_device_batch_size=2 \
  opt_type=muon muon_consistent_rms=0.2 learning_rate=1e-4 load_parameters_path="$D/tohum_mt/0/items" \
  enable_checkpointing=true checkpoint_period=3 enable_tensorboard=false remat_policy=full skip_jax_distributed_system=True \
  > "$KOK/faz1.log" 2>&1
ls "$D/run/faz1/checkpoints"

# Kaggle girdisi düzeni
G="$KOK/girdi"
mkdir -p "$G/jifraf2b-sft-tr-veri" "$G/jifraf2b-faz1/run/faz1" "$G/jifraf2b-hazirlik"
cp "$D/veri/"*.jsonl "$G/jifraf2b-sft-tr-veri/"
cp -r "$D/run/faz1/checkpoints" "$G/jifraf2b-faz1/run/faz1/"
cp -r "$D/tohum_hf" "$G/jifraf2b-hazirlik/"

( cd "$R" && python3 sohbet/kaggle/paketle.py )

# TPU defteri (MaxText SFT), CPU kipinde: global 16 dizi x 512, 3 epoch
mkdir -p "$KOK/tpu"
JIFRAF_CPU_DENEME=1 JIFRAF_KOK="$KOK/tpu" JIFRAF_GIRDI="$G" JIFRAF_MT="$MT" JIFRAF_MTV="$MTV" JIFRAF_TPY="$TPY" \
JIFRAF_SFT_GLOBAL=16 JIFRAF_AZAMI_YENI=64 python3 "$R/kaggle/jifraf2b_sft.py" 2>&1 | tee "$KOK/tpu.log" | grep -E '^\[(veri|sft|egit|adım|özet|bitti)\]|Completed eval after'

# T4 defteri (LoRA), CPU kipinde: 20 adım
mkdir -p "$KOK/t4"
JIFRAF_CPU_DENEME=1 JIFRAF_KOK="$KOK/t4" JIFRAF_GIRDI="$G" JIFRAF_JPY="$MTPY" JIFRAF_LORA_ADIM=20 JIFRAF_AZAMI_YENI=64 \
"$TPY" "$R/kaggle/jifraf2b_sft_t4.py" 2>&1 | tee "$KOK/t4.log" | grep -E '^\[(lora|özet|bitti)\]'

echo "Çıktılar: $KOK/tpu/sft_cikti  $KOK/t4/sft_lora_cikti"
