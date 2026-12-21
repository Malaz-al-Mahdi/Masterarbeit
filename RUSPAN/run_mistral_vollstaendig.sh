#!/usr/bin/env bash
# =====================================================================
# Fehlende Mistral-7B-Laeufe, damit Mistral dieselben Bedingungen hat
# wie beide Llama-Groessen (Experimente vollstaendig
# oder Mistral ganz streichen).
#
# Aus RUSPAN/ heraus starten:   bash run_mistral_vollstaendig.sh A B C
# Ohne Argument laeuft nur Stufe A.
#
# Stufen:
#   A  Attention-Maske auf Beetle und SciEntsBank            10 Laeufe
#      rho 0.4 und 0.8 (Saat 114514), vollstaendig bidirektional
#      (Saaten 114514, 1, 2). Das ist die Luecke, an der der
#      Kommentar steht.
#   B  Vergleichsbedingungen auf Beetle und SciEntsBank       11 Laeufe
#      fester Klassifikationskopf (3 Saaten je Benchmark),
#      t-concat (Saat 114514), SciEntsBank ohne Rubriktext (3 Saaten)
#   C  ASAP-SAS                                                7 Laeufe
#      CONDIFF und vollstaendig bidirektional mit Saaten 1 und 2,
#      t-concat (Saat 114514), Transfer auf Beetle/SciEntsBank (Saaten 1, 2)
#
# Massstab ist, was fuer Llama-3.2-1B UND -3B vorliegt. Bedingungen, die
# nur eine Llama-Groesse hat (DIFF, t-concat mit drei Saaten, Kontext-
# Varianten, Lernrate 2e-4), sind nicht enthalten. Die Lernrate 2e-4 entfaellt
# fuer Mistral ohnehin, da 5e-5 bereits seine Referenzlernrate ist.
# =====================================================================
set -u
STUFEN="${*:-A}"
OUT="results"
LOG="logs_mistral_vollstaendig"
mkdir -p "$LOG" "$OUT"

# --- Umgebung pruefen (identisch zu run_mistral_fusion.sh) --------------
SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"; SOLL_TORCH="2.11.0"
IST=$(python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)" 2>/dev/null)
read -r IST_TORCH IST_TF IST_PEFT <<< "$IST"
echo "Umgebung: torch=$IST_TORCH transformers=$IST_TF peft=$IST_PEFT"
if [ "$IST_TF" != "$SOLL_TF" ] || [ "$IST_PEFT" != "$SOLL_PEFT" ] || [[ "$IST_TORCH" != "$SOLL_TORCH"* ]]; then
  echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT"
  [ "${ERLAUBE_ANDERE_VERSION:-0}" = "1" ] || exit 1
  echo "Warnung uebergangen (ERLAUBE_ANDERE_VERSION=1)."
fi
python -c "import torch; assert torch.cuda.is_available(), 'keine GPU'; \
assert torch.cuda.is_bf16_supported(), 'GPU kann kein bfloat16 (Ampere oder neuer noetig)'; \
print('GPU:', torch.cuda.get_device_name(0), '%.0f GB' % (torch.cuda.get_device_properties(0).total_memory/2**30))" || exit 1
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS_mistral_vollstaendig.txt"

hat() { [[ " $STUFEN " == *" $1 "* ]]; }

# --- Decoder-Konfiguration, identisch zu allen Llama- und Mistral-Laeufen
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
MISTRAL="mistralai/Mistral-7B-v0.1"
L_MISTRAL=32                   # Schichtzahl, fuer die vollstaendig bidirektionale Bedingung

lauf() {                       # lauf <skript> <name> <weitere args...>
  local skript="$1" name="$2"; shift 2
  if ls "$OUT/$name"/predictions/*metrics.json >/dev/null 2>&1; then
    echo "[uebersprungen] $name liegt bereits vor"; return
  fi
  echo "=== $name ==="
  python "scripts_asag/$skript" "$@" --save_dir "$OUT/$name" \
    2>&1 | tee "$LOG/$name.log"
  find "$OUT/$name" -type d -name "checkpoint-*" -prune -exec rm -rf {} + 2>/dev/null
}

# =====================================================================
# A  Attention-Maske auf Beetle und SciEntsBank
# ---------------------------------------------------------------------
# Bisher fuer Mistral nur rho 0.2, 0.6 und 1.0. Werte < 1 sind Anteile,
# Werte >= 1 absolute Schichtzahlen (Kapitel 4, Umrechnungsvorschrift).
# =====================================================================
if hat A; then
  for BM in beetle scientsbank; do
    for RHO in 04 08; do
      lauf train.py "${BM}_bidir${RHO}_mistral7b" \
        --benchmark "$BM" --base_model "$MISTRAL" \
        --span_fuse_type p-condiff --num_bidir_layers "0.${RHO#0}" --seed 114514 $DEC
    done
    lauf train.py "${BM}_bidirfull_mistral7b" \
      --benchmark "$BM" --base_model "$MISTRAL" \
      --span_fuse_type p-condiff --num_bidir_layers "$L_MISTRAL" --seed 114514 $DEC
    for SEED in 1 2; do
      lauf train.py "${BM}_bidirfull_mistral7b_seed${SEED}" \
        --benchmark "$BM" --base_model "$MISTRAL" \
        --span_fuse_type p-condiff --num_bidir_layers "$L_MISTRAL" --seed "$SEED" $DEC
    done
  done
fi

# =====================================================================
# B  Vergleichsbedingungen auf Beetle und SciEntsBank
# ---------------------------------------------------------------------
# Fester Klassifikationskopf = p-only (wie seqclass bei Llama).
# Ohne Rubriktext = p-only mit drop_all_rubrics (bei Llama auf
# SciEntsBank fuer beide Groessen, auf Beetle nur fuer 1B).
# =====================================================================
if hat B; then
  for BM in beetle scientsbank; do
    lauf train.py "${BM}_seqclass_mistral7b" \
      --benchmark "$BM" --base_model "$MISTRAL" \
      --span_fuse_type p-only --seed 114514 $DEC
    for SEED in 1 2; do
      lauf train.py "${BM}_seqclass_mistral7b_seed${SEED}" \
        --benchmark "$BM" --base_model "$MISTRAL" \
        --span_fuse_type p-only --seed "$SEED" $DEC
    done
    lauf train.py "${BM}_tconcat_mistral7b" \
      --benchmark "$BM" --base_model "$MISTRAL" \
      --span_fuse_type t-concat --seed 114514 $DEC
  done
  lauf train.py "scientsbank_seqclass_norub_mistral7b" \
    --benchmark scientsbank --base_model "$MISTRAL" \
    --span_fuse_type p-only --drop_all_rubrics True --seed 114514 $DEC
  for SEED in 1 2; do
    lauf train.py "scientsbank_seqclass_norub_mistral7b_seed${SEED}" \
      --benchmark scientsbank --base_model "$MISTRAL" \
      --span_fuse_type p-only --drop_all_rubrics True --seed "$SEED" $DEC
  done
fi

# =====================================================================
# C  ASAP-SAS
# ---------------------------------------------------------------------
# Transfer: nur auf ASAP-SAS trainieren und validieren, dann ohne
# Nachtraining auf Beetle und SciEntsBank testen (wie bei Llama).
# =====================================================================
if hat C; then
  for SEED in 1 2; do
    lauf train.py "asap_condiff_mistral7b_seed${SEED}" \
      --benchmark asap_sas --base_model "$MISTRAL" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC
    lauf train.py "asap_sas_bidirfull_mistral7b_seed${SEED}" \
      --benchmark asap_sas --base_model "$MISTRAL" \
      --span_fuse_type p-condiff --num_bidir_layers "$L_MISTRAL" --seed "$SEED" $DEC
    lauf train_multi.py "transfer_asap_condiff_mistral7b_seed${SEED}" \
      --train_tasks asap_sas --eval_tasks asap_sas --test_tasks beetle scientsbank \
      --base_model "$MISTRAL" --span_fuse_type p-condiff --seed "$SEED" $DEC
  done
  lauf train.py "asap_sas_tconcat_mistral7b" \
    --benchmark asap_sas --base_model "$MISTRAL" \
    --span_fuse_type t-concat --seed 114514 $DEC
fi

echo
echo "Fertig. Ergebnisse in $OUT/, Protokolle in $LOG/."
echo "Danach einpacken:  tar -czf results_mistral_vollstaendig.tar.gz \\"
echo "    \$(cd $OUT && ls -d *mistral7b*/predictions/.. 2>/dev/null | sort -u)"
