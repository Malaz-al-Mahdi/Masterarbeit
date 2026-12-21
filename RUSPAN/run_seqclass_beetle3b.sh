#!/usr/bin/env bash
# =====================================================================
# Fester Klassifikationskopf auf Llama-3.2-3B, Beetle, Saaten 1 und 2.
#
# Aus RUSPAN/ heraus starten:   bash run_seqclass_beetle3b.sh
#
# Grund: Fuer den Vergleich Span-Alignment gegen festen Kopf (RQ1,
# Tabelle tab:rq1) liegt auf Beetle mit Llama-3.2-3B nur der Lauf mit
# Saat 114514 vor (results/beetle/llama3b/beetle_seqclass_llama3b).
# Mit diesen zwei Laeufen entsteht eine Drei-Saat-Gruppe, die neben
# CONDIFF (Llama-3.2-3B, drei Saaten) gestellt werden kann.
# Konfiguration identisch zum vorhandenen Lauf: p-only, mit Rubriktexten,
# ohne Aufgabenkontext, kausal.
# =====================================================================
set -u
OUT="results"
LOG="logs_seqclass_beetle3b"
mkdir -p "$LOG" "$OUT"

# --- Umgebung pruefen (wie run_offene_trainings.sh) ---------------------
SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"; SOLL_TORCH="2.11.0"
IST=$(python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)" 2>/dev/null)
read -r IST_TORCH IST_TF IST_PEFT <<< "$IST"
echo "Umgebung: torch=$IST_TORCH transformers=$IST_TF peft=$IST_PEFT"
if [ "$IST_TF" != "$SOLL_TF" ] || [ "$IST_PEFT" != "$SOLL_PEFT" ] || [[ "$IST_TORCH" != "$SOLL_TORCH"* ]]; then
  echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT"
  [ "${ERLAUBE_ANDERE_VERSION:-0}" = "1" ] || exit 1
  echo "Warnung uebergangen (ERLAUBE_ANDERE_VERSION=1)."
fi
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS_seqclass_beetle3b.txt"

DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"

for SEED in 1 2; do
  NAME="beetle_seqclass_llama3b_seed${SEED}"
  if [ -f "$OUT/$NAME/predictions/test_ua_metrics.json" ]; then
    echo "[uebersprungen] $NAME liegt bereits vor"; continue
  fi
  echo "=== $NAME ==="
  python scripts_asag/train.py --benchmark beetle \
    --base_model meta-llama/Llama-3.2-3B --span_fuse_type p-only \
    --seed "$SEED" $DEC --save_dir "$OUT/$NAME" 2>&1 | tee "$LOG/$NAME.log"
done

echo "Fertig. Ergebnisse nach results/beetle/llama3b/ kopieren."
