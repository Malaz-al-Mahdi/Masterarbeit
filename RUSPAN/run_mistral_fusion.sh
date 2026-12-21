#!/usr/bin/env bash
# =====================================================================
# Fehlende Mistral-7B-Laeufe fuer den Fusionsvergleich (Kommentar K2).
#
# Aus RUSPAN/ heraus starten:   bash run_mistral_fusion.sh A B
# Ohne Argument laeuft nur Stufe A.
#
# Stufen:
#   A  CONCAT und GATE, Saat 114514         4 Laeufe   PFLICHT
#   B  CONDIFF, CONCAT, GATE, Saaten 1, 2  12 Laeufe   fuer Drei-Saat-Mittel
#
# Vorhanden sind auf Beetle und SciEntsBank nur:
#   beetle_condiff_mistral7b, scientsbank_condiff_mistral7b (Saat 114514)
# =====================================================================
set -u
STUFEN="${*:-A}"
OUT="results"
LOG="logs_mistral_fusion"
mkdir -p "$LOG" "$OUT"

# --- Umgebung pruefen ---------------------------------------------------
# Identisch zu run_offene_trainings.sh: Die Drei-Saat-Gruppen der Arbeit
# liefen unter transformers 4.57.6; ein Versionswechsel kann bis zu
# 0,060 QWK ausmachen (Abschnitt Rauschgrenze).
# Nur bewusst uebergehen mit:  ERLAUBE_ANDERE_VERSION=1 bash run_mistral_fusion.sh ...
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
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS_mistral.txt"

hat() { [[ " $STUFEN " == *" $1 "* ]]; }

# --- Decoder-Konfiguration, identisch zu den Llama-Laeufen --------------
# (Tabelle Trainingskonfiguration in Kapitel 4; lr 5e-5 ist zugleich die
# Referenzlernrate fuer 7B-Modelle.)
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
MISTRAL="mistralai/Mistral-7B-v0.1"

lauf() {                       # lauf <name> <weitere args...>
  local name="$1"; shift
  if [ -f "$OUT/$name/predictions/test_ua_metrics.json" ]; then
    echo "[uebersprungen] $name liegt bereits vor"; return
  fi
  echo "=== $name ==="
  python scripts_asag/train.py "$@" --save_dir "$OUT/$name" \
    2>&1 | tee "$LOG/$name.log"
}

# =====================================================================
# A  CONCAT und GATE bei Saat 114514
# ---------------------------------------------------------------------
# Schliesst die Luecke aus K2: Auf ASAP-SAS liegen fuer Mistral alle drei
# Fusionen vor, auf Beetle und SciEntsBank nur CONDIFF.
# =====================================================================
if hat A; then
  for BM in beetle scientsbank; do
    for FT in concat gate; do
      lauf "${BM}_${FT}_mistral7b" \
        --benchmark "$BM" --base_model "$MISTRAL" \
        --span_fuse_type "p-${FT}" --seed 114514 $DEC
    done
  done
fi

# =====================================================================
# B  Saaten 1 und 2 fuer alle drei Fusionen
# ---------------------------------------------------------------------
# Die Fusionsauswertung (Rauschgrenze, Tabelle fusion-vs-noise) beruht bei
# Llama auf Mittelwerten ueber drei Saaten. Erst mit B geht Mistral
# gleichberechtigt in diesen Vergleich ein.
# =====================================================================
if hat B; then
  for BM in beetle scientsbank; do
    for FT in condiff concat gate; do
      for SEED in 1 2; do
        lauf "${BM}_${FT}_mistral7b_seed${SEED}" \
          --benchmark "$BM" --base_model "$MISTRAL" \
          --span_fuse_type "p-${FT}" --seed "$SEED" $DEC
      done
    done
  done
fi

echo
echo "Fertig. Ergebnisse in $OUT/, Protokolle in $LOG/."
echo "Danach einpacken:  tar -czf results_mistral.tar.gz \\"
echo "    \$(cd $OUT && ls -d *mistral7b*/predictions/.. 2>/dev/null | sort -u)"
