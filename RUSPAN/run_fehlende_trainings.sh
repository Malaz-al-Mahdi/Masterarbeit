#!/usr/bin/env bash
# =====================================================================
# Fehlende Trainings nach der Besprechung der offenen Punkte (Okt. 2026).
# Reihenfolge wie besprochen:
#   A  Stance Detection mit Llama-3.2-3B (RQ3)                    9 Laeufe
#   B  Transfer umgekehrt: Beetle/SciEntsBank -> ASAP-SAS, 1B     6 Laeufe
#   C  Lernrate 2e-4 mit drei Saaten fuer den Groessenvergleich    6 Laeufe
#   D  Mistral-7B, vollstaendig bidirektional auf ASAP-SAS         2 Laeufe
#
# Start in /workspace/Jolssen:
#   setsid nohup bash run_fehlende_trainings.sh A B C D > training_log_fehlend.txt 2>&1 &
# Ohne Argument laufen alle Stufen. Fertige Laeufe werden uebersprungen.
# Nach jedem Lauf wird /workspace/results_light_fehlend.zip neu gepackt.
#
# Vorher pruefen: asag_benchmarks/stance/ und der Stance-Eintrag in
# scripts_asag/data_processing/benchmark_meta.py liegen auf dem Server.
# =====================================================================
set -u
cd /workspace/Jolssen
export HF_ENDPOINT=https://huggingface.co
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STUFEN="${*:-A B C D}"
OUT=results
LOG=logs_fehlend
ZIP=results_light_fehlend
mkdir -p "$OUT" "$LOG"

# --- Umgebung pruefen (identisch zu allen bisherigen Nachtrainings) --------
SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"; SOLL_TORCH="2.11.0"
IST=$(python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)" 2>/dev/null)
read -r IST_TORCH IST_TF IST_PEFT <<< "$IST"
echo "Umgebung: torch=$IST_TORCH transformers=$IST_TF peft=$IST_PEFT"
if [ "$IST_TF" != "$SOLL_TF" ] || [ "$IST_PEFT" != "$SOLL_PEFT" ] || [[ "$IST_TORCH" != "$SOLL_TORCH"* ]]; then
  echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT"; exit 1
fi
python -c "import torch; assert torch.cuda.is_available(), 'keine GPU'; \
assert torch.cuda.is_bf16_supported(), 'GPU kann kein bfloat16'; \
print('GPU:', torch.cuda.get_device_name(0), '%.0f GB' % (torch.cuda.get_device_properties(0).total_memory/2**30))" || exit 1
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS_fehlend.txt"
if [[ " $STUFEN " == *" A "* ]] && [ ! -f asag_benchmarks/stance/train.csv ]; then
  echo "ABBRUCH: asag_benchmarks/stance/ fehlt auf dem Server"; exit 1
fi

hat() { [[ " $STUFEN " == *" $1 "* ]]; }

# --- Konfiguration, identisch zu allen bisherigen Decoder-Laeufen ----------
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
DEC_LR2="${DEC/--lr 5e-5/--lr 2e-4}"
L1="meta-llama/Llama-3.2-1B"
L3="meta-llama/Llama-3.2-3B"
MISTRAL="mistralai/Mistral-7B-v0.1"
L_MISTRAL=32

sichern() {
  rm -rf "/workspace/$ZIP" && mkdir -p "/workspace/$ZIP"
  for d in "$OUT"/*/; do
    ls "$d"predictions/*_metrics.json >/dev/null 2>&1 || continue
    n=$(basename "$d"); mkdir -p "/workspace/$ZIP/$n"
    cp -r "$d/predictions" "/workspace/$ZIP/$n/"
    cp "$d/training_args.json" "$d/adapter_config.json" "$d/config.json" "/workspace/$ZIP/$n/" 2>/dev/null
  done
  cp "$OUT"/ENVIRONMENT_VERSIONS*.txt "/workspace/$ZIP/" 2>/dev/null
  (cd /workspace && rm -f "$ZIP.zip" && python -m zipfile -c "$ZIP.zip" "$ZIP/")
  echo "--- gesichert: $(ls -d /workspace/$ZIP/*/ 2>/dev/null | wc -l) Laeufe in /workspace/$ZIP.zip ($(date +%H:%M))"
}

lauf() {                       # lauf <skript> <name> <weitere args...>
  local skript="$1" name="$2"; shift 2
  if ls "$OUT/$name"/predictions/*metrics.json >/dev/null 2>&1; then
    echo "[uebersprungen] $name liegt bereits vor"; return
  fi
  echo "=== $name === $(date +%H:%M)"
  python "scripts_asag/$skript" "$@" --save_dir "$OUT/$name" 2>&1 | tee "$LOG/$name.log" || echo "!!! FEHLER bei $name"
  find "$OUT/$name" -type d -name "checkpoint-*" -prune -exec rm -rf {} + 2>/dev/null
  sichern
}

sfx() { [ "$1" = "114514" ] && echo "" || echo "_seed$1"; }

# =====================================================================
# A  Stance Detection mit Llama-3.2-3B (wie die 1B-Laeufe zu RQ3)
#    Span-Alignment, fester Kopf mit und ohne Klassenbeschreibungen
# =====================================================================
if hat A; then
  for SEED in 114514 1 2; do
    S=$(sfx $SEED)
    lauf train.py "stance_condiff_llama3b$S" --benchmark stance --base_model "$L3" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC
    lauf train.py "stance_seqclass_llama3b$S" --benchmark stance --base_model "$L3" \
      --span_fuse_type p-only --seed "$SEED" $DEC
    lauf train.py "stance_seqclass_norub_llama3b$S" --benchmark stance --base_model "$L3" \
      --span_fuse_type p-only --drop_all_rubrics True --seed "$SEED" $DEC
  done
  echo "=== STUFE A FERTIG $(date +%H:%M) ==="
fi

# =====================================================================
# B  Transfer in umgekehrter Richtung, Llama-3.2-1B
#    Training und Validierung nur auf Beetle bzw. SciEntsBank,
#    Test ohne Nachtraining auf ASAP-SAS (drei- und vierstufig)
# =====================================================================
if hat B; then
  for SRC in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf train_multi.py "transfer_${SRC}_condiff_llama1b$(sfx $SEED)" \
        --train_tasks "$SRC" --eval_tasks "$SRC" --test_tasks asap_sas \
        --base_model "$L1" --span_fuse_type p-condiff --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE B FERTIG $(date +%H:%M) ==="
fi

# =====================================================================
# C  Lernrate 2e-4 (Referenzwert fuer die Llama-Backbones)
#    ergaenzt die vorhandenen Einzellaeufe auf drei Saaten
#    (1B auf Beetle hat bereits drei Saaten)
# =====================================================================
if hat C; then
  for SEED in 1 2; do
    lauf train.py "scientsbank_condiff_llama1b_lr2e4_seed${SEED}" --benchmark scientsbank --base_model "$L1" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC_LR2
    lauf train.py "beetle_condiff_llama3b_lr2e4_seed${SEED}" --benchmark beetle --base_model "$L3" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC_LR2
    lauf train.py "scientsbank_condiff_llama3b_lr2e4_seed${SEED}" --benchmark scientsbank --base_model "$L3" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC_LR2
  done
  echo "=== STUFE C FERTIG $(date +%H:%M) ==="
fi

# =====================================================================
# D  Mistral-7B, vollstaendig bidirektional auf ASAP-SAS, Saaten 1 und 2
#    (Saat 114514 liegt bereits vor)
# =====================================================================
if hat D; then
  for SEED in 1 2; do
    lauf train.py "asap_sas_bidirfull_mistral7b_seed${SEED}" \
      --benchmark asap_sas --base_model "$MISTRAL" \
      --span_fuse_type p-condiff --num_bidir_layers "$L_MISTRAL" --seed "$SEED" $DEC
  done
  echo "=== STUFE D FERTIG $(date +%H:%M) ==="
fi

echo "=== ALLES FERTIG $(date +%H:%M), ZIP: /workspace/$ZIP.zip ==="
