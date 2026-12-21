#!/usr/bin/env bash
# Restliche Laeufe in dieser Reihenfolge:
#   Punkt 5  Stance mit Llama-3.2-3B (9 Laeufe)
#   Punkt 1  Transfer Beetle -> ASAP-SAS mit Llama-3.2-1B (3 Laeufe)
#   Punkt 4  Lernrate 2e-4, Llama-1B/-3B (6 Laeufe)
#   Punkt 2  Mistral-7B bidirfull auf ASAP-SAS, Saaten 1 und 2 (2 Laeufe)
# Nach jedem Lauf wird /workspace/results_light_alle.zip neu gepackt.
# Ein Lauf ohne *_metrics.json gilt als fehlgeschlagen und wird einmal wiederholt.
set -u
cd /workspace/Jolssen
export HF_ENDPOINT=https://huggingface.co
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results
LOG=logs_rest_alle
mkdir -p "$OUT" "$LOG"

SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"; SOLL_TORCH="2.11.0"
IST=$(python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)" 2>/dev/null)
read -r IST_TORCH IST_TF IST_PEFT <<< "$IST"
echo "Umgebung: torch=$IST_TORCH transformers=$IST_TF peft=$IST_PEFT"
if [ "$IST_TF" != "$SOLL_TF" ] || [ "$IST_PEFT" != "$SOLL_PEFT" ] || [[ "$IST_TORCH" != "$SOLL_TORCH"* ]]; then
  echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT"; exit 1
fi
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0), '%.0f GB' % (torch.cuda.get_device_properties(0).total_memory/2**30))" || exit 1
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS_rest_alle.txt"

DEC="--model_class span --max_epoch 5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
L1B="meta-llama/Llama-3.2-1B"
L3B="meta-llama/Llama-3.2-3B"
MISTRAL="mistralai/Mistral-7B-v0.1"
L_MISTRAL=32

sichern() {
  rm -rf /workspace/results_light_alle && mkdir -p /workspace/results_light_alle
  for d in "$OUT"/*/; do
    ls "$d"predictions/*_metrics.json >/dev/null 2>&1 || continue
    n=$(basename "$d"); mkdir -p "/workspace/results_light_alle/$n"
    cp -r "$d/predictions" "/workspace/results_light_alle/$n/"
    cp "$d/training_args.json" "$d/adapter_config.json" "$d/config.json" "/workspace/results_light_alle/$n/" 2>/dev/null
  done
  cp "$OUT"/ENVIRONMENT_VERSIONS*.txt /workspace/results_light_alle/ 2>/dev/null
  (cd /workspace && rm -f results_light_alle.zip && python -m zipfile -c results_light_alle.zip results_light_alle/)
  echo "--- gesichert: $(ls -d /workspace/results_light_alle/*/ 2>/dev/null | wc -l) Laeufe in /workspace/results_light_alle.zip ($(date +%H:%M))"
}

fertig() { ls "$OUT/$1"/predictions/*_metrics.json >/dev/null 2>&1; }

lauf() {
  local skript="$1" name="$2"; shift 2
  if fertig "$name"; then echo "[uebersprungen] $name liegt bereits vor"; return; fi
  for versuch in 1 2; do
    echo "=== $name === Versuch $versuch $(date +%H:%M)"
    rm -rf "$OUT/$name"
    python "scripts_asag/$skript" "$@" --save_dir "$OUT/$name" > "$LOG/${name}_v${versuch}.log" 2>&1
    find "$OUT/$name" -type d -name "checkpoint-*" -prune -exec rm -rf {} + 2>/dev/null
    if fertig "$name"; then sichern; return; fi
    echo "!!! FEHLER bei $name (Versuch $versuch):"
    tail -c 2000 "$LOG/${name}_v${versuch}.log" | tr "\r" "\n" | grep -E "Error|error" | tail -n 3
    sleep 30
  done
}

sfx() { [ "$1" = "114514" ] && echo "" || echo "_seed$1"; }

# Punkt 5: Stance mit Llama-3.2-3B
if [ -f asag_benchmarks/stance/train.csv ]; then
  for s in 114514 1 2; do
    lauf train.py "stance_condiff_llama3b$(sfx $s)" \
      --benchmark stance --base_model "$L3B" --span_fuse_type p-condiff --seed "$s" --lr 5e-5 $DEC
    lauf train.py "stance_seqclass_llama3b$(sfx $s)" \
      --benchmark stance --base_model "$L3B" --span_fuse_type p-only --seed "$s" --lr 5e-5 $DEC
    lauf train.py "stance_seqclass_norub_llama3b$(sfx $s)" \
      --benchmark stance --base_model "$L3B" --span_fuse_type p-only --drop_all_rubrics True --seed "$s" --lr 5e-5 $DEC
  done
else
  echo "!!! FEHLER: asag_benchmarks/stance fehlt, stance_bundle.zip nicht entpackt. Stance uebersprungen."
fi

# Punkt 1: Transfer Beetle -> ASAP-SAS mit Llama-3.2-1B
for s in 114514 1 2; do
  lauf train_multi.py "transfer_beetle_condiff_llama1b$(sfx $s)" \
    --train_tasks beetle --eval_tasks beetle --test_tasks asap_sas \
    --base_model "$L1B" --span_fuse_type p-condiff --seed "$s" --lr 5e-5 $DEC
done

# Punkt 4: Lernrate 2e-4
for s in 1 2; do
  lauf train.py "scientsbank_condiff_llama1b_lr2e4_seed$s" \
    --benchmark scientsbank --base_model "$L1B" --span_fuse_type p-condiff --seed "$s" --lr 2e-4 $DEC
  lauf train.py "beetle_condiff_llama3b_lr2e4_seed$s" \
    --benchmark beetle --base_model "$L3B" --span_fuse_type p-condiff --seed "$s" --lr 2e-4 $DEC
  lauf train.py "scientsbank_condiff_llama3b_lr2e4_seed$s" \
    --benchmark scientsbank --base_model "$L3B" --span_fuse_type p-condiff --seed "$s" --lr 2e-4 $DEC
done

# Punkt 2: Mistral-7B bidirfull auf ASAP-SAS
for s in 1 2; do
  lauf train.py "asap_sas_bidirfull_mistral7b_seed$s" \
    --benchmark asap_sas --base_model "$MISTRAL" \
    --span_fuse_type p-condiff --num_bidir_layers "$L_MISTRAL" --seed "$s" --lr 5e-5 $DEC
done

sichern
echo "=== ALLES FERTIG $(date +%H:%M) ==="
