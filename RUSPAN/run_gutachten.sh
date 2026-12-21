#!/usr/bin/env bash
# =====================================================================
# Nachtraining (16.12.2026)
#
#   K  Architektur mit Aufgabenkontext: GATE und volle Bidirektionalitaet
#      mit --add_context True, Llama-3.2-1B und -3B, Beetle und SciEntsBank,
#      je drei Saaten (neue Gruppen, alle aus dieser Umgebung).
#   U  Einheitliche Umgebung: alle Laeufe, die mit transformers 5.16.1
#      entstanden sind, mit transformers 4.57.6 neu (neue Ordner mit _tf4576).
#
# Start im Code-Ordner (/workspace/Jolssen), siehe ANLEITUNG_gutachten.md:
#   mkdir -p logs_gutachten
#   setsid nohup bash run_gutachten.sh >> logs_gutachten/gesamt.log 2>&1 < /dev/null &
#
# Ohne Argument laufen die Stufen P 1 2 3 4 5 6 in dieser Reihenfolge.
# Fertige Laeufe (alle Vorhersage- und Metrikdateien da) werden uebersprungen.
# Nach jedem Lauf wird /workspace/results_gutachten.zip neu gepackt.
#
# Stufen:
#   T  Technischer Test (--dry_run), nur auf Aufruf: bash run_gutachten.sh T
#   P  Reproduktionsprobe: beetle_bidirfull_llama3b (Saat 114514, 4.57.6) neu.
#      Ergebnis 16.12.: weicht leicht ab, daher alle Gruppen neu.      1 Lauf
#   1  Volle Bidirektionalitaet mit Kontext, Llama-3.2-3B              6 Laeufe
#   2  Umgebung: volle Bidirektionalitaet ohne Kontext, 3B, und die
#      kausale Referenz CONDIFF 3B, alles auf dieser Instanz          11 Laeufe
#   3  GATE mit Kontext, Llama-3.2-3B                                  6 Laeufe
#   4  GATE mit Kontext, Llama-3.2-1B                                  6 Laeufe
#   5  Volle Bidirektionalitaet mit Kontext, Llama-3.2-1B              6 Laeufe
#   6  Umgebung: uebrige Gruppen (fester Kopf 1B/3B, t-concat 3B)     18 Laeufe
#
# Trockenlauf (zeigt Plan und Stand, startet nichts, prueft keine GPU):
#   TROCKEN=1 bash run_gutachten.sh
# =====================================================================
set -u
set -o pipefail
trap '' HUP
cd "$(dirname "$0")" || exit 1

STUFEN="${*:-P 1 2 3 4 5 6}"
TROCKEN="${TROCKEN:-0}"
OUT="results"
LOG="logs_gutachten"
ZIPDIR="${ZIPDIR:-/workspace}"
ZIPNAME="results_gutachten"
MIN_FREI_GB=15

export HF_ENDPOINT=https://huggingface.co
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT" "$LOG"
hat() { [[ " $STUFEN " == *" $1 "* ]]; }
jetzt() { date "+%d.%m. %H:%M"; }

echo "=================================================================="
echo "run_gutachten.sh  Start $(jetzt)  Stufen: $STUFEN  TROCKEN=$TROCKEN"
echo "=================================================================="

# --- Konfiguration, identisch zu den Hauptlaeufen (training_args.json) -------
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
L1="meta-llama/Llama-3.2-1B"
L3="meta-llama/Llama-3.2-3B"
BIDIR1=16      # alle Schichten von Llama-3.2-1B
BIDIR3=28      # alle Schichten von Llama-3.2-3B

# --- Umgebung pruefen ---------------------------------------------------------
SOLL_TORCH="2.11.0+cu128"; SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"
if [ "$TROCKEN" = "1" ]; then
  echo "[trocken] Umgebungs-, GPU- und Patchpruefung uebersprungen"
else
  IST=$(python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)" 2>/dev/null)
  read -r IST_TORCH IST_TF IST_PEFT <<< "$IST"
  echo "Umgebung: torch=${IST_TORCH:-?} transformers=${IST_TF:-?} peft=${IST_PEFT:-?}"
  if [ "${IST_TORCH:-}" != "$SOLL_TORCH" ] || [ "${IST_TF:-}" != "$SOLL_TF" ] || [ "${IST_PEFT:-}" != "$SOLL_PEFT" ]; then
    echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT"
    exit 1
  fi
  python -c "import torch; assert torch.cuda.is_available(), 'keine GPU'; \
assert torch.cuda.is_bf16_supported(), 'GPU kann kein bfloat16'; \
print('GPU:', torch.cuda.get_device_name(0), '%.0f GB' % (torch.cuda.get_device_properties(0).total_memory/2**30))" || exit 1
  {
    echo "datum=$(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "torch=$IST_TORCH"
    echo "transformers=$IST_TF"
    echo "peft=$IST_PEFT"
    python -c "import sys,torch,accelerate;print('python='+sys.version.split()[0]);print('accelerate='+accelerate.__version__);print('cuda='+str(torch.version.cuda));print('cudnn='+str(torch.backends.cudnn.version()))"
    echo "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
  } > "$OUT/ENVIRONMENT_VERSIONS.txt"
  cat "$OUT/ENVIRONMENT_VERSIONS.txt"
  for chk in "trainer.py:train_args_kwargs" "scripts_asag/train.py:del trainer.model" \
             "modelling/custom_llama.py:_mask_kw" "utils.py:model.to(torch.bfloat16)" \
             "modelling/modelling_utils.py:gradient_checkpointing_kwargs=None, **kwargs" \
             "scripts_asag/data_processing/data_prep.py:model_max_length"; do
    grep -qF "${chk#*:}" "${chk%%:*}" || { echo "ABBRUCH: Patch fehlt in ${chk%%:*}. Erst: python3 apply_patches.py"; exit 1; }
  done
  echo "Patches: ok"
  python -c "from huggingface_hub import hf_hub_download as d; \
[d(m, 'config.json') for m in ('$L1', '$L3')]; print('Hugging Face: Zugriff auf Llama-3.2-1B und -3B ok')" \
    || { echo "ABBRUCH: kein Zugriff auf die Llama-Modelle. Erst: hf auth login"; exit 1; }
fi

# --- Hilfsfunktionen ------------------------------------------------------------
dateien() {
  case "$1" in
    scientsbank) echo "test_ua test_uq test_ud" ;;
    *)           echo "test_ua test_uq" ;;
  esac
}
sfx() { [ "$1" = "114514" ] && echo "" || echo "_seed$1"; }

fertig() {                     # fertig <name> <benchmark>
  local p
  for p in $(dateien "$2"); do
    [ -f "$OUT/$1/predictions/${p}_predictions.csv" ] || return 1
    [ -f "$OUT/$1/predictions/${p}_metrics.json" ] || return 1
  done
  return 0
}

ERW_NAME=(); ERW_BM=(); FEHLGESCHLAGEN=()

kurzwerte() {
  python - "$OUT/$1/predictions" $(dateien "$2") <<'PY'
import json, sys
d = sys.argv[1]
print("  ".join(f"{p.replace('test_', '')} QWK {json.load(open(f'{d}/{p}_metrics.json'))['qwk']:.3f}" for p in sys.argv[2:]))
PY
}

sichern() {
  [ "$TROCKEN" = "1" ] && return
  local z="$ZIPDIR/$ZIPNAME" d n
  rm -rf "$z" && mkdir -p "$z"
  for d in "$OUT"/*/; do
    ls "$d"predictions/*_metrics.json >/dev/null 2>&1 || continue
    n=$(basename "$d"); mkdir -p "$z/$n"
    cp -r "$d/predictions" "$z/$n/"
    cp "$d/training_args.json" "$d/adapter_config.json" "$d/config.json" "$z/$n/" 2>/dev/null
  done
  cp "$OUT"/ENVIRONMENT_VERSIONS*.txt "$OUT"/REPRO_CHECK*.txt "$OUT"/MASCHINENTEST.txt "$z/" 2>/dev/null
  mkdir -p "$z/$LOG" && cp "$LOG"/*.log "$z/$LOG/" 2>/dev/null
  (cd "$ZIPDIR" && rm -f "$ZIPNAME.zip" && python -m zipfile -c "$ZIPNAME.zip" "$ZIPNAME/")
  echo "--- gesichert: $(ls -d "$z"/*/ 2>/dev/null | grep -vc "/$LOG/") Laeufe in $ZIPDIR/$ZIPNAME.zip ($(jetzt))"
}

pruefen() {
  echo
  echo "=================================================================="
  echo "Abschlusspruefung $(jetzt): ${#ERW_NAME[@]} erwartete Laeufe"
  local i fehlt=0
  for i in "${!ERW_NAME[@]}"; do
    if ! fertig "${ERW_NAME[$i]}" "${ERW_BM[$i]}"; then
      fehlt=$((fehlt + 1))
      echo "  FEHLT: ${ERW_NAME[$i]}"
    fi
  done
  [ ${#FEHLGESCHLAGEN[@]} -gt 0 ] && echo "  In diesem Durchgang fehlgeschlagen: ${FEHLGESCHLAGEN[*]}"
  if [ $fehlt -eq 0 ]; then
    echo "ALLE ${#ERW_NAME[@]} LAEUFE VOLLSTAENDIG."
  else
    echo "$fehlt von ${#ERW_NAME[@]} Laeufen unvollstaendig. Erneuter Start holt nur diese nach."
  fi
  [ -f "$OUT/REPRO_CHECK.txt" ] && { echo "--- Reproduktionsprobe:"; cat "$OUT/REPRO_CHECK.txt"; }
  echo "Ergebnisse: $ZIPDIR/$ZIPNAME.zip   Protokolle: $LOG/"
  echo "=================================================================="
  return $fehlt
}

lauf() {                       # lauf <name> <benchmark> <weitere args...>
  local name="$1" bm="$2"; shift 2
  [[ " ${ERW_NAME[*]-} " == *" $name "* ]] || { ERW_NAME+=("$name"); ERW_BM+=("$bm"); }
  if fertig "$name" "$bm"; then
    echo "[fertig]  $name"; return 0
  fi
  local cmd=(python scripts_asag/train.py --benchmark "$bm")
  if [ "$TROCKEN" = "1" ]; then
    echo "[offen]   $name"
    echo "          ${cmd[*]} $(echo "$@" | tr -s ' ') --save_dir $OUT/$name"
    return 0
  fi
  local frei
  frei=$(df -P "$OUT" | awk 'NR==2{print int($4/1024/1024)}')
  if [ "$frei" -lt "$MIN_FREI_GB" ]; then
    echo "ABBRUCH vor $name: nur noch $frei GB frei (Minimum $MIN_FREI_GB GB)"
    pruefen; exit 1
  fi
  [ -d "$OUT/$name" ] && { echo "Reste von $name entfernt"; rm -rf "${OUT:?}/$name"; }
  echo "=== $name === $(jetzt)  (frei: $frei GB)"
  local t0=$SECONDS
  "${cmd[@]}" "$@" --save_dir "$OUT/$name" > "$LOG/$name.log" 2>&1
  local rc=$?
  find "$OUT/$name" -type d -name "checkpoint-*" -prune -exec rm -rf {} + 2>/dev/null
  if [ $rc -ne 0 ] || ! fertig "$name" "$bm"; then
    echo "!!! FEHLER bei $name (Code $rc), Ende des Protokolls:"
    tail -n 15 "$LOG/$name.log" | sed 's/^/    /'
    FEHLGESCHLAGEN+=("$name")
  else
    echo "    fertig nach $(( (SECONDS - t0) / 60 )) min: $(kurzwerte "$name" "$bm")"
  fi
  sichern
}

vergleich() {                  # vergleich <name> "<split>:<qwk>:<f1>:<acc> ..."
  local name="$1" refs="$2"
  if [ ! -f "$OUT/$name/predictions/test_ua_metrics.json" ]; then echo "offen"; return; fi
  python - "$OUT/$name/predictions" $refs <<'PY'
import json, sys
d = sys.argv[1]; ok = True
for r in sys.argv[2:]:
    s, *ref = r.split(":")
    m = json.load(open(f"{d}/test_{s}_metrics.json"))
    ist = [m["qwk"], m["f1"], m["accuracy"]]
    if any(abs(a - float(b)) > 1e-9 for a, b in zip(ist, ref)):
        ok = False
        print(f"    {s}: neu QWK {ist[0]:.4f} F1 {ist[1]:.4f} Acc {ist[2]:.4f} | alt QWK {float(ref[0]):.4f} F1 {float(ref[1]):.4f} Acc {float(ref[2]):.4f}", file=sys.stderr)
print("ja" if ok else "nein")
PY
}

# =====================================================================
# T  Technischer Test: Daten und Modelle laden, kein Training
# =====================================================================
if hat T; then
  echo "=== Stufe T: Technischer Test (--dry_run) $(jetzt) ==="
  for MODEL in "$L1:llama1b:$BIDIR1" "$L3:llama3b:$BIDIR3"; do
    IFS=: read -r MP MN NB <<< "$MODEL"
    MP="meta-llama/${MP#meta-llama/}"
    for BM in beetle scientsbank; do
      if [ "$TROCKEN" = "1" ]; then echo "[trocken] Test $MN $BM"; continue; fi
      if python scripts_asag/train.py --benchmark "$BM" --base_model "$MP" \
           --span_fuse_type p-gate --num_bidir_layers "$NB" --add_context True --seed 114514 $DEC \
           --dry_run True --save_dir "/tmp/gutachten_test/${BM}_$MN" > "$LOG/test_${BM}_$MN.log" 2>&1; then
        echo "  Test ok: $MN auf $BM"
      else
        echo "  TEST FEHLGESCHLAGEN: $MN auf $BM, Protokoll $LOG/test_${BM}_$MN.log:"
        tail -n 15 "$LOG/test_${BM}_$MN.log" | sed 's/^/    /'
      fi
    done
  done
  rm -rf /tmp/gutachten_test
fi

# =====================================================================
# P  Reproduktionsprobe
#    beetle_bidirfull_llama3b (Saat 114514, transformers 4.57.6) neu.
#    Identische Werte: Code, Daten, Bibliotheken und GPU stimmen mit den
#    alten 4.57.6-Laeufen ueberein, neue Saaten duerfen neben die alten.
#    Abweichung: Abbruch, damit keine gemischten Gruppen entstehen.
# =====================================================================
PROBE="beetle_bidirfull_llama3b_seed114514_v2"
REF="ua:0.6363929892536517:0.6847488430407993:0.7015945330296127 uq:0.41947050890765836:0.5579451268613018:0.5836385836385837"
if hat P; then
  echo "=== Stufe P: Reproduktionsprobe $(jetzt) ==="
  lauf "$PROBE" beetle --base_model "$L3" \
    --span_fuse_type p-condiff --num_bidir_layers "$BIDIR3" --seed 114514 $DEC
fi
REPRO=$(vergleich "$PROBE" "$REF")
if [ "$TROCKEN" != "1" ] && [ "$REPRO" != "offen" ]; then
  echo "Llama-3B volle Bidirektionalitaet, Beetle, Saat 114514 identisch mit beetle_bidirfull_llama3b: $REPRO" > "$OUT/REPRO_CHECK.txt"
fi
echo "Reproduktionsprobe: $REPRO"
# Ergebnis 16.12.: nein (UA 0.616 statt 0.636, UQ 0.418 statt 0.420).
# Deshalb stammen alle Gruppen dieses Durchgangs vollstaendig von dieser
# Instanz: auch Saat 114514 wird neu trainiert (_seed114514_v2), und die
# kausale Referenz mit Llama-3.2-3B wird hier ebenfalls neu trainiert.

# =====================================================================
# 1  Volle Bidirektionalitaet mit Kontext, Llama-3.2-3B
#    Gegenstueck: *_condiff_ctx_llama3b* (vorhanden, 4.57.6)
# =====================================================================
if hat 1; then
  echo "=== Stufe 1: Volle Bidirektionalitaet mit Kontext, Llama-3.2-3B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_bidirfull_ctx_llama3b$(sfx $SEED)" "$BM" --base_model "$L3" \
        --span_fuse_type p-condiff --num_bidir_layers "$BIDIR3" --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 1 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 2  Umgebung: volle Bidirektionalitaet ohne Kontext, Llama-3.2-3B
#    Saat 114514 liegt in 4.57.6 vor, Saat 1 und 2 lagen in 5.16.1.
# =====================================================================
if hat 2; then
  echo "=== Stufe 2: Bidirektionalitaet 3B ohne Kontext in 4.57.6 $(jetzt) ==="
  lauf "scientsbank_bidirfull_llama3b_seed114514_v2" scientsbank --base_model "$L3" \
    --span_fuse_type p-condiff --num_bidir_layers "$BIDIR3" --seed 114514 $DEC
  for BM in beetle scientsbank; do
    for SEED in 1 2; do
      lauf "${BM}_bidirfull_llama3b_seed${SEED}_tf4576" "$BM" --base_model "$L3" \
        --span_fuse_type p-condiff --num_bidir_layers "$BIDIR3" --seed "$SEED" $DEC
    done
  done
  # kausale Referenz (CONDIFF ohne Kontext, 3B) auf derselben Instanz
  for BM in beetle scientsbank; do
    lauf "${BM}_condiff_llama3b_seed114514_v2" "$BM" --base_model "$L3" \
      --span_fuse_type p-condiff --seed 114514 $DEC
    for SEED in 1 2; do
      lauf "${BM}_condiff_llama3b_seed${SEED}_v2" "$BM" --base_model "$L3" \
        --span_fuse_type p-condiff --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 2 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 3  GATE mit Kontext, Llama-3.2-3B
# =====================================================================
if hat 3; then
  echo "=== Stufe 3: GATE mit Kontext, Llama-3.2-3B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_gate_ctx_llama3b$(sfx $SEED)" "$BM" --base_model "$L3" \
        --span_fuse_type p-gate --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 3 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 4  GATE mit Kontext, Llama-3.2-1B
# =====================================================================
if hat 4; then
  echo "=== Stufe 4: GATE mit Kontext, Llama-3.2-1B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_gate_ctx_llama1b$(sfx $SEED)" "$BM" --base_model "$L1" \
        --span_fuse_type p-gate --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 4 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 5  Volle Bidirektionalitaet mit Kontext, Llama-3.2-1B
# =====================================================================
if hat 5; then
  echo "=== Stufe 5: Volle Bidirektionalitaet mit Kontext, Llama-3.2-1B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_bidirfull_ctx_llama1b$(sfx $SEED)" "$BM" --base_model "$L1" \
        --span_fuse_type p-condiff --num_bidir_layers "$BIDIR1" --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 5 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 6  Umgebung: uebrige Gruppen aus transformers 5.16.1 in 4.57.6 neu
#    fester Kopf mit/ohne Rubriken 1B (SciEntsBank), t-concat 3B (beide),
#    fester Kopf 3B SciEntsBank (Saat 114514 liegt als _tf4576 vor),
#    fester Kopf ohne Rubriken 3B SciEntsBank (alle drei Saaten neu).
# =====================================================================
if hat 6; then
  echo "=== Stufe 6: uebrige Gruppen in 4.57.6 $(jetzt) ==="
  lauf "scientsbank_seqclass_llama1b_seed114514_v2" scientsbank --base_model "$L1" \
    --span_fuse_type p-only --seed 114514 $DEC
  lauf "scientsbank_seqclass_norub_llama1b_seed114514_v2" scientsbank --base_model "$L1" \
    --span_fuse_type p-only --drop_all_rubrics True --seed 114514 $DEC
  for SEED in 1 2; do
    lauf "scientsbank_seqclass_llama1b_seed${SEED}_tf4576" scientsbank --base_model "$L1" \
      --span_fuse_type p-only --seed "$SEED" $DEC
    lauf "scientsbank_seqclass_norub_llama1b_seed${SEED}_tf4576" scientsbank --base_model "$L1" \
      --span_fuse_type p-only --drop_all_rubrics True --seed "$SEED" $DEC
  done
  for BM in beetle scientsbank; do
    lauf "${BM}_tconcat_llama3b_seed114514_v2" "$BM" --base_model "$L3" \
      --span_fuse_type t-concat --seed 114514 $DEC
    for SEED in 1 2; do
      lauf "${BM}_tconcat_llama3b_seed${SEED}_tf4576" "$BM" --base_model "$L3" \
        --span_fuse_type t-concat --seed "$SEED" $DEC
    done
  done
  lauf "scientsbank_seqclass_llama3b_seed114514_v2" scientsbank --base_model "$L3" \
    --span_fuse_type p-only --seed 114514 $DEC
  for SEED in 1 2; do
    lauf "scientsbank_seqclass_llama3b_seed${SEED}_tf4576" scientsbank --base_model "$L3" \
      --span_fuse_type p-only --seed "$SEED" $DEC
  done
  for SEED in 114514 1 2; do
    lauf "scientsbank_seqclass_norub_llama3b$(sfx $SEED)_tf4576" scientsbank --base_model "$L3" \
      --span_fuse_type p-only --drop_all_rubrics True --seed "$SEED" $DEC
  done
  echo "=== STUFE 6 FERTIG $(jetzt) ==="
fi

sichern
pruefen
exit $?
