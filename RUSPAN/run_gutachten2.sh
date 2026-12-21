#!/usr/bin/env bash
# =====================================================================
# Nachtraining Teil 2 (16.12.2026), startet nach run_gutachten.sh
#
#   W  Warten, bis run_gutachten.sh beendet ist.
#   R  Wiederholungstest auf DERSELBEN Instanz: Llama-3B, volle
#      Bidirektionalitaet, Beetle, Saat 114514, noch einmal trainiert
#      (beetle_bidirfull_llama3b_seed114514_v3) und bitgenau mit
#      beetle_bidirfull_llama3b_seed114514_v2 verglichen.        1 Lauf
#   7  Nur wenn R bitgleich: alle 3B-Gruppen mit Kontext auf dieser
#      Instanz neu (CONDIFF, fester Kopf, fester Kopf ohne Rubrik,
#      Beetle und SciEntsBank, drei Saaten, Endung _v2)        18 Laeufe
#      Weicht R ab, ist 3B schon auf einer Maschine nicht bitgenau
#      reproduzierbar, und ein Neutraining wuerde nichts klaeren.
#
# Start im Code-Ordner (/workspace/Jolssen):
#   setsid nohup bash run_gutachten2.sh >> logs_gutachten/gesamt2.log 2>&1 < /dev/null &
# Trockenlauf: TROCKEN=1 bash run_gutachten2.sh
# Erzwingen von Stufe 7 ohne Test: bash run_gutachten2.sh 7  (nur nach Ruecksprache)
# =====================================================================
set -u
set -o pipefail
trap '' HUP
cd "$(dirname "$0")" || exit 1

STUFEN="${*:-W R 7}"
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
echo "run_gutachten2.sh  Start $(jetzt)  Stufen: $STUFEN  TROCKEN=$TROCKEN"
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
  } > "$OUT/ENVIRONMENT_VERSIONS_teil2.txt"
  cat "$OUT/ENVIRONMENT_VERSIONS_teil2.txt"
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
  [ -f "$OUT/REPRO_CHECK_2.txt" ] && { echo "--- Wiederholungstest:"; cat "$OUT/REPRO_CHECK_2.txt"; }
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
# W  Warten auf run_gutachten.sh
# =====================================================================
if hat W && [ "$TROCKEN" != "1" ]; then
  echo "=== Stufe W: warte auf run_gutachten.sh $(jetzt) ==="
  while pgrep -f "bash run_gutachten\.sh" > /dev/null; do sleep 120; done
  echo "=== run_gutachten.sh beendet, Teil 2 beginnt $(jetzt) ==="
fi

# =====================================================================
# R  Wiederholungstest auf derselben Instanz
# =====================================================================
ALT="beetle_bidirfull_llama3b_seed114514_v2"
NEU="beetle_bidirfull_llama3b_seed114514_v3"
if hat R; then
  echo "=== Stufe R: Wiederholungstest 3B auf derselben Instanz $(jetzt) ==="
  lauf "$NEU" beetle --base_model "$L3" \
    --span_fuse_type p-condiff --num_bidir_layers "$BIDIR3" --seed 114514 $DEC
fi
GLEICH="offen"
if [ -f "$OUT/$NEU/predictions/test_uq_metrics.json" ] && [ -f "$OUT/$ALT/predictions/test_uq_metrics.json" ]; then
  GLEICH="ja"
  for s in ua uq; do
    cmp -s "$OUT/$ALT/predictions/test_${s}_predictions.csv" "$OUT/$NEU/predictions/test_${s}_predictions.csv" || GLEICH="nein"
    cmp -s "$OUT/$ALT/predictions/test_${s}_metrics.json" "$OUT/$NEU/predictions/test_${s}_metrics.json" || GLEICH="nein"
  done
  {
    echo "Wiederholung auf derselben Instanz bitgleich ($NEU vs $ALT): $GLEICH"
    for s in ua uq; do
      python -c "import json,sys;a,b=(json.load(open(f)) for f in sys.argv[2:]);print(f'  {sys.argv[1]}: v2 QWK {a[\"qwk\"]:.4f}  v3 QWK {b[\"qwk\"]:.4f}')" \
        "$s" "$OUT/$ALT/predictions/test_${s}_metrics.json" "$OUT/$NEU/predictions/test_${s}_metrics.json"
    done
  } > "$OUT/REPRO_CHECK_2.txt"
  [ "$TROCKEN" != "1" ] && sichern
fi
echo "Wiederholungstest bitgleich: $GLEICH"
[ -f "$OUT/REPRO_CHECK_2.txt" ] && cat "$OUT/REPRO_CHECK_2.txt"

# =====================================================================
# 7  Alle 3B-Gruppen mit Kontext auf dieser Instanz (nur wenn R = ja)
# =====================================================================
STARTE7=0
if hat 7; then
  if [ "$GLEICH" = "ja" ] || [ "$TROCKEN" = "1" ] || [ "$STUFEN" = "7" ]; then STARTE7=1; fi
  if [ $STARTE7 -eq 0 ]; then
    echo "=== Stufe 7 entfaellt: 3B ist auf derselben Instanz nicht bitgenau wiederholbar ($GLEICH) ==="
  fi
fi
if [ $STARTE7 -eq 1 ]; then
  echo "=== Stufe 7: 3B mit Kontext auf dieser Instanz $(jetzt) ==="
  for VAR in "condiff_ctx:p-condiff:" "seqclass_ctx:p-only:" "seqclass_ctx_norub:p-only:--drop_all_rubrics True"; do
    IFS=: read -r NAME FUSE EXTRA <<< "$VAR"
    for BM in beetle scientsbank; do
      for SEED in 114514 1 2; do
        lauf "${BM}_${NAME}_llama3b_seed${SEED}_v2" "$BM" --base_model "$L3" \
          --span_fuse_type "$FUSE" $EXTRA --add_context True --seed "$SEED" $DEC
      done
    done
  done
  echo "=== STUFE 7 FERTIG $(jetzt) ==="
fi

sichern
pruefen
exit $?
