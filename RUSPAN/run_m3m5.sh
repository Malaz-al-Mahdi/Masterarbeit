#!/usr/bin/env bash
# =====================================================================
# Laeufe M3 (Rubrik-Permutation) und M5 (fester Kopf auf ASAP-SAS) (21.12.2026)
#
#   M3 Rubrik-Permutation: CONDIFF mit Llama-3.2-1B auf Beetle und
#      SciEntsBank, Saaten 114514, 1, 2, neu trainiert (_v2), Adapter bleiben
#      erhalten. Danach jedes Modell gepaart ausgewertet (eval_rubrik_perm.py):
#      normal, Rubriktexte permutiert (Position und Text gelesen), Rubriken
#      einer anderen Frage.
#   M5 Fester Kopf auf ASAP-SAS: vier Logits, Stufen jenseits der Rubrikzahl
#      des Items maskiert (--mask_head_levels True). Llama-3.2-1B und -3B, je
#      drei Saaten. Vergleichsgruppe CONDIFF auf derselben Instanz neu (_v2),
#      weil asap_condiff_llama* (Saat 114514: erste Welle ohne Versionsangabe,
#      Saaten 1 und 2: andere Instanz) nicht aus dieser Umgebung stammen.
#
# Start im Code-Ordner (/workspace/Jolssen), siehe ANLEITUNG_m3m5.md.
#   Eine GPU:   setsid nohup bash run_m3m5.sh >> logs_m3m5/gesamt.log 2>&1 < /dev/null &
#   Zwei GPUs:  GPU=0 TAG=gpu0 setsid nohup bash run_m3m5.sh M A >> logs_m3m5/gesamt_gpu0.log 2>&1 < /dev/null &
#               GPU=1 TAG=gpu1 setsid nohup bash run_m3m5.sh B   >> logs_m3m5/gesamt_gpu1.log 2>&1 < /dev/null &
#   Mehr GPUs:  zusaetzlich SAATEN="..." je Prozess, jeder Prozess mit eigenem TAG.
#
# Stufen (ohne Argument: M A B):
#   T  Technischer Test, nur auf Aufruf: Mini-Training (64 Instanzen, eine
#      Epoche) mit anschliessender M3-Auswertung und fester Kopf auf ASAP
#   M  M3: 6 Laeufe CONDIFF 1B + 6 Auswertungen          etwa 2 h
#   A  M5 Llama-3.2-1B: 3x fester Kopf, 3x CONDIFF        etwa 4,5 h
#   B  M5 Llama-3.2-3B: 3x fester Kopf, 3x CONDIFF        etwa 8,5 h
# Je Saat erst fester Kopf, dann CONDIFF, damit jederzeit gepaarte Laeufe
# vorliegen. Fertige Laeufe werden uebersprungen.
#
# Sicherung nach jedem Lauf: /workspace/results_m3m5_<TAG>.zip (nur Laeufe
# dieses Aufrufs, ohne Gewichte), bei M zusaetzlich die Adapter der sechs
# M3-Modelle in /workspace/results_m3_adapter.zip (etwa 1,1 GB).
#
# Trockenlauf (zeigt Plan und Stand, startet nichts, prueft keine GPU):
#   TROCKEN=1 bash run_m3m5.sh
# =====================================================================
set -u
set -o pipefail
trap '' HUP
cd "$(dirname "$0")" || exit 1

STUFEN="${*:-M A B}"
TROCKEN="${TROCKEN:-0}"
SAATEN="${SAATEN:-114514 1 2}"   # zum Aufteilen auf mehrere GPUs, z. B. SAATEN=2
TAG="${TAG:-$(echo "$STUFEN" | tr -d ' ')}"
OUT="results"
LOG="logs_m3m5"
ZIPDIR="${ZIPDIR:-/workspace}"
ZIPNAME="results_m3m5_$TAG"
MIN_FREI_GB=15

export HF_ENDPOINT=https://huggingface.co
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$OUT" "$LOG"
hat() { [[ " $STUFEN " == *" $1 "* ]]; }
jetzt() { date "+%d.%m. %H:%M"; }

echo "=================================================================="
echo "run_m3m5.sh  Start $(jetzt)  Stufen: $STUFEN  Saaten: $SAATEN  TAG=$TAG  GPU=${GPU:-alle}  TROCKEN=$TROCKEN"
echo "=================================================================="

# --- Konfiguration, identisch zu den Hauptlaeufen (training_args.json) -------
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
L1="meta-llama/Llama-3.2-1B"
L3="meta-llama/Llama-3.2-3B"
KOPF="--span_fuse_type p-only --mask_head_levels True"

# --- Umgebung pruefen ---------------------------------------------------------
SOLL_TORCH="2.11.0+cu128"; SOLL_TF="4.57.6"; SOLL_PEFT="0.20.0"; SOLL_ACC="1.16.0"
if [ "$TROCKEN" = "1" ]; then
  echo "[trocken] Umgebungs-, GPU- und Patchpruefung uebersprungen"
else
  IST=$(python -c "import torch,transformers,peft,accelerate;print(torch.__version__,transformers.__version__,peft.__version__,accelerate.__version__)" 2>/dev/null)
  read -r IST_TORCH IST_TF IST_PEFT IST_ACC <<< "$IST"
  echo "Umgebung: torch=${IST_TORCH:-?} transformers=${IST_TF:-?} peft=${IST_PEFT:-?} accelerate=${IST_ACC:-?}"
  if [ "${IST_TORCH:-}" != "$SOLL_TORCH" ] || [ "${IST_TF:-}" != "$SOLL_TF" ] || [ "${IST_PEFT:-}" != "$SOLL_PEFT" ] || [ "${IST_ACC:-}" != "$SOLL_ACC" ]; then
    echo "ABBRUCH: erwartet torch=$SOLL_TORCH transformers=$SOLL_TF peft=$SOLL_PEFT accelerate=$SOLL_ACC"
    exit 1
  fi
  if python -c "import torchvision" 2>/dev/null; then
    echo "ABBRUCH: torchvision ist installiert (stoerte im Dezember). Erst: pip uninstall -y torchvision"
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
    echo "torchvision=nicht installiert"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-alle}"
    echo "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
    echo "gpus_der_maschine=$(nvidia-smi -L | wc -l)"
  } > "$OUT/ENVIRONMENT_VERSIONS_$TAG.txt"
  cat "$OUT/ENVIRONMENT_VERSIONS_$TAG.txt"
  for chk in "trainer.py:train_args_kwargs" "scripts_asag/train.py:del trainer.model" \
             "modelling/custom_llama.py:_mask_kw" "utils.py:model.to(torch.bfloat16)" \
             "modelling/modelling_utils.py:gradient_checkpointing_kwargs=None, **kwargs" \
             "scripts_asag/data_processing/data_prep.py:model_max_length" \
             "modelling/modelling_utils.py:mask_head_levels: bool" \
             "modelling/modelling_span.py:mask_head_levels" \
             "scripts_asag/data_processing/data_prep.py:benchmark == \"asap_sas\" and model_class" \
             "eval_rubrik_perm.py:def eingriff_perm"; do
    grep -qF "${chk#*:}" "${chk%%:*}" 2>/dev/null || { echo "ABBRUCH: Patch oder Datei fehlt: ${chk%%:*}. Erst: python3 apply_patches.py (eval_rubrik_perm.py in den Code-Ordner)"; exit 1; }
  done
  echo "Patches: ok (1 bis 10)"
  MODELLE="'$L1'"
  { hat B || hat T; } && MODELLE="'$L1', '$L3'"
  python -c "from huggingface_hub import hf_hub_download as d; \
[d(m, 'config.json') for m in ($MODELLE,)]; print('Hugging Face: Zugriff ok')" \
    || { echo "ABBRUCH: kein Zugriff auf die Llama-Modelle. Erst: hf auth login"; exit 1; }
fi

# --- Hilfsfunktionen ------------------------------------------------------------
dateien() {
  case "$1" in
    scientsbank) echo "test_ua test_uq test_ud" ;;
    asap_sas)    echo "test_ua" ;;
    *)           echo "test_ua test_uq" ;;
  esac
}
sfx() { [ "$1" = "114514" ] && echo "" || echo "_seed$1"; }   # neue Gruppen: Saat 114514 ohne Zusatz
sfxv() { echo "_seed$1"; }                                     # Wiederholungen: _seed<N>_v2

fertig() {                     # fertig <name> <benchmark>
  local p
  for p in $(dateien "$2"); do
    [ -f "$OUT/$1/predictions/${p}_predictions.csv" ] || return 1
    [ -f "$OUT/$1/predictions/${p}_metrics.json" ] || return 1
  done
  return 0
}
m3_fertig() { [ -f "$OUT/$1/predictions/m3_fertig.json" ]; }

ERW_NAME=(); ERW_BM=(); M3_ERW=(); FEHLGESCHLAGEN=()

kurzwerte() {
  python - "$OUT/$1/predictions" $(dateien "$2") <<'PY'
import json, sys
d = sys.argv[1]
print("  ".join(f"{p.replace('test_', '')} QWK {json.load(open(f'{d}/{p}_metrics.json'))['qwk']:.3f}" for p in sys.argv[2:]))
PY
}

maskenpruefung() {             # fester Kopf auf ASAP: nie Stufe 3 bei dreistufigen Items
  python - "$OUT/$1/predictions/test_ua_predictions.csv" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
drei = d["question_id"].astype(str).isin(["3", "4", "7", "8", "9", "10"])
n = int((d.loc[drei, "pred_id"] == 3).sum())
print(f"    Maske: Stufe 3 bei dreistufigen Items {n}x vorhergesagt" + ("" if n == 0 else "  !!! MASKE WIRKT NICHT"))
PY
}

sichern() {
  [ "$TROCKEN" = "1" ] && return
  local z="$ZIPDIR/$ZIPNAME" n
  rm -rf "$z" && mkdir -p "$z"
  for n in "${ERW_NAME[@]}"; do
    ls "$OUT/$n"/predictions/*_metrics.json >/dev/null 2>&1 || continue
    # M3-Laeufe erst nach der Auswertung, damit nie ein halber Stand einsortiert wird
    if [[ " ${M3_ERW[*]-} " == *" $n "* ]] && ! m3_fertig "$n"; then continue; fi
    mkdir -p "$z/$n"
    cp -r "$OUT/$n/predictions" "$z/$n/"
    cp "$OUT/$n/training_args.json" "$OUT/$n/adapter_config.json" "$OUT/$n/config.json" "$z/$n/" 2>/dev/null
  done
  cp "$OUT"/ENVIRONMENT_VERSIONS_*.txt "$OUT"/REPRO_CHECK_*.txt "$z/" 2>/dev/null
  mkdir -p "$z/$LOG" && cp "$LOG"/*.log "$z/$LOG/" 2>/dev/null
  (cd "$ZIPDIR" && rm -f "$ZIPNAME.zip" && python -m zipfile -c "$ZIPNAME.zip" "$ZIPNAME/")
  echo "--- gesichert: $(ls -d "$z"/*/ 2>/dev/null | grep -vc "/$LOG/") Laeufe in $ZIPDIR/$ZIPNAME.zip ($(jetzt))"
}

sichern_adapter() {
  [ "$TROCKEN" = "1" ] && return
  local z="$ZIPDIR/results_m3_adapter" n k=0
  rm -rf "$z" && mkdir -p "$z"
  for n in "${M3_ERW[@]}"; do
    [ -f "$OUT/$n/adapter_model.safetensors" ] || continue
    mkdir -p "$z/$n"
    cp "$OUT/$n"/adapter_model.safetensors "$OUT/$n"/adapter_config.json "$OUT/$n"/non_peft_params.bin \
       "$OUT/$n"/config.json "$OUT/$n"/training_args.json "$z/$n/" 2>/dev/null
    k=$((k + 1))
  done
  (cd "$ZIPDIR" && rm -f results_m3_adapter.zip && python -m zipfile -c results_m3_adapter.zip results_m3_adapter/)
  rm -rf "$z"
  echo "--- Adapter gesichert: $k Modelle in $ZIPDIR/results_m3_adapter.zip ($(du -h "$ZIPDIR/results_m3_adapter.zip" | cut -f1))"
}

pruefen() {
  echo
  echo "=================================================================="
  echo "Abschlusspruefung $(jetzt): ${#ERW_NAME[@]} erwartete Laeufe, ${#M3_ERW[@]} M3-Auswertungen"
  local i n fehlt=0
  for i in "${!ERW_NAME[@]}"; do
    if ! fertig "${ERW_NAME[$i]}" "${ERW_BM[$i]}"; then
      fehlt=$((fehlt + 1)); echo "  FEHLT: ${ERW_NAME[$i]}"
    fi
  done
  for n in "${M3_ERW[@]}"; do
    m3_fertig "$n" || { fehlt=$((fehlt + 1)); echo "  FEHLT: M3-Auswertung $n"; }
  done
  [ ${#FEHLGESCHLAGEN[@]} -gt 0 ] && echo "  In diesem Durchgang fehlgeschlagen: ${FEHLGESCHLAGEN[*]}"
  if [ $fehlt -eq 0 ]; then
    echo "ALLE ${#ERW_NAME[@]} LAEUFE UND ${#M3_ERW[@]} AUSWERTUNGEN VOLLSTAENDIG."
  else
    echo "$fehlt Punkte unvollstaendig. Erneuter Start holt nur diese nach."
  fi
  ls "$OUT"/REPRO_CHECK_*.txt >/dev/null 2>&1 && { echo "--- Vergleich mit alten Laeufen:"; cat "$OUT"/REPRO_CHECK_*.txt; }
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
    [[ "$name" == asap_seqclass_* ]] && maskenpruefung "$name"
  fi
  sichern
}

m3eval() {                     # m3eval <name> <benchmark>
  local name="$1" bm="$2"
  [[ " ${M3_ERW[*]-} " == *" $name "* ]] || M3_ERW+=("$name")
  if m3_fertig "$name"; then echo "[fertig]  M3-Auswertung $name"; return 0; fi
  if [ "$TROCKEN" = "1" ]; then
    echo "[offen]   M3-Auswertung $name"
    echo "          python eval_rubrik_perm.py --cp_dir $OUT/$name"
    return 0
  fi
  if ! fertig "$name" "$bm" || [ ! -f "$OUT/$name/adapter_model.safetensors" ]; then
    echo "!!! M3-Auswertung $name nicht moeglich: Training oder Adapter fehlt"
    FEHLGESCHLAGEN+=("M3:$name"); return 0
  fi
  echo "=== M3-Auswertung $name === $(jetzt)"
  local t0=$SECONDS
  python eval_rubrik_perm.py --cp_dir "$OUT/$name" > "$LOG/m3eval_$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! m3_fertig "$name"; then
    echo "!!! FEHLER bei der M3-Auswertung $name (Code $rc), Ende des Protokolls:"
    tail -n 15 "$LOG/m3eval_$name.log" | sed 's/^/    /'
    FEHLGESCHLAGEN+=("M3:$name")
  else
    echo "    fertig nach $(( (SECONDS - t0) / 60 )) min. $(grep '^M3 QWK' "$LOG/m3eval_$name.log" | tail -n 1)"
  fi
  sichern
  sichern_adapter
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
# T  Technischer Test: Mini-Training, M3-Auswertung, fester Kopf auf ASAP
# =====================================================================
if hat T; then
  echo "=== Stufe T: Technischer Test $(jetzt) ==="
  TT=/tmp/m3m5_test
  if [ "$TROCKEN" = "1" ]; then
    echo "[trocken] Mini-Training Beetle CONDIFF 1B + M3-Auswertung, ASAP fester Kopf 1B, Aufbau 3B"
  else
    rm -rf "$TT"; mkdir -p "$TT"
    MINI="--train_frac 64 --max_epoch 1"
    if python scripts_asag/train.py --benchmark beetle --base_model "$L1" --span_fuse_type p-condiff \
         --seed 114514 $DEC $MINI --save_dir "$TT/beetle_mini" > "$LOG/test_beetle_mini.log" 2>&1 \
       && python eval_rubrik_perm.py --cp_dir "$TT/beetle_mini" --arbeitsordner "$TT/lade" > "$LOG/test_m3eval.log" 2>&1; then
      echo "  Test ok: Beetle CONDIFF 1B + M3-Auswertung. $(grep '^M3 QWK' "$LOG/test_m3eval.log" | tail -n 1)"
      python -c "import json;c=json.load(open('$TT/beetle_mini/predictions/m3_check.json'));print('  normal gleich test:', {s:(v['metriken_gleich'],v['vorhersagen_gleich']) for s,v in c['splits'].items()})"
    else
      echo "  TEST FEHLGESCHLAGEN: Beetle/M3, Protokolle $LOG/test_beetle_mini.log und $LOG/test_m3eval.log:"
      tail -n 15 "$LOG/test_m3eval.log" "$LOG/test_beetle_mini.log" 2>/dev/null | sed 's/^/    /'
    fi
    if python scripts_asag/train.py --benchmark asap_sas --base_model "$L1" $KOPF \
         --seed 114514 $DEC $MINI --save_dir "$TT/asap_mini" > "$LOG/test_asap_mini.log" 2>&1; then
      echo "  Test ok: ASAP fester Kopf 1B: $(python -c "import json;print('QWK %.3f' % json.load(open('$TT/asap_mini/predictions/test_ua_metrics.json'))['qwk'])")"
      grep -o '"num_labels": [0-9]*\|"mask_head_levels": [a-z]*' "$TT/asap_mini/config.json" | tr '\n' ' '; echo
      OUT_ALT="$OUT"; OUT="$TT"; maskenpruefung asap_mini; OUT="$OUT_ALT"
    else
      echo "  TEST FEHLGESCHLAGEN: ASAP fester Kopf, Protokoll $LOG/test_asap_mini.log:"
      tail -n 15 "$LOG/test_asap_mini.log" | sed 's/^/    /'
    fi
    if python scripts_asag/train.py --benchmark asap_sas --base_model "$L3" $KOPF --seed 114514 $DEC \
         --dry_run True --save_dir "$TT/asap_3b" > "$LOG/test_asap_3b.log" 2>&1; then
      echo "  Test ok: Aufbau ASAP fester Kopf 3B"
    else
      echo "  TEST FEHLGESCHLAGEN: Aufbau 3B, Protokoll $LOG/test_asap_3b.log:"
      tail -n 15 "$LOG/test_asap_3b.log" | sed 's/^/    /'
    fi
    rm -rf "$TT"
  fi
fi

# =====================================================================
# M  M3 Rubrik-Permutation: CONDIFF 1B neu (_v2), dann gepaarte Auswertung
# =====================================================================
if hat M; then
  echo "=== Stufe M: M3 Rubrik-Permutation, Llama-3.2-1B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in $SAATEN; do
      N="${BM}_condiff_llama1b$(sfxv $SEED)_v2"
      lauf "$N" "$BM" --base_model "$L1" --span_fuse_type p-condiff --seed "$SEED" $DEC
      m3eval "$N" "$BM"
    done
  done
  echo "=== STUFE M FERTIG $(jetzt) ==="
fi

# =====================================================================
# A  M5 Llama-3.2-1B auf ASAP-SAS: fester Kopf (maskiert) und CONDIFF
# =====================================================================
if hat A; then
  echo "=== Stufe A: M5 ASAP-SAS, Llama-3.2-1B $(jetzt) ==="
  for SEED in $SAATEN; do
    lauf "asap_seqclass_llama1b$(sfx $SEED)" asap_sas --base_model "$L1" $KOPF --seed "$SEED" $DEC
    lauf "asap_condiff_llama1b$(sfxv $SEED)_v2" asap_sas --base_model "$L1" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC
  done
  # Nur zur Information: Llama-3.2-1B rechnete bisher maschinenuebergreifend bitgleich.
  REF_A="ua:0.8183813822879508:0.7285336445631818:0.7672281776416539"
  R=$(vergleich "asap_condiff_llama1b_seed114514_v2" "$REF_A")
  if [ "$TROCKEN" != "1" ] && [ "$R" != "offen" ]; then
    echo "ASAP CONDIFF 1B Saat 114514 neu (_v2) bitgleich mit asap_condiff_llama1b (erste Welle): $R" > "$OUT/REPRO_CHECK_$TAG.txt"
  fi
  echo "Vergleich asap_condiff_llama1b_seed114514_v2 mit erster Welle: $R"
  echo "=== STUFE A FERTIG $(jetzt) ==="
fi

# =====================================================================
# B  M5 Llama-3.2-3B auf ASAP-SAS: fester Kopf (maskiert) und CONDIFF
# =====================================================================
if hat B; then
  echo "=== Stufe B: M5 ASAP-SAS, Llama-3.2-3B $(jetzt) ==="
  for SEED in $SAATEN; do
    lauf "asap_seqclass_llama3b$(sfx $SEED)" asap_sas --base_model "$L3" $KOPF --seed "$SEED" $DEC
    lauf "asap_condiff_llama3b$(sfxv $SEED)_v2" asap_sas --base_model "$L3" \
      --span_fuse_type p-condiff --seed "$SEED" $DEC
  done
  echo "=== STUFE B FERTIG $(jetzt) ==="
fi

sichern
pruefen
exit $?
