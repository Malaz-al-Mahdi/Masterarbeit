#!/usr/bin/env bash
# =====================================================================
# Kontextlaeufe und Encoder-Saaten (30.11.2026)
#
# Start im Code-Ordner (/workspace/Jolssen), siehe ANLEITUNG_kontext_encoder.md:
#   mkdir -p logs_kontext
#   setsid nohup bash run_kontext_encoder.sh >> logs_kontext/gesamt.log 2>&1 < /dev/null &
#
# Ohne Argument laufen die Stufen P 1 2 3 4 5. Einzelne Stufen: z. B. "1 2".
# Fertige Laeufe (alle Vorhersage- und Metrikdateien da) werden uebersprungen.
# Nach jedem Lauf wird /workspace/results_kontext_encoder.zip neu gepackt.
#
# Stufen:
#   T  Technischer Test: Daten und Modelle laden (--dry_run), kein Training.
#      Nur auf ausdruecklichen Aufruf:  bash run_kontext_encoder.sh T
#   P  Reproduktionsprobe: zwei vorhandene Laeufe mit Saat 114514 neu,
#      Vergleich mit den gespeicherten Werten              2 Laeufe
#   1  CONDIFF mit Kontext, Llama-3.2-1B                    6 Laeufe
#   2  Encoder-Saaten BERT/RoBERTa, lr 1e-5/2e-5/5e-5      25 Laeufe
#   3  CONDIFF mit Kontext, Llama-3.2-3B                    6 Laeufe
#   4  Fester Kopf mit Kontext, Llama-3.2-3B                6 Laeufe
#   5  Fester Kopf mit Kontext, Llama-3.2-1B, neu           5 Laeufe
#      STUFE5=auto (Standard): nur wenn die Probe in P vom alten Lauf abweicht
#      STUFE5=immer / STUFE5=nie: erzwingen bzw. abschalten
#   6  Fester Kopf mit Kontext, ohne Rubriken, Llama-3.2-3B 6 Laeufe
#   7  Fester Kopf ohne Rubriken, Llama-3.2-3B, Beetle     3 Laeufe
#   8  ASAP-SAS mit Kontext, Llama-3.2-1B: ein Training je Saat liefert
#      in-domain (ASAP UA) und Transfer (Beetle, SciEntsBank) 3 Laeufe
#   9  TCONCAT (Saaten 1, 2) und DIFF (3 Saaten), Llama-3.2-1B, Beetle und
#      SciEntsBank, mit Reproduktionsprobe TCONCAT Beetle 114514   10 bis 11 Laeufe
#   6 bis 9 nur auf Aufruf, z. B.:  bash run_kontext_encoder.sh 9
#
# Trockenlauf (zeigt Plan und Stand, startet nichts, prueft keine GPU):
#   TROCKEN=1 bash run_kontext_encoder.sh
# =====================================================================
set -u
set -o pipefail
trap '' HUP
cd "$(dirname "$0")" || exit 1

STUFEN="${*:-P 1 2 3 4 5}"
TROCKEN="${TROCKEN:-0}"
STUFE5="${STUFE5:-auto}"
OUT="results"
LOG="logs_kontext"
ZIPDIR="${ZIPDIR:-/workspace}"
ZIPNAME="results_kontext_encoder"
MIN_FREI_GB=15

export HF_ENDPOINT=https://huggingface.co
# Xet-Downloads scheitern bei umbenannten Repos (roberta-base, bert-base-uncased)
# mit 404 auf xet-read-token. Normaler HTTP-Download liefert dieselben Dateien.
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT" "$LOG"
hat() { [[ " $STUFEN " == *" $1 "* ]]; }
jetzt() { date "+%d.%m. %H:%M"; }

echo "=================================================================="
echo "run_kontext_encoder.sh  Start $(jetzt)  Stufen: $STUFEN  STUFE5=$STUFE5  TROCKEN=$TROCKEN"
echo "=================================================================="

# --- Konfiguration, identisch zu den Hauptlaeufen (training_args.json) -------
# use_lora, bf16 und max_epoch haben ungeeignete Defaults und muessen gesetzt sein.
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
# Encoder: wie die Lernratenreihe *_batch16_lr* (transformers 4.57.6),
# die Lernrate kommt je Lauf dazu. Kuerzung auf 512 Token macht Patch [7].
ENC="--model_class span --span_fuse_type p-condiff --max_epoch 10 \
 --batch_size 16 --gradient_accumulation_steps 1 \
 --use_lora False --bf16 False \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"
L1="meta-llama/Llama-3.2-1B"
L3="meta-llama/Llama-3.2-3B"
ENC_LRS="1e-5 2e-5 5e-5"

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
  # Patches muessen angewendet sein (python3 apply_patches.py)
  for chk in "trainer.py:train_args_kwargs" "scripts_asag/train.py:del trainer.model" \
             "modelling/custom_llama.py:_mask_kw" "utils.py:model.to(torch.bfloat16)" \
             "modelling/modelling_utils.py:gradient_checkpointing_kwargs=None, **kwargs" \
             "scripts_asag/data_processing/data_prep.py:model_max_length"; do
    grep -qF "${chk#*:}" "${chk%%:*}" || { echo "ABBRUCH: Patch fehlt in ${chk%%:*}. Erst: python3 apply_patches.py"; exit 1; }
  done
  echo "Patches: ok"
  # Zugriff auf die gesperrten Llama-Modelle, bevor eine Llama-Stufe startet
  if hat T || hat P || hat 1 || hat 3 || hat 4 || hat 5 || hat 6 || hat 7 || hat 8 || hat 9; then
    python -c "from huggingface_hub import hf_hub_download as d; \
[d(m, 'config.json') for m in ('$L1', '$L3')]; print('Hugging Face: Zugriff auf Llama-3.2-1B und -3B ok')" \
      || { echo "ABBRUCH: kein Zugriff auf die Llama-Modelle. Erst: hf auth login"; exit 1; }
  fi
fi

# --- Hilfsfunktionen ------------------------------------------------------------
# Dateinamen-Praefixe der Testsplits je Laufart. train.py schreibt test_<split>_*,
# train_multi.py schreibt <benchmark>_test_<split>_*.
dateien() {
  case "$1" in
    scientsbank)   echo "test_ua test_uq test_ud" ;;
    asap_sas)      echo "test_ua" ;;
    transfer_asap) echo "asap_sas_test_ua beetle_test_ua beetle_test_uq scientsbank_test_ua scientsbank_test_uq scientsbank_test_ud" ;;
    *)             echo "test_ua test_uq" ;;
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

kurzwerte() {                  # kurzwerte <name> <benchmark>  ->  "ua QWK 0.712  uq QWK 0.540"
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
  cp "$OUT"/ENVIRONMENT_VERSIONS.txt "$OUT"/REPRO_CHECK.txt "$z/" 2>/dev/null
  mkdir -p "$z/$LOG" && cp "$LOG"/*.log "$z/$LOG/" 2>/dev/null
  (cd "$ZIPDIR" && rm -f "$ZIPNAME.zip" && python -m zipfile -c "$ZIPNAME.zip" "$ZIPNAME/")
  echo "--- gesichert: $(ls -d "$z"/*/ 2>/dev/null | grep -vc "/$LOG/") Laeufe in $ZIPDIR/$ZIPNAME.zip ($(jetzt))"
}

lauf() {                       # lauf <name> <benchmark> <weitere args...>
  local name="$1" bm="$2"; shift 2
  [[ " ${ERW_NAME[*]-} " == *" $name "* ]] || { ERW_NAME+=("$name"); ERW_BM+=("$bm"); }
  if fertig "$name" "$bm"; then
    echo "[fertig]  $name"; return 0
  fi
  local cmd
  if [ "$bm" = "transfer_asap" ]; then
    # Training und Modellauswahl auf ASAP-SAS, Test auf ASAP-SAS, Beetle, SciEntsBank
    cmd=(python scripts_asag/train_multi.py --train_tasks asap_sas --eval_tasks asap_sas
         --test_tasks asap_sas beetle scientsbank)
  else
    cmd=(python scripts_asag/train.py --benchmark "$bm")
  fi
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
  # unvollstaendige Reste eines abgebrochenen Laufs entfernen, sauber neu beginnen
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

# Vergleich mit den gespeicherten Werten des alten Laufs (gleiche Saat).
# Ausgabe: ja | nein | offen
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

pruefen() {
  echo
  echo "=================================================================="
  echo "Abschlusspruefung $(jetzt): ${#ERW_NAME[@]} erwartete Laeufe"
  local i fehlt=0 s
  for i in "${!ERW_NAME[@]}"; do
    if ! fertig "${ERW_NAME[$i]}" "${ERW_BM[$i]}"; then
      fehlt=$((fehlt + 1))
      echo "  FEHLT: ${ERW_NAME[$i]}  (Dateien: $(dateien "${ERW_BM[$i]}"))"
    elif [ ! -f "$OUT/${ERW_NAME[$i]}/training_args.json" ]; then
      echo "  Hinweis: ${ERW_NAME[$i]} ohne training_args.json"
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

# =====================================================================
# T  Technischer Test: Daten und Modelle laden, kein Training
# =====================================================================
if hat T; then
  echo "=== Stufe T: Technischer Test (--dry_run) $(jetzt) ==="
  for MODEL in "$L1:llama1b" "$L3:llama3b" "bert-base-uncased:bert" "roberta-base:roberta"; do
    MP="${MODEL%%:*}"; MN="${MODEL##*:}"
    for BM in beetle scientsbank; do
      if [[ "$MN" == llama* ]]; then ARGS="--span_fuse_type p-condiff --add_context True --seed 114514 $DEC"
      else ARGS="--lr 2e-5 --seed 114514 $ENC"; fi
      if [ "$TROCKEN" = "1" ]; then echo "[trocken] Test $MN $BM"; continue; fi
      if python scripts_asag/train.py --benchmark "$BM" --base_model "$MP" $ARGS --dry_run True \
           --save_dir "/tmp/kontext_test/${BM}_$MN" > "$LOG/test_${BM}_$MN.log" 2>&1; then
        echo "  Test ok: $MN auf $BM"
      else
        echo "  TEST FEHLGESCHLAGEN: $MN auf $BM, Protokoll $LOG/test_${BM}_$MN.log:"
        tail -n 15 "$LOG/test_${BM}_$MN.log" | sed 's/^/    /'
      fi
    done
  done
  rm -rf /tmp/kontext_test
fi

# =====================================================================
# P  Reproduktionsprobe
#    Zwei vorhandene Laeufe (transformers 4.57.6) mit identischer Saat neu.
#    Identische Werte belegen, dass Umgebung, Code und Daten dieselben sind
#    und die neuen Laeufe mit den alten Saaten eine Gruppe bilden duerfen.
#    Abweichung bei Llama  -> Stufe 5 laeuft automatisch (1B fester Kopf neu)
#    Abweichung bei RoBERTa -> Stufe 2 trainiert auch Saat 114514 neu
# =====================================================================
REPRO_LLAMA="offen"; REPRO_ENC="offen"
PROBE_LLAMA="beetle_seqclass_ctx_llama1b_seed114514_v2"
PROBE_ENC="beetle_condiff_roberta_batch16_lr2e5_seed114514_v2"
REF_LLAMA="ua:0.7636434829425872:0.7705205205205204:0.785876993166287 uq:0.5544261364016648:0.6289187396930261:0.6532356532356532"
REF_ENC="ua:0.7682389178492639:0.7602967003450484:0.7790432801822323 uq:0.3373686012720942:0.5240260642890372:0.5347985347985348"
if hat P; then
  echo "=== Stufe P: Reproduktionsprobe $(jetzt) ==="
  lauf "$PROBE_LLAMA" beetle --base_model "$L1" \
    --span_fuse_type p-only --add_context True --seed 114514 $DEC
  lauf "$PROBE_ENC" beetle --base_model roberta-base --lr 2e-5 --seed 114514 $ENC
fi
REPRO_LLAMA=$(vergleich "$PROBE_LLAMA" "$REF_LLAMA")
REPRO_ENC=$(vergleich "$PROBE_ENC" "$REF_ENC")
if [ "$TROCKEN" != "1" ] && [ "$REPRO_LLAMA$REPRO_ENC" != "offenoffen" ]; then
  {
    echo "Llama-1B fester Kopf mit Kontext, Beetle, Saat 114514 identisch mit beetle_seqclass_ctx_llama1b: $REPRO_LLAMA"
    echo "RoBERTa Beetle lr 2e-5, Saat 114514 identisch mit beetle_condiff_roberta_batch16_lr2e5: $REPRO_ENC"
  } > "$OUT/REPRO_CHECK.txt"
fi
echo "Reproduktionsprobe: Llama=$REPRO_LLAMA  Encoder=$REPRO_ENC"

# =====================================================================
# 1  CONDIFF mit Kontext, Llama-3.2-1B
#    Gegenstueck: *_seqclass_ctx_llama1b* (vorhanden, gleiche Umgebung)
# =====================================================================
if hat 1; then
  echo "=== Stufe 1: CONDIFF mit Kontext, Llama-3.2-1B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_condiff_ctx_llama1b$(sfx $SEED)" "$BM" --base_model "$L1" \
        --span_fuse_type p-condiff --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 1 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 2  Encoder-Saaten
#    Je Lernrate eine Dreiergruppe aus derselben Umgebung:
#    Saat 114514 = vorhandener Lauf *_batch16_lr<rate> (transformers 4.57.6),
#    neu sind Saat 1 und 2. SciEntsBank-BERT bei 5e-5 fehlt bisher ganz
#    und bekommt hier auch Saat 114514.
#    Weicht die Probe ab, wird Saat 114514 ueberall als _seed114514_v2 neu
#    trainiert, damit jede Gruppe aus einer Umgebung stammt.
# =====================================================================
if hat 2; then
  echo "=== Stufe 2: Encoder-Saaten $(jetzt) ==="
  for LR in $ENC_LRS; do
    TAG="${LR//e-/e}"
    for BM in beetle scientsbank; do
      for E in "roberta-base:roberta" "bert-base-uncased:bert"; do
        MP="${E%%:*}"; MN="${E##*:}"
        BASIS="${BM}_condiff_${MN}_batch16_lr${TAG}"
        if [ "$BASIS" = "scientsbank_condiff_bert_batch16_lr5e5" ]; then
          lauf "$BASIS" "$BM" --base_model "$MP" --lr "$LR" --seed 114514 $ENC
        elif [ "$REPRO_ENC" = "nein" ]; then
          lauf "${BASIS}_seed114514_v2" "$BM" --base_model "$MP" --lr "$LR" --seed 114514 $ENC
        fi
        for SEED in 1 2; do
          lauf "${BASIS}_seed${SEED}" "$BM" --base_model "$MP" --lr "$LR" --seed "$SEED" $ENC
        done
      done
    done
  done
  echo "=== STUFE 2 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 3  CONDIFF mit Kontext, Llama-3.2-3B
# =====================================================================
if hat 3; then
  echo "=== Stufe 3: CONDIFF mit Kontext, Llama-3.2-3B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_condiff_ctx_llama3b$(sfx $SEED)" "$BM" --base_model "$L3" \
        --span_fuse_type p-condiff --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 3 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 4  Fester Kopf (p-only) mit Kontext, Llama-3.2-3B
# =====================================================================
if hat 4; then
  echo "=== Stufe 4: Fester Kopf mit Kontext, Llama-3.2-3B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_seqclass_ctx_llama3b$(sfx $SEED)" "$BM" --base_model "$L3" \
        --span_fuse_type p-only --add_context True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 4 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 5  Fester Kopf mit Kontext, Llama-3.2-1B, in dieser Umgebung neu
#    Damit stammen beide Seiten des 1B-Vergleichs sicher aus einer Umgebung.
#    Beetle/114514 ist die Probe aus Stufe P und wird nicht doppelt trainiert.
# =====================================================================
if hat 5; then
  if [ "$STUFE5" = "nie" ]; then
    echo "=== Stufe 5 abgeschaltet (STUFE5=nie) ==="
  elif [ "$STUFE5" = "auto" ] && [ "$REPRO_LLAMA" = "ja" ]; then
    echo "=== Stufe 5 nicht noetig: Probe identisch mit dem alten Lauf (erzwingen: STUFE5=immer) ==="
  else
    echo "=== Stufe 5: Fester Kopf mit Kontext, Llama-3.2-1B neu (Probe: $REPRO_LLAMA) $(jetzt) ==="
    for BM in beetle scientsbank; do
      for SEED in 114514 1 2; do
        lauf "${BM}_seqclass_ctx_llama1b_seed${SEED}_v2" "$BM" --base_model "$L1" \
          --span_fuse_type p-only --add_context True --seed "$SEED" $DEC
      done
    done
    echo "=== STUFE 5 FERTIG $(jetzt) ==="
  fi
fi

# =====================================================================
# 6  Fester Kopf mit Kontext, ohne Rubriken, Llama-3.2-3B
#    vervollstaendigt das 2x2-Design (Rubriken x Kontext) fuer 3B
# =====================================================================
if hat 6; then
  echo "=== Stufe 6: Fester Kopf mit Kontext ohne Rubriken, Llama-3.2-3B $(jetzt) ==="
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      lauf "${BM}_seqclass_ctx_norub_llama3b$(sfx $SEED)" "$BM" --base_model "$L3" \
        --span_fuse_type p-only --add_context True --drop_all_rubrics True --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 6 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 7  Fester Kopf ohne Kontext, ohne Rubriken, Llama-3.2-3B, Beetle
#    letzte fehlende 2x2-Zelle fuer 3B (SciEntsBank liegt vor)
# =====================================================================
if hat 7; then
  echo "=== Stufe 7: Fester Kopf ohne Rubriken, Llama-3.2-3B, Beetle $(jetzt) ==="
  for SEED in 114514 1 2; do
    lauf "beetle_seqclass_norub_llama3b$(sfx $SEED)" beetle --base_model "$L3" \
      --span_fuse_type p-only --drop_all_rubrics True --seed "$SEED" $DEC
  done
  echo "=== STUFE 7 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 8  ASAP-SAS mit Kontext, CONDIFF, Llama-3.2-1B
#    Ein Training je Saat mit train_multi.py wie transfer_asap_condiff_llama1b*:
#    Training und Modellauswahl auf ASAP-SAS, Test ohne Nachtraining auf
#    ASAP-SAS (UA), Beetle und SciEntsBank. Gegenstuecke ohne Kontext:
#    asap_condiff_llama1b* (in-domain), transfer_asap_condiff_llama1b* (Transfer).
#    Die ASAP-Testwerte werden zusaetzlich als asap_condiff_ctx_llama1b*
#    mit den Dateinamen von train.py abgelegt (Herkunft in HERKUNFT.txt).
# =====================================================================
asap_auszug() {                # asap_auszug <transferlauf> <ziel>
  local t="$1" a="$2" e
  [[ " ${ERW_NAME[*]-} " == *" $a "* ]] || { ERW_NAME+=("$a"); ERW_BM+=("asap_sas"); }
  fertig "$a" asap_sas && return 0
  if [ "$TROCKEN" = "1" ]; then echo "[auszug]  $a  aus  $t (ASAP-Testwerte)"; return 0; fi
  fertig "$t" transfer_asap || return 0
  mkdir -p "$OUT/$a/predictions"
  for e in predictions.csv metrics.json per_question_metrics.json; do
    cp "$OUT/$t/predictions/asap_sas_test_ua_$e" "$OUT/$a/predictions/test_ua_$e"
  done
  cp "$OUT/$t/training_args.json" "$OUT/$t/adapter_config.json" "$OUT/$t/config.json" "$OUT/$a/" 2>/dev/null
  {
    echo "ASAP-SAS-Testwerte (UA) aus dem Lauf $t (scripts_asag/train_multi.py,"
    echo "--train_tasks asap_sas --eval_tasks asap_sas --test_tasks asap_sas beetle scientsbank)."
    echo "Datenaufteilung, Modell und Auswertung wie scripts_asag/train.py --benchmark asap_sas."
    echo "Abweichend: die Vorhersage-CSV hat vorn die Spalten benchmark und split,"
    echo "die Metrikdatei zusaetzlich loss."
  } > "$OUT/$a/HERKUNFT.txt"
  echo "    ASAP-Testwerte abgelegt als $a: $(kurzwerte "$a" asap_sas)"
  sichern
}
if hat 8; then
  echo "=== Stufe 8: ASAP-SAS mit Kontext, Llama-3.2-1B (in-domain und Transfer) $(jetzt) ==="
  for SEED in 114514 1 2; do
    T="transfer_asap_condiff_ctx_llama1b$(sfx $SEED)"
    lauf "$T" transfer_asap --base_model "$L1" \
      --span_fuse_type p-condiff --add_context True --seed "$SEED" $DEC
    asap_auszug "$T" "asap_condiff_ctx_llama1b$(sfx $SEED)"
  done
  echo "=== STUFE 8 FERTIG $(jetzt) ==="
fi

# =====================================================================
# 9  TCONCAT und DIFF, Llama-3.2-1B, ohne Kontext (wie die Hauptlaeufe)
#    TCONCAT Saat 114514 liegt vor (transformers 4.57.6), neu sind Saat 1 und 2.
#    Probe: TCONCAT Beetle 114514 neu als _seed114514_v2. Weicht sie ab, wird
#    auch SciEntsBank 114514 neu trainiert, dann bilden _seed114514_v2 + _seed1
#    + _seed2 die Gruppe. DIFF gab es fuer 1B bisher nicht: alle 3 Saaten neu.
# =====================================================================
if hat 9; then
  echo "=== Stufe 9: TCONCAT und DIFF, Llama-3.2-1B $(jetzt) ==="
  PROBE_TC="beetle_tconcat_llama1b_seed114514_v2"
  REF_TC="ua:0.6858399278150571:0.7230581915407819:0.7403189066059226 uq:0.502336921843634:0.5714842491928308:0.6043956043956044"
  lauf "$PROBE_TC" beetle --base_model "$L1" --span_fuse_type t-concat --seed 114514 $DEC
  REPRO_TC=$(vergleich "$PROBE_TC" "$REF_TC")
  if [ "$TROCKEN" != "1" ] && [ "$REPRO_TC" != "offen" ]; then
    echo "Llama-1B TCONCAT, Beetle, Saat 114514 identisch mit beetle_tconcat_llama1b: $REPRO_TC" > "$OUT/REPRO_CHECK.txt"
  fi
  echo "Reproduktionsprobe TCONCAT: $REPRO_TC"
  for BM in beetle scientsbank; do
    if [ "$BM" = "scientsbank" ] && [ "$REPRO_TC" = "nein" ]; then
      lauf "scientsbank_tconcat_llama1b_seed114514_v2" scientsbank --base_model "$L1" \
        --span_fuse_type t-concat --seed 114514 $DEC
    fi
    for SEED in 1 2; do
      lauf "${BM}_tconcat_llama1b_seed${SEED}" "$BM" --base_model "$L1" \
        --span_fuse_type t-concat --seed "$SEED" $DEC
    done
    for SEED in 114514 1 2; do
      lauf "${BM}_diff_llama1b$(sfx $SEED)" "$BM" --base_model "$L1" \
        --span_fuse_type p-diff --seed "$SEED" $DEC
    done
  done
  echo "=== STUFE 9 FERTIG $(jetzt) ==="
fi

sichern
pruefen
exit $?
