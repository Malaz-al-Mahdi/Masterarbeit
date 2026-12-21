#!/usr/bin/env bash
# =====================================================================
# Offene Trainingslaeufe der Masterarbeit, gesammelt nach dem Korrekturlauf.
#
# Aus RUSPAN/ heraus starten:   bash run_offene_trainings.sh A B
# Ohne Argument laeuft nur Stufe A.
#
# Stufen:
#   A  RoBERTa-Lernratenreihe        6 Laeufe   PFLICHT
#   B  bidirfull auf Llama-1B        4 Laeufe   stark empfohlen
#   C  NO-ALIGN (l-only)             6 Laeufe   erweitert Abschnitt 5.5
#   D  DIFF (p-diff)                 6 Laeufe   vervollstaendigt Abschnitt 5.4
#   E  RIM und RIM+Reindexing        8 Laeufe   schliesst die Luecke zum Paper
#
# Mistral-7B kommt nicht vor: Der Fokus der Arbeit liegt auf 1B und 3B.
# =====================================================================
set -u
STUFEN="${*:-A}"
OUT="results"
LOG="logs_offene_trainings"
mkdir -p "$LOG" "$OUT"

# --- Umgebung pruefen ---------------------------------------------------
# Die vorhandenen Vergleichslaeufe (u.a. bidirfull_llama1b, condiff_llama3b)
# liefen unter transformers 4.57.6. Abschnitt 5.2 der Arbeit zeigt, dass ein
# Versionswechsel bis zu 0,060 QWK ausmacht. Neue Saaten in einer anderen
# Umgebung wuerden eine Drei-Saat-Gruppe unbrauchbar machen.
# Nur bewusst uebergehen mit:  ERLAUBE_ANDERE_VERSION=1 bash run_offene_trainings.sh ...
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
printf "torch=%s\ntransformers=%s\npeft=%s\n" "$IST_TORCH" "$IST_TF" "$IST_PEFT" > "$OUT/ENVIRONMENT_VERSIONS.txt"

hat() { [[ " $STUFEN " == *" $1 "* ]]; }

# --- gemeinsame Einstellungen der Decoder-Laeufe ------------------------
# Achtung: use_lora, bf16 und max_epoch haben ungeeignete Defaults
# (False/False/3) und muessen gesetzt werden.
DEC="--model_class span --max_epoch 5 --lr 5e-5 \
 --batch_size 4 --gradient_accumulation_steps 4 \
 --lora_rank 64 --lora_alpha 64 --use_lora True --bf16 True \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"

# --- gemeinsame Einstellungen der Encoder-Laeufe ------------------------
# Entspricht exakt der Konfiguration der vorhandenen BERT-Lernratenreihe.
ENC="--model_class span --span_fuse_type p-condiff --max_epoch 10 \
 --batch_size 16 --gradient_accumulation_steps 1 \
 --use_lora False --bf16 False --seed 114514 \
 --patience 3 --warmup_ratio 0.01 --weight_decay 0.01 --clip_norm 1.0 \
 --multi_gpu False"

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
# A  RoBERTa-Lernratenreihe
# ---------------------------------------------------------------------
# Grund: Tabelle 5.20 der Arbeit berichtet sechs RoBERTa-Werte ueber vier
# Lernraten. In results/ und in saemtlichen Archiven existieren aber nur
# die drei Hauptlaeufe. Die Zeile hat derzeit keine Datengrundlage.
# Das sind die billigsten Laeufe der Arbeit: 125M Parameter, 512 Token,
# kein LoRA.
# =====================================================================
if hat A; then
  for BM in beetle scientsbank; do
    for LR in 1e-5 2e-5 5e-5; do
      TAG="${LR//e-/e}"
      lauf "${BM}_condiff_roberta_batch16_lr${TAG}" \
        --benchmark "$BM" --base_model roberta-base --lr "$LR" $ENC
    done
  done
fi

# =====================================================================
# B  Vollstaendige Bidirektionalitaet auf Llama-3.2-1B, Saaten 1 und 2
# ---------------------------------------------------------------------
# Grund: Der vorhandene Einzellauf verliert auf allen drei SciEntsBank-
# Splits, waehrend dieselbe Bedingung auf 3B gewinnt. Mit einer Saat ist
# das nicht deutbar. Drei Saaten entscheiden, ob die Wirkung der Maske
# vom Benchmark oder vom Backbone abhaengt (Abschnitt 5.7).
# =====================================================================
if hat B; then
  for BM in beetle scientsbank; do
    for SEED in 1 2; do
      lauf "${BM}_bidirfull_llama1b_seed${SEED}" \
        --benchmark "$BM" --base_model meta-llama/Llama-3.2-1B \
        --span_fuse_type p-condiff --num_bidir_layers 16 --seed "$SEED" $DEC
    done
  done
fi

# =====================================================================
# C  NO-ALIGN (span_fuse_type l-only)
# ---------------------------------------------------------------------
# Grund: Abschnitt 5.5 fragt, ob die Sequenzrepraesentation z oder der
# Antwort-Span t die bessere Bezugsgroesse ist. l-only ist der Grenzfall
# derselben Frage -- es verzichtet ganz auf eine Bezugsgroesse und
# bewertet allein aus der Rubrik-Repraesentation. Der Fusionstyp ist im
# Code vorhanden und wurde bisher nie verwendet. Zugleich Voraussetzung
# fuer Stufe E.
# =====================================================================
if hat C; then
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      SFX=""; [ "$SEED" != "114514" ] && SFX="_seed${SEED}"
      lauf "${BM}_lonly_llama3b${SFX}" \
        --benchmark "$BM" --base_model meta-llama/Llama-3.2-3B \
        --span_fuse_type l-only --seed "$SEED" $DEC
    done
  done
fi

# =====================================================================
# D  DIFF (span_fuse_type p-diff)
# ---------------------------------------------------------------------
# Grund: Abschnitt 5.4 vergleicht CONDIFF, CONCAT und GATE und kommt zu
# dem Ergebnis, die Ausgestaltung der Fusion sei ohne Wirkung. Der Code
# kennt mit p-diff eine vierte Variante, die den Differenzterm allein
# verwendet -- genau die Zerlegung, die CONDIFF von CONCAT trennt. Ohne
# sie bleibt die Aussage auf drei von vier Gliedern der Familie gestuetzt.
# =====================================================================
if hat D; then
  for BM in beetle scientsbank; do
    for SEED in 114514 1 2; do
      SFX=""; [ "$SEED" != "114514" ] && SFX="_seed${SEED}"
      lauf "${BM}_diff_llama3b${SFX}" \
        --benchmark "$BM" --base_model meta-llama/Llama-3.2-3B \
        --span_fuse_type p-diff --seed "$SEED" $DEC
    done
  done
fi

# =====================================================================
# E  Rubric-Independent Mask (RIM) und RIM mit Positions-Reindexierung
# ---------------------------------------------------------------------
# Grund: Abschnitt 4.3.1 beschreibt das Problem, dass jede Rubrik unter
# kausaler Maske die vorangehenden Rubriken sieht und die Stufen dadurch
# asymmetrisch konditioniert sind. Die Arbeit beantwortet das mit
# anteiliger Bidirektionalitaet. Das zugrunde liegende Paper beantwortet
# dasselbe Problem mit einer blockduennen Maske, die jede Rubrik nur den
# Kontext und sich selbst sehen laesst -- im Code als --rim vorhanden und
# bisher nie verwendet. Erster Blick mit einer Saat; bei auffaelligem
# Ergebnis mit den Saaten 1 und 2 wiederholen.
# RIM setzt span_fuse_type l-only voraus (vom Code erzwungen).
# =====================================================================
if hat E; then
  for BM in beetle scientsbank; do
    for MODEL in "meta-llama/Llama-3.2-1B:llama1b" "meta-llama/Llama-3.2-3B:llama3b"; do
      MP="${MODEL%%:*}"; MN="${MODEL##*:}"
      lauf "${BM}_rim_${MN}" \
        --benchmark "$BM" --base_model "$MP" \
        --span_fuse_type l-only --rim True --seed 114514 $DEC
      lauf "${BM}_rimreindex_${MN}" \
        --benchmark "$BM" --base_model "$MP" \
        --span_fuse_type l-only --rim True --reindex_rub True --seed 114514 $DEC
    done
  done
fi

echo
echo "Fertig. Ergebnisse in $OUT/, Protokolle in $LOG/."
echo "Danach einpacken:  tar -czf results_offen.tar.gz \\"
echo "    \$(cd $OUT && ls -d */predictions/.. 2>/dev/null | sort -u)"
