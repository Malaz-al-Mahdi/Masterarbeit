# -*- coding: utf-8 -*-
"""
M3 Rubrik-Permutation: ein trainiertes Span-Modell gepaart
auswerten, jeweils dasselbe Modell mit und ohne veraenderte Rubriktexte.

Aufruf im Code-Ordner (/workspace/Jolssen), nach dem Training. Die Adapter
liegen im Laufordner (adapter_model.safetensors, non_peft_params.bin):

    python eval_rubrik_perm.py --cp_dir results/beetle_condiff_llama1b_seed1_v2

Fuer jeden Testsplit (test_ua, test_uq, bei SciEntsBank auch test_ud) entstehen
in <cp_dir>/predictions/ je *_predictions.csv, *_metrics.json und
*_per_question_metrics.json mit diesen Praefixen:

  normal_    unveraendert, Modell neu geladen. Muss den Dateien test_<split>_*
             aus dem Training gleichen (Pruefung in m3_check.json).
  permpos_   Die Rubriktexte jeder Instanz werden fixpunktfrei permutiert: An
             Position k steht der Text tau_pi(k). Spans, Reihenfolge der
             Positionen und Referenzstufe bleiben unveraendert. Vorhersage =
             Stufe der gewaehlten Position.
  permtext_  Dieselbe Vorwaertsrechnung wie permpos_, aber Vorhersage = Stufe
             des Textes, der an der gewaehlten Position stand (Spalte perm_src).
  fremd_     Rubriktexte einer anderen Frage mit denselben Stufen (bei
             SciEntsBank getrennt nach {0,1,2} und {0,2}), Vorhersage = Stufe
             der Position. Spender: naechste Frage in sortierter Reihenfolge.

Liest ein Modell die Stufe nur aus der Position, bleibt permpos_ gleich normal_
und permtext_ faellt. Liest es den Rubriktext, faellt permpos_ und permtext_
bleibt hoch. Die Permutation haengt nur von Benchmark, Instanz-ID und Frage ab,
nicht von der Saat: alle Modelle sehen dieselben permutierten Eingaben.

Am Ende steht <cp_dir>/predictions/m3_fertig.json (Marker fuer das Startskript).
Training, Modellcode und die Dateien test_<split>_* bleiben unberuehrt.
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import datasets  # noqa: E402
import pandas as pd  # noqa: E402
from transformers import HfArgumentParser  # noqa: E402

from scripts_asag.train import TaskArguments, load_args_from_checkpoint  # noqa: E402
from scripts_asag.alice_label_remap import remap_predictions_to_original_alice_labels  # noqa: E402
from scripts_asag.data_processing.data_prep import DataPipeline  # noqa: E402
from trainer import AsagTrainingArguments, ModelLoader  # noqa: E402
from modelling.modelling_utils import BackwardSupportedArguments  # noqa: E402
from utils import set_seed, evaluate, eval_report, save_report, per_qid_metrics, clear_gpu_memory  # noqa: E402

SALZ = "m3-rubrik-permutation-v1"
MODI = ("normal", "perm", "fremd")


# ----------------------------------------------------------------------------
# Permutation und Spender
# ----------------------------------------------------------------------------
_FIXPUNKTFREI = {}


def fixpunktfrei(k):
    if k not in _FIXPUNKTFREI:
        _FIXPUNKTFREI[k] = [p for p in itertools.permutations(range(k)) if all(p[i] != i for i in range(k))]
    return _FIXPUNKTFREI[k]


def waehle_permutation(schluessel, k):
    """Deterministische fixpunktfreie Permutation von range(k)."""
    kandidaten = fixpunktfrei(k)
    h = int(hashlib.sha256(f"{SALZ}|{schluessel}".encode("utf-8")).hexdigest()[:16], 16)
    return list(kandidaten[h % len(kandidaten)])


def spender_tabelle(loader):
    """Frage -> Rubrikliste einer anderen Frage mit denselben Stufen."""
    eintraege = {}
    for qid, meta in loader.question_meta.items():
        rubriken = meta.get("rubrics")
        if not rubriken:
            continue
        items = loader._rubric_items(rubriken)
        stufen = tuple(loader._normalize_level(k) for k, _ in items)
        eintraege[str(qid)] = (stufen, [v for _, v in items])
    gruppen = {}
    for qid in sorted(eintraege):
        gruppen.setdefault(eintraege[qid][0], []).append(qid)
    tabelle = {}
    for stufen, qids in gruppen.items():
        if len(qids) < 2:
            continue
        for i, qid in enumerate(qids):
            spender = qids[(i + 1) % len(qids)]
            tabelle[qid] = (spender, eintraege[spender][1])
    return tabelle


def eingriff_perm(self, example):
    ls = self.benchmark_meta["label_semantics"]
    rubriken = example.get(ls, [])
    if not isinstance(rubriken, list):
        rubriken = [rubriken]
    neu = dict(example)
    k = len(rubriken)
    if k <= 1:
        neu["perm_src"] = list(range(k))
        return neu
    p = waehle_permutation(f"{self.benchmark}|{example.get('id')}|{example.get('question_id')}", k)
    neu[ls] = [rubriken[i] for i in p]
    neu["perm_src"] = p          # Position j zeigt den Text der Position p[j]
    return neu


def eingriff_fremd(tabelle):
    def f(self, example):
        ls = self.benchmark_meta["label_semantics"]
        rubriken = example.get(ls, [])
        if not isinstance(rubriken, list):
            rubriken = [rubriken]
        neu = dict(example)
        eintrag = tabelle.get(str(example.get("question_id")))
        if eintrag is None or len(eintrag[1]) != len(rubriken):
            raise ValueError(f"Kein passender Spender fuer Frage {example.get('question_id')!r}")
        neu[ls] = list(eintrag[1])
        neu["fremd_qid"] = eintrag[0]
        return neu
    return f


# ----------------------------------------------------------------------------
# Argumente wie scripts_asag/train.py --test_only
# ----------------------------------------------------------------------------
def argumente(cp_dir, arbeitsordner):
    cfg = json.load(open(os.path.join(cp_dir, "config.json"), encoding="utf-8"))
    ta = json.load(open(os.path.join(cp_dir, "training_args.json"), encoding="utf-8"))
    parser = HfArgumentParser((TaskArguments, AsagTrainingArguments, BackwardSupportedArguments))
    argv = [
        "--benchmark", ta["benchmark"], "--base_model", ta["base_model"],
        "--model_class", ta.get("model_class", "span"),
        "--span_fuse_type", cfg["span_fuse_type"],
        "--test_only", "True", "--cp_dir", cp_dir, "--save_dir", arbeitsordner,
        "--multi_gpu", "False",   # Standard True startet sonst einen NCCL-Prozess
    ]
    task_args, train_args, custom = parser.parse_args_into_dataclasses(args=argv)
    train_args, task_args = load_args_from_checkpoint(cp_dir, train_args, task_args)
    return task_args, train_args, custom, cfg


def pipeline(task_args, custom):
    return DataPipeline(
        base_model=task_args.base_model,
        benchmark=task_args.benchmark,
        train_frac=task_args.train_frac,
        add_context=task_args.add_context,
        add_suffix=task_args.add_suffix,
        random_suffix=task_args.random_suffix,
        use_translated_prompts=task_args.use_translated_prompts,
        random_solution=task_args.random_solution,
        model_class=task_args.model_class,
        span_fuse_type=custom.span_fuse_type,
        test_drop_rub=task_args.test_drop_rub,
        train_drop_rub=task_args.train_drop_rub,
        flip_levels=task_args.flip_levels,
        drop_all_rubrics=task_args.drop_all_rubrics,
        rub_shuffle=False,
        label_names_only=task_args.label_names_only,
        seed=task_args.seed,
    )


def speichern(df, pred_dir, praefix):
    df.to_csv(os.path.join(pred_dir, f"{praefix}_predictions.csv"), index=False)
    m = eval_report(df)
    save_report(m, os.path.join(pred_dir, f"{praefix}_metrics.json"))
    save_report(per_qid_metrics(df), os.path.join(pred_dir, f"{praefix}_per_question_metrics.json"))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cp_dir", required=True)
    ap.add_argument("--arbeitsordner", default=None, help="Ordner fuer config.json des Ladevorgangs (nicht der Laufordner)")
    a = ap.parse_args()

    datasets.disable_caching()
    cp_dir = a.cp_dir.rstrip("/")
    name = os.path.basename(cp_dir)
    arbeitsordner = a.arbeitsordner or os.path.join("/tmp", "m3_eval", name)
    os.makedirs(arbeitsordner, exist_ok=True)
    pred_dir = os.path.join(cp_dir, "predictions")
    if not os.path.exists(os.path.join(cp_dir, "adapter_model.safetensors")):
        raise SystemExit(f"Keine Adapter-Gewichte in {cp_dir}")

    task_args, train_args, custom, cfg = argumente(cp_dir, arbeitsordner)
    if cfg.get("span_fuse_type") == "p-only":
        raise SystemExit("Fester Kopf (p-only): keine Rubrik-Spans, Permutationstest nicht definiert")
    print(f"M3 {name}: {task_args.benchmark}, {task_args.base_model}, Saat {task_args.seed}, "
          f"{cfg.get('span_fuse_type')}, Kontext {task_args.add_context}")
    set_seed(task_args.seed)

    p0 = pipeline(task_args, custom)
    loader = ModelLoader(task_args, train_args, custom_model_args=custom, device_map={"": 0}, data_pipeline=p0)
    use_lora = bool(train_args.use_lora)
    model = loader.load_model(cp_dir, use_lora=use_lora)
    collate = p0.get_collate_fn()
    tabelle = spender_tabelle(p0.data_loader)

    check = {"lauf": name, "salz": SALZ, "splits": {}}
    for modus in MODI:
        pipe = pipeline(task_args, custom)
        if modus == "perm":
            pipe.rub_shuffle = True
            pipe._apply_rub_shuffle = types.MethodType(eingriff_perm, pipe)
        elif modus == "fremd":
            pipe.rub_shuffle = True
            pipe._apply_rub_shuffle = types.MethodType(eingriff_fremd(tabelle), pipe)
        _, _, tests = pipe.get_datasets(test_only=True)
        tests = tests if isinstance(tests, dict) else {"test": tests}
        for split, ds in tests.items():
            print(f"  {modus} {split}: {len(ds)} Instanzen")
            df, _ = evaluate(model, ds, batch_size=train_args.batch_size,
                             collate_fn=lambda x: collate(x, return_meta=True))
            df, _ = remap_predictions_to_original_alice_labels(df, benchmark=task_args.benchmark)
            if "id" in df.columns and "id" in ds.column_names:
                assert list(df["id"]) == list(ds["id"]), "Reihenfolge der Vorhersagen weicht ab"
            c = check["splits"].setdefault(split, {})
            if modus == "normal":
                m = speichern(df, pred_dir, f"normal_{split}")
                alt_m = json.load(open(os.path.join(pred_dir, f"{split}_metrics.json")))
                alt_df = pd.read_csv(os.path.join(pred_dir, f"{split}_predictions.csv"))
                c["metriken_gleich"] = all(abs(m[k] - alt_m[k]) <= 1e-9 for k in ("qwk", "f1", "accuracy"))
                c["vorhersagen_gleich"] = list(alt_df["pred_id"]) == list(df["pred_id"])
                c["normal"] = m
            elif modus == "perm":
                c["permpos"] = speichern(df, pred_dir, f"permpos_{split}")
                maps, perms = ds["rubric_index_map"], ds["perm_src"]
                text = []
                for pid, mp, pp in zip(df["pred_id"], maps, perms):
                    mp = [int(v) for v in mp]
                    pos = mp.index(int(pid))
                    text.append(int(mp[pp[pos]]))
                dt = df.copy()
                dt["pred_id"] = text
                dt["perm_src"] = [json.dumps(list(p)) for p in perms]
                c["permtext"] = speichern(dt, pred_dir, f"permtext_{split}")
                c["anteil_fixpunktfrei"] = sum(all(p[i] != i for i in range(len(p))) for p in perms) / len(perms)
            else:
                df["fremd_qid"] = ds["fremd_qid"]
                c["fremd"] = speichern(df, pred_dir, f"fremd_{split}")
            print(f"    QWK {c.get(modus if modus != 'perm' else 'permpos', {}).get('qwk', float('nan')):.4f}"
                  + (f"  Text {c['permtext']['qwk']:.4f}" if modus == "perm" else ""))
        del pipe
    save_report(check, os.path.join(pred_dir, "m3_check.json"))
    with open(os.path.join(pred_dir, "m3_fertig.json"), "w", encoding="utf-8") as f:
        json.dump({s: sorted(v.keys()) for s, v in check["splits"].items()}, f, indent=2)
    zeilen = []
    for split, c in check["splits"].items():
        zeilen.append(f"{split.replace('test_', '')} {c['normal']['qwk']:.3f}/{c['permpos']['qwk']:.3f}/"
                      f"{c['permtext']['qwk']:.3f}/{c['fremd']['qwk']:.3f}"
                      + ("" if c["metriken_gleich"] and c["vorhersagen_gleich"] else " (normal weicht ab)"))
    print("M3 QWK normal/permpos/permtext/fremd: " + "  ".join(zeilen))
    del model
    clear_gpu_memory()


if __name__ == "__main__":
    main()
