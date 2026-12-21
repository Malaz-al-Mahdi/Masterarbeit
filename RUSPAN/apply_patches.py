# -*- coding: utf-8 -*-
"""
Server-Patches fuer den RUSPAN/Jolssen-Code (vast.ai, torch 2.11.0+cu128,
transformers 4.57.6, peft 0.20.0).

Stand 24.11.2026, sieben Patches.
Genau diese Aenderungen lagen auf den Instanzen, auf denen die Laeufe mit
transformers 4.57.6 entstanden sind. Architektur und Training aendern sie nicht.

  [1] custom_llama.py / custom_mistral.py: Import-Fallbacks
  [2] dieselben Dateien: create_causal_mask ueber inspect.signature aufrufen
  [3] utils.py: Testauswertung in bfloat16 statt float32 (Speicher)
  [4] trainer.py: TrainingArguments nach der Signatur filtern, Eval-Batch setzen
  [5] modelling_utils.py: gradient_checkpointing_enable(**kwargs)
  [6] scripts_asag/train.py: trainiertes Modell vor dem Test aus der GPU nehmen
  [7] data_prep.py: max_length = min(2048, tokenizer.model_max_length)
      -> BERT/RoBERTa 512 Token, Llama weiterhin 2048

Seit 21.12.2026 (M5, fester Kopf auf ASAP-SAS) drei weitere Patches. Sie
aendern nichts, solange --mask_head_levels nicht gesetzt ist und kein fester
Kopf auf ASAP-SAS trainiert wird:

  [8]  modelling_utils.py: Schalter mask_head_levels (Standard False)
  [9]  modelling_span.py: fester Kopf maskiert Logits der Stufen >= K_i
  [10] data_prep.py: fester Kopf auf ASAP-SAS mit 4 statt 3 Logits

Aufruf im Code-Ordner:  python3 apply_patches.py
Mehrfaches Ausfuehren ist unschaedlich. Bei einem nicht gefundenen Muster
endet das Skript mit Fehlercode 1.
"""
import re
import sys
import py_compile

FEHLER = []


def lesen(p):
    # newline=None: CRLF aus einer Windows-Kopie wird beim Lesen zu \n
    with open(p, encoding="utf-8") as f:
        return f.read()


def schreiben(p, s):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


# ---------------------------------------------------------------- [1]
LLAMA_FIX = '''from transformers.utils import logging
try:
    from transformers.utils import auto_docstring
except ImportError:
    def auto_docstring(fn):
        return fn
try:
    from transformers.utils import TransformersKwargs
except ImportError:
    TransformersKwargs = dict
try:
    from transformers.processing_utils import Unpack
except ImportError:
    try:
        from typing import Unpack
    except ImportError:
        class Unpack:
            def __class_getitem__(cls, item):
                return cls'''
for fname in ["modelling/custom_llama.py", "modelling/custom_mistral.py"]:
    src = lesen(fname)
    src2, n = re.subn(
        r'from transformers\.utils import.*?(?=\nfrom transformers\.masking_utils|\nfrom functools|\nfrom transformers\.cache_utils import Dynamic)',
        LLAMA_FIX, src, count=1, flags=re.DOTALL,
    )
    if n == 1:
        schreiben(fname, src2)
        print(f"[1] Imports ok: {fname}")
    else:
        FEHLER.append(f"[1] {fname}: Importblock nicht gefunden")

# ---------------------------------------------------------------- [2]
MASK_RE = re.compile(
    r"            causal_mask = create_causal_mask\(\n"
    r"                config=self\.config,\n"
    r"                inputs?_embeds=inputs_embeds,\n"
    r"                attention_mask=attention_mask,\n"
    r"                cache_position=cache_position,\n"
    r"                past_key_values=past_key_values,\n"
    r"                position_ids=position_ids,\n"
    r"            \)"
)
NEW2 = """            import inspect as _inspect
            _sig = _inspect.signature(create_causal_mask)
            _mask_kw = dict(
                config=self.config,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            if "input_embeds" in _sig.parameters:
                _mask_kw["input_embeds"] = inputs_embeds
            elif "inputs_embeds" in _sig.parameters:
                _mask_kw["inputs_embeds"] = inputs_embeds
            causal_mask = create_causal_mask(**{k: v for k, v in _mask_kw.items() if k in _sig.parameters})"""
for fname in ["modelling/custom_llama.py", "modelling/custom_mistral.py"]:
    src = lesen(fname)
    if "_mask_kw" in src:
        print(f"[2] {fname}: schon gepatcht")
        continue
    src2, n = MASK_RE.subn(NEW2, src, count=1)
    if n == 1:
        schreiben(fname, src2)
        print(f"[2] Maske ok: {fname}")
    else:
        FEHLER.append(f"[2] {fname}: create_causal_mask-Aufruf nicht gefunden")

# ---------------------------------------------------------------- [3]
src = lesen("utils.py")
if "model = model.to(torch.float32)" in src:
    schreiben("utils.py", src.replace("model = model.to(torch.float32)", "model = model.to(torch.bfloat16)"))
    print("[3] utils.py ok")
elif "model = model.to(torch.bfloat16)" in src:
    print("[3] utils.py: schon gepatcht")
else:
    FEHLER.append("[3] utils.py: float32-Zeile nicht gefunden")

# ---------------------------------------------------------------- [4]
src = lesen("trainer.py")
if "train_args_kwargs" in src:
    print("[4] trainer.py: schon gepatcht")
else:
    pattern = re.compile(r"train_args = TrainingArguments\(.*?\n\n        trainer = LoraAwareTrainer\(", flags=re.DOTALL)
    NEW_BLOCK = '''train_args_kwargs = dict(
            num_train_epochs=self.train_args.max_epoch,
            per_device_train_batch_size=self.train_args.batch_size,
            per_device_eval_batch_size=self.train_args.batch_size,
            gradient_accumulation_steps=self.train_args.gradient_accumulation_steps,
            learning_rate=effective_lr_main,
            weight_decay=self.train_args.weight_decay,
            max_grad_norm=self.train_args.clip_norm,
            bf16=self.train_args.bf16,
            lr_scheduler_type="cosine",
            optim="paged_adamw_32bit" if self.is_llm else "adamw_torch",
            remove_unused_columns=False,
            gradient_checkpointing=True if self.is_llm else False,
            gradient_checkpointing_kwargs={"use_reentrant": False} if self.is_llm else None,
            save_total_limit=2,
            label_names=["labels"],
            greater_is_better=True,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
            logging_dir=os.path.join(self.train_args.save_dir, "logs"),
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch",
            output_dir=self.train_args.save_dir,
        )
        import inspect as _inspect
        _ta_params = _inspect.signature(TrainingArguments.__init__).parameters
        if "warmup_ratio" in _ta_params:
            train_args_kwargs["warmup_ratio"] = self.train_args.warmup_ratio
        else:
            train_args_kwargs["warmup_steps"] = self.train_args.warmup_ratio
        train_args_kwargs = {k: v for k, v in train_args_kwargs.items() if k in _ta_params}
        train_args = TrainingArguments(**train_args_kwargs)

        trainer = LoraAwareTrainer('''
    new_src, n = pattern.subn(NEW_BLOCK, src, count=1)
    if n == 1:
        schreiben("trainer.py", new_src)
        print("[4] trainer.py ok")
    else:
        FEHLER.append(f"[4] trainer.py: {n} Treffer statt 1")

# ---------------------------------------------------------------- [5]
src = lesen("modelling/modelling_utils.py")
OLD5 = '''    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing"""
        self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)'''
NEW5 = '''    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        """Enable gradient checkpointing"""
        self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs, **kwargs)'''
if OLD5 in src:
    schreiben("modelling/modelling_utils.py", src.replace(OLD5, NEW5))
    print("[5] modelling_utils.py ok")
elif NEW5 in src:
    print("[5] modelling_utils.py: schon gepatcht")
else:
    FEHLER.append("[5] modelling_utils.py: gradient_checkpointing_enable nicht gefunden")

# ---------------------------------------------------------------- [6]
src = lesen("scripts_asag/train.py")
OLD6 = """    # Evaluate on test datasets
    if not is_main_process():
        return
    test_model = trainer.load_model()"""
NEW6 = """    # Evaluate on test datasets
    if not is_main_process():
        return
    if hasattr(trainer, "model") and trainer.model is not None:
        trainer.model.to("cpu")
        del trainer.model
        clear_gpu_memory()
    test_model = trainer.load_model()"""
if "del trainer.model" in src:
    print("[6] train.py: schon gepatcht")
elif OLD6 in src:
    schreiben("scripts_asag/train.py", src.replace(OLD6, NEW6))
    print("[6] train.py ok")
else:
    FEHLER.append("[6] train.py: Testabschnitt nicht gefunden")

# ---------------------------------------------------------------- [7]
src = lesen("scripts_asag/data_processing/data_prep.py")
# Alle vier Stellen (span und xnet, jeweils BERT- und LLM-Pfad), wie beim
# frueheren "sed s/max_length=2048/max_length=512/g". Fuer den Span-Pfad
# zaehlen encode_spans_bert und encode_spans_llm.
OLD7 = "max_length=2048,"
NEW7 = 'max_length=min(2048, int(getattr(self.tokenizer, "model_max_length", 2048) or 2048)),'
n7 = src.count(OLD7)
if n7:
    schreiben("scripts_asag/data_processing/data_prep.py", src.replace(OLD7, NEW7))
    print(f"[7] data_prep.py: {n7}x max_length encoder-sicher")
elif src.count(NEW7) >= 2:
    print("[7] data_prep.py: schon gepatcht")
else:
    FEHLER.append("[7] data_prep.py: max_length=2048 nicht gefunden")

# ---------------------------------------------------------------- [8]
# Ab 21.12.2026 (M5): Schalter --mask_head_levels fuer den festen Kopf.
# Standard False, fruehere Laeufe rechnen damit unveraendert.
src = lesen("modelling/modelling_utils.py")
OLD8 = """    cl_weight: float = field(
        default=0.0,"""
NEW8 = """    mask_head_levels: bool = field(
        default=False,
        metadata={"help": "p-only: mask head logits of levels >= the item's rubric count K_i (levels 0..K_i-1, ASAP-SAS)."}
    )
    cl_weight: float = field(
        default=0.0,"""
if "mask_head_levels" in src:
    print("[8] modelling_utils.py: schon gepatcht")
elif src.count(OLD8) == 1:
    schreiben("modelling/modelling_utils.py", src.replace(OLD8, NEW8))
    print("[8] modelling_utils.py: Schalter mask_head_levels ok")
else:
    FEHLER.append("[8] modelling_utils.py: cl_weight-Feld nicht gefunden")

# ---------------------------------------------------------------- [9]
src = lesen("modelling/modelling_span.py")
OLD9 = """                pooled_emb=pooled_emb,
            )
            # Direct classification"""
NEW9 = """                pooled_emb=pooled_emb,
            )
            # Fester Kopf mit maskierten Stufen (ASAP-SAS): Logits der Stufen ab der
            # Rubrikzahl K_i der Aufgabe werden in Training und Test ausgeschlossen.
            if getattr(self.config, "mask_head_levels", False) and num_rubrics is not None:
                _k = num_rubrics.to(logits.device).view(-1, 1)
                _pos = torch.arange(logits.shape[1], device=logits.device).view(1, -1)
                logits = logits.masked_fill((_pos >= _k) & (_k > 0), -1e9)
            # Direct classification"""
if "mask_head_levels" in src:
    print("[9] modelling_span.py: schon gepatcht")
elif src.count(OLD9) == 1:
    schreiben("modelling/modelling_span.py", src.replace(OLD9, NEW9))
    print("[9] modelling_span.py: Maskierung des festen Kopfs ok")
else:
    FEHLER.append("[9] modelling_span.py: p-only-Zweig nicht gefunden")

# ---------------------------------------------------------------- [10]
src = lesen("scripts_asag/data_processing/data_prep.py")
OLD10 = """        self.num_labels = self.benchmark_meta.get("num_labels", 3)
"""
NEW10 = """        self.num_labels = self.benchmark_meta.get("num_labels", 3)
        # Fester Kopf auf ASAP-SAS: Items mit drei und vier Stufen (0 bis 3), der
        # Kopf braucht vier Logits. Span-Modelle sind davon nicht betroffen.
        if benchmark == "asap_sas" and model_class == "span" and span_fuse_type == "p-only":
            self.num_labels = 4
"""
if 'benchmark == "asap_sas" and model_class == "span" and span_fuse_type == "p-only"' in src:
    print("[10] data_prep.py: schon gepatcht")
elif src.count(OLD10) == 1:
    schreiben("scripts_asag/data_processing/data_prep.py", src.replace(OLD10, NEW10))
    print("[10] data_prep.py: ASAP-SAS fester Kopf mit 4 Logits ok")
else:
    FEHLER.append("[10] data_prep.py: num_labels-Zeile nicht gefunden")

# ---------------------------------------------------------------- Abschluss
for p in ["trainer.py", "utils.py", "scripts_asag/train.py",
          "scripts_asag/data_processing/data_prep.py",
          "modelling/custom_llama.py", "modelling/custom_mistral.py",
          "modelling/modelling_utils.py", "modelling/modelling_span.py"]:
    try:
        py_compile.compile(p, doraise=True)
    except py_compile.PyCompileError as e:
        FEHLER.append(f"Syntaxfehler in {p}: {e}")

if FEHLER:
    print("\nPATCHES UNVOLLSTAENDIG:")
    for f in FEHLER:
        print("  " + f)
    sys.exit(1)
print("ALLE PATCHES ANGEWENDET")
