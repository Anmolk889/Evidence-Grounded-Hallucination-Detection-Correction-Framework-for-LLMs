"""Trainable hallucination classifiers (labels: SUPPORTED / UNSUPPORTED / CONTRADICTED).

* :class:`SklearnDetector` - CPU-friendly logistic regression over lexical claim/evidence features. Trains in
  milliseconds; used in DEMO_MODE and as the offline "ML detector".
* LoRA transformer classifier - ``train_lora_detector`` fine-tunes a small encoder (default ``answerdotai/ModernBERT-base``)
  with PEFT/LoRA on (claim, evidence) pairs; :class:`LoraDetector` loads the saved adapter for inference.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from app.schemas import DETECTOR_LABELS, ID2LABEL, LABEL2ID
from app.utils.helpers import get_logger, set_seed
from app.utils.lexical import FEATURE_NAMES_FULL, feature_vector

logger = get_logger(__name__)


# ------------------------------------------------------------------------------------------------ sklearn
class SklearnDetector:
    name = "sklearn"

    def __init__(self) -> None:
        self.pipeline = None
        self.classes_: List[str] = list(DETECTOR_LABELS)

    @staticmethod
    def featurize(claims: Sequence[str], contexts: Sequence[str]) -> np.ndarray:
        return np.array([feature_vector(c, ctx) for c, ctx in zip(claims, contexts)], dtype="float64")

    def fit(self, records: List[Dict[str, Any]]) -> "SklearnDetector":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = self.featurize([r["claim"] for r in records], [r["context"] for r in records])
        y = np.array([LABEL2ID[r["label"]] for r in records])
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced"))
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, claims: Sequence[str], contexts: Sequence[str]) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("SklearnDetector is not trained. Run: python scripts/train_detector.py")
        raw = self.pipeline.predict_proba(self.featurize(claims, contexts))
        out = np.zeros((len(claims), len(DETECTOR_LABELS)))
        for col, cls in enumerate(self.pipeline.classes_):
            out[:, int(cls)] = raw[:, col]
        return out

    def save(self, path: str | Path) -> Path:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "features": FEATURE_NAMES_FULL, "labels": DETECTOR_LABELS}, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SklearnDetector":
        import joblib

        obj = cls()
        blob = joblib.load(path)
        obj.pipeline = blob["pipeline"]
        return obj


# ------------------------------------------------------------------------------------------------ LoRA
_TARGET_CANDIDATES = [["Wqkv"], ["query", "value"], ["query_proj", "value_proj"], ["q_lin", "v_lin"], ["q_proj", "v_proj"], ["c_attn"]]


def default_target_modules(model: Any) -> List[str]:
    """Pick LoRA target modules that actually exist in the model (works for BERT/RoBERTa/DeBERTa/DistilBERT/LLaMA-style)."""
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    for group in _TARGET_CANDIDATES:
        if all(t in names for t in group):
            return group
    raise ValueError("Could not infer LoRA target modules for this architecture; pass target_modules explicitly.")


def _pair_encode(tokenizer, claims: List[str], contexts: List[str], max_length: int):
    return tokenizer(claims, contexts, truncation="longest_first", max_length=max_length, padding=False)


def records_to_dataset(records: List[Dict[str, Any]], tokenizer, max_length: int = 256):
    """Tokenised ``datasets.Dataset`` with columns input_ids / attention_mask / labels."""
    from datasets import Dataset

    ds = Dataset.from_list([{"claim": r["claim"], "context": r["context"] or "", "labels": LABEL2ID[r["label"]]} for r in records])

    def tok(batch):
        return _pair_encode(tokenizer, batch["claim"], batch["context"], max_length)

    return ds.map(tok, batched=True, remove_columns=["claim", "context"])


def compute_classification_metrics(eval_pred) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, preds)), "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}


def train_lora_detector(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    base_model: str = "answerdotai/ModernBERT-base",
    output_dir: str | Path = "models/lora_detector",
    epochs: float = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-4,
    max_length: int = 512,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    seed: int = 42,
    use_class_weights: bool = True,
    max_train_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Fine-tune ``base_model`` with LoRA as a 3-way sequence classifier and save the adapter to ``output_dir``."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

    set_seed(seed)
    if max_train_samples and len(train_records) > max_train_samples:
        import random

        train_records = random.Random(seed).sample(train_records, max_train_samples)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=len(DETECTOR_LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    targets = default_target_modules(model)
    # ModernBERT has a separate pooler/dense head as well as classifier.
    # Persist all randomly initialized head weights, not only the last linear layer.
    head_modules = [n for n in ("head", "classifier", "score") if hasattr(model, n)]
    lora_cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=targets, bias="none", modules_to_save=head_modules or None)
    model = get_peft_model(model, lora_cfg)
    trainable, total = model.get_nb_trainable_parameters()

    train_ds = records_to_dataset(train_records, tokenizer, max_length)
    val_ds = records_to_dataset(val_records, tokenizer, max_length) if val_records else None

    weights = None
    if use_class_weights:
        counts = np.bincount([LABEL2ID[r["label"]] for r in train_records], minlength=len(DETECTOR_LABELS)).astype("float64")
        counts[counts == 0] = 1.0
        weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
            logits = outputs.logits
            w = weights.to(logits.device) if weights is not None else None
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=w)
            return (loss, outputs) if return_outputs else loss

    arg_names = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in arg_names else "evaluation_strategy"
    kwargs: Dict[str, Any] = dict(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=seed,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        use_cpu=not torch.cuda.is_available() if "use_cpu" in arg_names else False,
        remove_unused_columns=False,
        **{eval_key: "epoch" if val_ds is not None else "no"},
    )
    kwargs = {k: v for k, v in kwargs.items() if k in arg_names}
    trainer = WeightedTrainer(
        model=model,
        args=TrainingArguments(**kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_classification_metrics,
    )
    train_out = trainer.train()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    summary = {
        "base_model": base_model,
        "target_modules": targets,
        "lora": {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout},
        "trainable_params": int(trainable),
        "total_params": int(total),
        "train_samples": len(train_records),
        "val_samples": len(val_records or []),
        "epochs": epochs,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "train_loss": float(train_out.training_loss),
        "eval": trainer.evaluate() if val_ds is not None else {},
        "labels": DETECTOR_LABELS,
        "max_length": max_length,
    }
    (output_dir / "detector_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("LoRA adapter saved to %s (trainable %s / %s params)", output_dir, trainable, total)
    return summary


class LoraDetector:
    """Inference wrapper: base encoder + saved LoRA adapter -> class probabilities."""

    name = "lora"

    def __init__(self, adapter_path: str | Path, base_model: Optional[str] = None, max_length: Optional[int] = None, device: Optional[str] = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        adapter_path = Path(adapter_path)
        cfg_p = adapter_path / "detector_config.json"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        adapter_cfg = adapter_path / "adapter_config.json"
        declared = cfg.get("base_model") or (json.loads(adapter_cfg.read_text()).get("base_model_name_or_path") if adapter_cfg.exists() else None)
        if base_model and declared and base_model != declared:
            raise ValueError(f"Adapter was trained on {declared}, not {base_model}. Retrain or use its original base model.")
        base_model = base_model or declared
        if not base_model:
            adapter_cfg = adapter_path / "adapter_config.json"
            if adapter_cfg.exists():
                base_model = json.loads(adapter_cfg.read_text()).get("base_model_name_or_path")
        if not base_model:
            raise ValueError("Base model unknown: set DETECTOR_MODEL in .env or keep detector_config.json next to the adapter.")
        self.max_length = max_length or cfg.get("max_length", 256)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok_src = adapter_path if (adapter_path / "tokenizer_config.json").exists() else base_model
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_src))
        base = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=len(DETECTOR_LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
        self.model = PeftModel.from_pretrained(base, str(adapter_path)).to(self.device).eval()
        self._torch = torch

    def predict_proba(self, claims: Sequence[str], contexts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        torch = self._torch
        out: List[np.ndarray] = []
        for i in range(0, len(claims), batch_size):
            enc = self.tokenizer(list(claims[i : i + batch_size]), [c or "" for c in contexts[i : i + batch_size]], truncation="longest_first", max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(DETECTOR_LABELS)))
