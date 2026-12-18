
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed.tensor

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

# Ensure ai-service root is on sys.path when run directly
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from research.reliability import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    assess_prediction_reliability,
)

MODELS_DIR = BASE_DIR / "models"
EXPERIMENTS_DIR = BASE_DIR / "experiments"

BASE_MODEL_NAME = "FacebookAI/roberta-base"
MAX_LENGTH = 256
ID2LABEL = {0: "Non-Stress", 1: "Stress"}
LABEL2ID = {"Non-Stress": 0, "Stress": 1}

VALID_CLIENTS = [
    "client_1",
    "client_2",
    "client_3",
    "client_4",
    "client_5",
]

VALID_MODEL_TYPES = {
    "centralized_lora",
    "federated_global",
    "personalized_ditto",
    "personalized_fedper",
}


class StressInferenceEngine:
    """
    Loads one shared RoBERTa-base backbone and attaches:
    - FedAvg Global adapter
    - Centralized LoRA adapter
    - Five Ditto-LoRA personalized client adapters
    - Five FedPer-LoRA personalized client adapters
    """

    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model: Optional[PeftModel] = None
        self.loaded_adapters: Dict[str, str] = {}

        self.temperatures: Dict[str, float] = {
            "federated_global": 1.0,
            "centralized_lora": 1.0,
            "personalized_ditto": 1.0,
            "personalized_fedper": 1.0,
        }

        self.is_loaded = False

    def _load_temperatures(self) -> None:
        rel_path = EXPERIMENTS_DIR / "reliability_analysis.json"

        if not rel_path.exists():
            raise FileNotFoundError(
                f"Reliability calibration file not found: {rel_path}"
            )

        with open(rel_path, "r", encoding="utf-8") as f:
            rel_data = json.load(f)

        models_rel = rel_data.get("models", {})

        for key in self.temperatures:
            if key not in models_rel:
                raise ValueError(
                    f"Missing calibration temperature for model: {key}"
                )

            temperature = float(
                models_rel[key]["optimal_temperature"]
            )

            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError(
                    f"Invalid calibration temperature for {key}: {temperature}"
                )

            self.temperatures[key] = temperature

    def _validate_checkpoint(self, checkpoint_dir: Path) -> None:
        required_files = [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]

        missing = [
            name for name in required_files
            if not (checkpoint_dir / name).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"Incomplete adapter checkpoint at {checkpoint_dir}. "
                f"Missing files: {missing}"
            )

    def load(self) -> None:
        if self.is_loaded:
            return

        self._load_temperatures()

        global_dir = MODELS_DIR / "federated_global_lora"
        centralized_dir = MODELS_DIR / "centralized_lora"
        ditto_root = MODELS_DIR / "personalized_ditto_lora"
        fedper_root = MODELS_DIR / "personalized_lora"

        required_checkpoints = {
            "federated_global": global_dir,
            "centralized_lora": centralized_dir,
        }

        for model_name, checkpoint_dir in required_checkpoints.items():
            if not checkpoint_dir.is_dir():
                raise FileNotFoundError(
                    f"Required {model_name} checkpoint not found: "
                    f"{checkpoint_dir}"
                )

            self._validate_checkpoint(checkpoint_dir)

        # Validate all personalized client checkpoints before loading.
        for cid in VALID_CLIENTS:
            self._validate_checkpoint(ditto_root / cid)
            self._validate_checkpoint(fedper_root / cid)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(global_dir)
        )

        base_model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_NAME,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

        # Load FedAvg global adapter first.
        self.model = PeftModel.from_pretrained(
            base_model,
            str(global_dir),
            adapter_name="federated_global",
            is_trainable=False,
        )

        self.loaded_adapters["federated_global"] = str(global_dir)

        # Load centralized baseline.
        self.model.load_adapter(
            str(centralized_dir),
            adapter_name="centralized_lora",
        )

        self.loaded_adapters["centralized_lora"] = str(
            centralized_dir
        )

        # Load all Ditto personalized adapters.
        for cid in VALID_CLIENTS:
            checkpoint_dir = ditto_root / cid
            adapter_name = f"ditto_{cid}"

            self.model.load_adapter(
                str(checkpoint_dir),
                adapter_name=adapter_name,
            )

            self.loaded_adapters[adapter_name] = str(
                checkpoint_dir
            )

        # Load all FedPer personalized adapters.
        for cid in VALID_CLIENTS:
            checkpoint_dir = fedper_root / cid
            adapter_name = f"fedper_{cid}"

            self.model.load_adapter(
                str(checkpoint_dir),
                adapter_name=adapter_name,
            )

            self.loaded_adapters[adapter_name] = str(
                checkpoint_dir
            )

        self.model.to(self.device)
        self.model.eval()

        self.is_loaded = True

    def _resolve_adapter_and_temperature(
        self,
        model_type: str,
        client_id: Optional[str],
    ) -> tuple[str, float, str]:

        m_type = (model_type or "").strip().lower()

        if m_type not in VALID_MODEL_TYPES:
            raise ValueError(
                f"Unsupported model_type '{model_type}'. "
                f"Allowed values: {sorted(VALID_MODEL_TYPES)}"
            )

        if m_type == "federated_global":
            return (
                "federated_global",
                self.temperatures["federated_global"],
                "FedAvg Global RoBERTa + LoRA",
            )

        if m_type == "centralized_lora":
            return (
                "centralized_lora",
                self.temperatures["centralized_lora"],
                "Centralized RoBERTa + LoRA",
            )

        if m_type in {
            "personalized_ditto",
            "personalized_fedper",
        }:
            cid = (client_id or "").strip().lower()

            if cid not in VALID_CLIENTS:
                raise ValueError(
                    f"Invalid client_id '{client_id}'. "
                    f"Allowed values: {VALID_CLIENTS}"
                )

            adapter_name = (
                f"ditto_{cid}"
                if m_type == "personalized_ditto"
                else f"fedper_{cid}"
            )

            if adapter_name not in self.loaded_adapters:
                raise RuntimeError(
                    f"Requested adapter is not loaded: {adapter_name}"
                )

            model_label = (
                f"Ditto-LoRA Personalized ({cid})"
                if m_type == "personalized_ditto"
                else f"FedPer-LoRA Personalized ({cid})"
            )

            return (
                adapter_name,
                self.temperatures[m_type],
                model_label,
            )

        raise ValueError(f"Unsupported model type: {m_type}")

    def predict(
        self,
        text: str,
        model_type: str = "personalized_ditto",
        client_id: Optional[str] = "client_2",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> dict:

        cleaned_text = " ".join(str(text).split()).strip()

        if not cleaned_text:
            raise ValueError("Input text cannot be empty.")

        if not 0.50 <= confidence_threshold <= 0.99:
            raise ValueError(
                "confidence_threshold must be between 0.50 and 0.99."
            )

        if not self.is_loaded:
            self.load()

        adapter_name, temperature, model_label = (
            self._resolve_adapter_and_temperature(
                model_type=model_type,
                client_id=client_id,
            )
        )

        self.model.set_adapter(adapter_name)

        encoded = self.tokenizer(
            cleaned_text,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            logits = outputs.logits.float().cpu().numpy()[0]

        result = assess_prediction_reliability(
            logits=logits,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
        )

        result["model_used"] = model_label
        result["adapter_name"] = adapter_name
        result["input_word_count"] = len(cleaned_text.split())

        return result


def _run_self_test() -> None:
    print("Loading StressInferenceEngine (multi-adapter RoBERTa + LoRA)...")

    engine = StressInferenceEngine()
    engine.load()

    print(f"Device: {engine.device}")
    print(
        f"Loaded adapters ({len(engine.loaded_adapters)}): "
        f"{list(engine.loaded_adapters.keys())}"
    )
    print(f"Calibration temperatures: {engine.temperatures}")

    samples = [
        (
            "Clear Stress",
            "I cannot sleep anymore, my chest feels tight every morning, "
            "and I am completely overwhelmed by panic and deadlines.",
        ),
        (
            "Clear Non-Stress",
            "Had a relaxing weekend reading a book in the park "
            "and catching up with an old friend over coffee.",
        ),
        (
            "Borderline / Ambiguous",
            "Work has been busy lately and I have a lot on my plate, "
            "though I think I might manage it next week.",
        ),
    ]

    model_configs = [
        ("personalized_ditto", "client_2"),
        ("personalized_fedper", "client_2"),
        ("federated_global", None),
        ("centralized_lora", None),
    ]

    for label, sample_text in samples:
        print(f"\n[{label}]")

        for model_type, client_id in model_configs:
            result = engine.predict(
                sample_text,
                model_type=model_type,
                client_id=client_id,
            )

            print(
                f"  {result['model_used']:<45} | "
                f"Prediction: {result['prediction']:<10} | "
                f"Confidence: {result['confidence']:.4f} | "
                f"Human Review: {result['needs_human_review']}"
            )

    print("\nStressInferenceEngine self-test PASSED!")


if __name__ == "__main__":
    _run_self_test()
