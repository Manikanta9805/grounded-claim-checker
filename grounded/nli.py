from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class NliScores:
    entailment: float
    contradiction: float
    neutral: float


class NliModel(Protocol):
    def predict(self, premise: str, hypothesis: str) -> NliScores: ...
    def predict_many(self, pairs: list[tuple[str, str]]) -> list[NliScores]: ...


class DebertaNli:
    """Lazy local cross-encoder NLI adapter.

    Install the optional `nli` dependency and pre-fetch the model artifact. The
    checker does not download model files implicitly during evaluation.
    """

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError("Install the nli extra: pip install -e '.[nli]'") from exc
        self.model = CrossEncoder(model_path, device=device, local_files_only=True)
        self.model_path = model_path
        labels = self.model.model.config.id2label
        self.label_indexes = {str(name).casefold(): int(index) for index, name in labels.items()}
        for required in ("entailment", "contradiction", "neutral"):
            if not any(required in name for name in self.label_indexes):
                raise ValueError(f"NLI checkpoint does not expose the {required} label: {labels}")

    def predict(self, premise: str, hypothesis: str) -> NliScores:
        return self.predict_many([(premise, hypothesis)])[0]

    def predict_many(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        if not pairs:
            return []
        logits_batch = self.model.predict(pairs, apply_softmax=True, show_progress_bar=False)
        def value(label: str) -> float:
            index = next(i for name, i in self.label_indexes.items() if label in name)
            return index
        entailment_i, contradiction_i, neutral_i = value("entailment"), value("contradiction"), value("neutral")
        return [NliScores(float(logits[entailment_i]), float(logits[contradiction_i]), float(logits[neutral_i]))
                for logits in logits_batch]
