from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

from src.baseline import RuleBasedCorrector, build_noaccent_map_from_pairs, BaselineResult
from src.error_identification import identify_errors, ErrorItem
from src.utils_text import normalize_whitespace

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(p: str) -> str:
    pp = Path(p)
    return str(pp if pp.is_absolute() else (PROJECT_ROOT / pp))


if TYPE_CHECKING:
    from src.inference import ModelResources


@dataclass
class CompareResult:
    idx: int
    original: str
    baseline_text: str
    lstm_text: str
    baseline_conf: float
    lstm_conf: Optional[float]
    baseline_notes: str
    lstm_notes: str
    baseline_errors: List[ErrorItem]
    lstm_errors: List[ErrorItem]


def read_inputs(path: str) -> List[str]:
    inputs: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip("\n")
            if not s.strip():
                continue
            if "\t" in s:
                s = s.split("\t", 1)[0]
            inputs.append(normalize_whitespace(s))
    return inputs


class Orchestrator:
    def __init__(
        self,
        train_pairs_path_for_baseline: str = "data/train.txt",
        checkpoint_path: str = "checkpoints/model.pt",
        vocab_path: str = "checkpoints/vocab.json",
        device: Optional[str] = None,
    ):
        train_pairs_path_for_baseline = resolve_path(train_pairs_path_for_baseline)
        checkpoint_path = resolve_path(checkpoint_path)
        vocab_path = resolve_path(vocab_path)

        self._noaccent_map = build_noaccent_map_from_pairs(train_pairs_path_for_baseline)
        self.baseline = RuleBasedCorrector(self._noaccent_map)

        self.checkpoint_path = checkpoint_path
        self.vocab_path = vocab_path
        self.device = device

        self._ml: Optional["ModelResources"] = None
        self._ml_error: Optional[str] = None

    def _try_load_ml(self) -> Optional["ModelResources"]:
        """Never raises: if ML fails, system still runs with baseline."""
        if self._ml is not None or self._ml_error is not None:
            return self._ml

        try:
            from src.inference import load_model_and_vocab
            self._ml = load_model_and_vocab(
                checkpoint_path=self.checkpoint_path,
                vocab_path=self.vocab_path,
                train_pairs_path=resolve_path("data/train.txt"),
                device=self.device,
            )
            self._ml_error = None
        except Exception as e:
            self._ml = None
            self._ml_error = f"ML engine unavailable: {e}"
        return self._ml

    def run_file(self, input_path: str, max_len: int = 150) -> List[CompareResult]:
        inputs = read_inputs(input_path)
        ml_res = self._try_load_ml()
        ml_note = "ok" if ml_res is not None else (self._ml_error or "ML engine unavailable")

        out: List[CompareResult] = []
        for i, text in enumerate(inputs):
            b: BaselineResult = self.baseline.correct(text)

            if ml_res is not None:
                from src.inference import correct_text
                m = correct_text(ml_res, text, max_len=max_len)
                m_note = f"ok | arch={ml_res.arch}"
            else:
                m = text
                m_note = ml_note

            out.append(
                CompareResult(
                    idx=i,
                    original=text,
                    baseline_text=b.corrected,
                    lstm_text=m,
                    baseline_conf=b.confidence,
                    lstm_conf=None,
                    baseline_notes=b.notes,
                    lstm_notes=m_note,
                    baseline_errors=identify_errors(text, b.corrected),
                    lstm_errors=identify_errors(text, m),
                )
            )
        return out
