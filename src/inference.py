"""Inference utilities.

Now supports:
- arch=tagger (recommended)  -> BiLSTM sequence labeling (no generation)
- arch=seq2seq (legacy)

Added (Direction A - inference constraints, post-process only):
- Keep model inference intact (logits/argmax/greedy unchanged)
- Post-process output to:
  + lock consonants / spaces / punctuation (must remain same as input)
  + only allow diacritic variants for a/e/i/o/u/y and d<->đ
  + optional gating: if model output looks OOD -> fallback to input
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Any, Dict, List

import torch
import torch.nn as nn

from src.model import Encoder, Decoder, Seq2Seq, CharTagger
from src.vocab import CharVocab


# =========================================================
# Direction A: Inference-time constraints (POST-PROCESS ONLY)
#   - Only allow diacritic variants of the SAME base vowel
#   - Allow d <-> đ
#   - Lock everything else: consonants, punctuation, spaces, numbers...
# =========================================================
_A = "aáàảãạăắằẳẵặâấầẩẫậ"
_E = "eéèẻẽẹêếềểễệ"
_I = "iíìỉĩị"
_O = "oóòỏõọôốồổỗộơớờởỡợ"
_U = "uúùủũụưứừửữự"
_Y = "yýỳỷỹỵ"
_D = "dđ"
_GROUPS = [_A, _E, _I, _O, _U, _Y, _D]

def _base_char(ch: str) -> str:
    """Map diacritics to base for swap checking (a/ă/â -> a, đ -> d, etc.)."""
    if not ch:
        return ch
    low = ch.lower()
    for g in _GROUPS:
        if low in g:
            base = g[0]  # 'a','e','i','o','u','y','d'
            return base.upper() if ch.isupper() else base
    return ch


def _is_one_adjacent_swap(src_seg: str, pred_seg: str) -> bool:
    """
    True if pred_seg equals src_seg except one adjacent swap (checked on base chars).
    Example: rtien -> trien
    """
    if len(src_seg) != len(pred_seg) or len(src_seg) < 2:
        return False

    sb = [_base_char(c) for c in src_seg]
    pb = [_base_char(c) for c in pred_seg]

    diff = [i for i, (a, b) in enumerate(zip(sb, pb)) if a != b]
    if len(diff) != 2:
        return False
    i, j = diff[0], diff[1]
    if j != i + 1:
        return False
    return (sb[i] == pb[j]) and (sb[j] == pb[i])

def _candidate_chars_for_src(ch: str) -> List[str]:
    """Allowed output characters for a given source character ch."""
    if not ch or len(ch) != 1:
        return [ch]
    low = ch.lower()
    for g in _GROUPS:
        if low in g:
            return list(g.upper() if ch.isupper() else g)
    return [ch]  # lock consonants/punct/spaces/etc.


def _allowed_ids_for_src(vocab: CharVocab, ch: str) -> List[int]:
    """Map allowed characters to vocab ids."""
    allowed: List[int] = []
    for c in _candidate_chars_for_src(ch):
        if c in vocab.stoi:
            allowed.append(vocab.stoi[c])
    # ensure at least itself if exists
    if not allowed and ch in vocab.stoi:
        allowed = [vocab.stoi[ch]]
    return allowed


def constrain_pred_ids(
    vocab: CharVocab,
    src_text: str,
    pred_ids: List[int],
    lock_spaces: bool = True,
) -> Tuple[List[int], float, float]:
    """
    Apply Direction A constraints on predicted ids (tagger case).
    - If pred char is not an allowed variant of src char -> replace by src char id
    Returns:
      constrained_ids, invalid_ratio, edit_ratio
    """
    if src_text is None:
        return pred_ids, 0.0, 0.0

    n = len(src_text)
    if n == 0:
        return pred_ids, 0.0, 0.0

    invalid = 0
    edits = 0

    space_id = vocab.stoi.get(" ", None)

    for i, src_ch in enumerate(src_text):
        if i >= len(pred_ids):
            break

        src_id = vocab.stoi.get(src_ch, None)
        if src_id is None:
            # src char OOV -> cannot constrain reliably
            continue

        # lock spaces hard
        if lock_spaces and space_id is not None and src_ch == " ":
            if pred_ids[i] != space_id:
                invalid += 1
            pred_ids[i] = space_id
            continue

        # if model outputs special/unk -> fallback to src
        if pred_ids[i] in (vocab.pad_idx, vocab.sos_idx, vocab.eos_idx, vocab.unk_idx):
            if pred_ids[i] != src_id:
                invalid += 1
            pred_ids[i] = src_id
            continue

        allowed_ids = _allowed_ids_for_src(vocab, src_ch)
        if allowed_ids and pred_ids[i] not in allowed_ids:
            invalid += 1
            pred_ids[i] = src_id

        if pred_ids[i] != src_id:
            edits += 1

    invalid_ratio = invalid / n
    edit_ratio = edits / n
    return pred_ids, invalid_ratio, edit_ratio


def constrain_pred_text(
    vocab: CharVocab,
    src_text: str,
    pred_text: str,
) -> Tuple[str, float, float, float]:
    """
    Apply Direction A constraints on predicted text (seq2seq + tagger-as-text).
    - Force length == len(src_text)
    - For each contiguous alpha-token:
        * if pred token differs by exactly ONE adjacent swap (base-char) -> accept whole token
        * else apply strict char constraint (lock consonants/punct/spaces; allow vowel variants + d/đ)
    Returns:
      constrained_text, invalid_ratio, edit_ratio, len_diff_ratio
    """
    if src_text is None:
        return "", 0.0, 0.0, 0.0
    if pred_text is None:
        pred_text = ""

    n = len(src_text)
    if n == 0:
        return "", 0.0, 0.0, 0.0

    len_diff_ratio = abs(len(pred_text) - n) / n

    # force same length
    if len(pred_text) < n:
        pred_text = pred_text + src_text[len(pred_text):]
    else:
        pred_text = pred_text[:n]

    out = []
    invalid = 0
    edits = 0

    i = 0
    while i < n:
        src_ch = src_text[i]
        pred_ch = pred_text[i]

        # detect word token = consecutive alphabetic chars
        if src_ch.isalpha():
            j = i
            while j < n and src_text[j].isalpha():
                j += 1

            src_seg = src_text[i:j]
            pred_seg = pred_text[i:j]

            # SAFE EXCEPTION: allow exactly one adjacent swap inside token
            if _is_one_adjacent_swap(src_seg, pred_seg):
                out.append(pred_seg)
                # edits count = positions actually differ
                for k in range(i, j):
                    if pred_text[k] != src_text[k]:
                        edits += 1
                # do NOT count invalid in this accepted-swap token
                i = j
                continue

            # Otherwise strict projection char-by-char
            for k in range(i, j):
                s = src_text[k]
                p = pred_text[k]
                allowed = _candidate_chars_for_src(s)
                if p not in allowed:
                    out.append(s)
                    invalid += 1
                else:
                    out.append(p)
                if out[-1] != s:
                    edits += 1

            i = j
            continue

        # non-alpha: strict char constraint
        allowed = _candidate_chars_for_src(src_ch)
        if pred_ch not in allowed:
            out.append(src_ch)
            invalid += 1
        else:
            out.append(pred_ch)
        if out[-1] != src_ch:
            edits += 1

        i += 1

    invalid_ratio = invalid / n
    edit_ratio = edits / n
    return "".join(out), invalid_ratio, edit_ratio, len_diff_ratio



def should_fallback(
    invalid_ratio: float,
    edit_ratio: float,
    len_diff_ratio: float = 0.0,
    inv_th: float = 0.06,
    edit_th: float = 0.40,
    len_th: float = 0.10,
) -> bool:
    """
    Simple OOD gating:
    - too many invalid positions => model is hallucinating
    - edits too many => model over-correcting (often wrong on OOD)
    - seq2seq length deviation too big => risky
    """
    return (invalid_ratio > inv_th) or (edit_ratio > edit_th) or (len_diff_ratio > len_th)


# =========================================================
# Original code (kept), with minimal additions at the end of each corrector
# =========================================================
@dataclass
@dataclass
class ModelResources:
    model: nn.Module
    vocab: CharVocab
    device: torch.device
    arch: str
    word_freq: Optional[Dict[str, int]] = None  # NEW

def build_seq2seq(vocab_size: int, emb_dim: int = 128, hid_dim: int = 256) -> Seq2Seq:
    encoder = Encoder(vocab_size, emb_dim, hid_dim)
    decoder = Decoder(vocab_size, emb_dim, hid_dim, hid_dim * 2)
    return Seq2Seq(encoder, decoder)


def build_tagger(vocab_size: int, emb_dim: int = 128, hid_dim: int = 256, dropout: float = 0.25, pad_idx: int = 0) -> CharTagger:
    return CharTagger(vocab_size=vocab_size, emb_dim=emb_dim, hid_dim=hid_dim, dropout=dropout, pad_idx=pad_idx)


def load_model_and_vocab(
    checkpoint_path: str = "checkpoints/model.pt",
    vocab_path: str = "checkpoints/vocab.json",
    train_pairs_path: str = "data/train.txt",
    device: Optional[str] = None,
) -> ModelResources:
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # load/build vocab
    try:
        vocab = CharVocab.load(vocab_path)
    except FileNotFoundError:
        pairs = []
        with open(train_pairs_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or "\t" not in s:
                    continue
                a, b = s.split("\t", 1)
                pairs.append((a.strip(), b.strip()))
        texts = [a + b for a, b in pairs]
        vocab = CharVocab()
        vocab.build(texts)
        vocab.save(vocab_path)

    ckpt = torch.load(checkpoint_path, map_location=dev)

    arch = None
    state = None
    meta: Dict[str, Any] = {}

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        arch = ckpt.get("arch", None)
        meta = ckpt
    else:
        state = ckpt

    # infer arch if missing
    if arch is None:
        keys = list(state.keys())
        if any(k.startswith("enc.") or k.startswith("dec.") for k in keys):
            arch = "seq2seq"
        else:
            arch = "tagger"

    if arch == "tagger":
        emb_dim = int(meta.get("emb_dim", 128))
        hid_dim = int(meta.get("hid_dim", 256))
        dropout = float(meta.get("dropout", 0.25))
        model = build_tagger(len(vocab), emb_dim=emb_dim, hid_dim=hid_dim, dropout=dropout, pad_idx=vocab.pad_idx)
    else:
        emb_dim = int(meta.get("emb_dim", 128))
        hid_dim = int(meta.get("hid_dim", 256))
        model = build_seq2seq(len(vocab), emb_dim=emb_dim, hid_dim=hid_dim)

    model.load_state_dict(state, strict=True)
    model.to(dev)
    model.eval()

    return ModelResources(model=model, vocab=vocab, device=dev, arch=arch)


def _merge_bilstm_state(h: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if h.dim() != 3 or h.size(0) != 2:
        return h, c
    h2 = torch.cat((h[0], h[1]), dim=1).unsqueeze(0)
    c2 = torch.cat((c[0], c[1]), dim=1).unsqueeze(0)
    return h2, c2


@torch.no_grad()
def _correct_tagger(
    resources: ModelResources,
    text: str,
    max_len: int = 150,
    lock_spaces: bool = True,
    enable_constraints: bool = True,
    fallback_to_input_if_ood: bool = True,
) -> str:
    model: CharTagger = resources.model  # type: ignore
    vocab, dev = resources.vocab, resources.device

    if text is None:
        return ""
    text = text[:max_len]
    ids = vocab.encode_chars(text, max_len=max_len)
    if not ids:
        return ""

    x = torch.tensor([ids], dtype=torch.long, device=dev)
    logits = model(x)  # (1,T,V)
    pred = logits.argmax(dim=-1).squeeze(0).tolist()

    # (keep existing behavior) enforce spaces like input (optional)
    space_id = vocab.stoi.get(" ", None)
    if lock_spaces and space_id is not None:
        for i, ch in enumerate(text):
            if i >= len(pred):
                break
            if ch == " ":
                pred[i] = space_id

    raw = vocab.decode_chars(pred, length=len(ids), stop_at_pad=False)

    # NEW: Direction A constraints (POST-PROCESS ONLY) + allow 1 adjacent swap within words
    safe, inv_ratio, edit_ratio, _ = constrain_pred_text(vocab, text, raw)

    if fallback_to_input_if_ood and should_fallback(inv_ratio, edit_ratio):
        return text

    return safe


@torch.no_grad()
def _correct_seq2seq_greedy(
    resources: ModelResources,
    text: str,
    max_len: int = 150,
    enable_constraints: bool = True,
    fallback_to_input_if_ood: bool = True,
) -> str:
    """Legacy seq2seq greedy (kept for compatibility)."""
    model: Seq2Seq = resources.model  # type: ignore
    vocab, dev = resources.vocab, resources.device

    if text is None or len(text) == 0:
        return ""

    src_text = text[:max_len]

    src_ids = vocab.encode(src_text, max_len=max_len)
    src = torch.tensor([src_ids], device=dev)

    enc_out, h, c = model.enc(src)
    h, c = _merge_bilstm_state(h, c)
    hidden = (h, c)

    x = torch.tensor([[vocab.sos_idx]], device=dev)
    out_ids = []

    for _ in range(max_len):
        logits, hidden = model.dec(x, hidden, enc_out)
        picked = int(logits.squeeze(0).argmax().item())
        if picked == vocab.eos_idx:
            break
        out_ids.append(picked)
        x = torch.tensor([[picked]], device=dev)

    raw = vocab.decode(out_ids)

    # NEW: Direction A constraints (POST-PROCESS ONLY)
    if enable_constraints:
        safe, inv_ratio, edit_ratio, len_diff_ratio = constrain_pred_text(vocab, src_text, raw)
        if fallback_to_input_if_ood and should_fallback(inv_ratio, edit_ratio, len_diff_ratio):
            return src_text
        return safe

    return raw


def correct_text(
    resources: ModelResources,
    text: str,
    max_len: int = 150,
) -> str:
    """
    Unified API used by Orchestrator/UI.
    """
    if resources.arch == "tagger":
        return _correct_tagger(
            resources,
            text,
            max_len=max_len,
            lock_spaces=True,
            enable_constraints=True,
            fallback_to_input_if_ood=True,
        )
    return _correct_seq2seq_greedy(
        resources,
        text,
        max_len=max_len,
        enable_constraints=True,
        fallback_to_input_if_ood=True,
    )
