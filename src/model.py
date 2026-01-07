import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# --------------------
# ATTENTION (BAHDANAU)
# --------------------
class Attention(nn.Module):
    def __init__(self, enc_dim, dec_dim):
        super().__init__()
        self.W1 = nn.Linear(enc_dim, dec_dim)
        self.W2 = nn.Linear(dec_dim, dec_dim)
        self.v = nn.Linear(dec_dim, 1)

    def forward(self, dec_h, enc_out):
        # dec_h: (B, dec_dim)
        # enc_out: (B, T, enc_dim)
        dec_h = dec_h.unsqueeze(1).expand(-1, enc_out.size(1), -1)
        score = torch.tanh(self.W1(enc_out) + self.W2(dec_h))
        attn = torch.softmax(self.v(score).squeeze(2), dim=1)
        context = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)
        return context


# --------------------
# ENCODER (BiLSTM)
# --------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout: float = 0.2):
        super().__init__()
        # pad_idx luôn là 0 vì CharVocab.special đặt <PAD> ở đầu
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            bidirectional=True,
            batch_first=True
        )

    def forward(self, x):
        emb = self.dropout(self.emb(x))
        out, (h, c) = self.lstm(emb)
        return out, h, c


# --------------------
# DECODER
# --------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, enc_hid_dim, dec_hid_dim, dropout: float = 0.2):
        super().__init__()

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.attn = Attention(enc_hid_dim * 2, dec_hid_dim)

        self.lstm = nn.LSTM(
            emb_dim + enc_hid_dim * 2,
            dec_hid_dim,
            batch_first=True
        )

        self.fc = nn.Linear(dec_hid_dim, vocab_size)

    def forward(self, x, hidden, enc_out):
        # x: (B, 1)
        emb = self.dropout(self.emb(x)).squeeze(1)  # (B, emb_dim)
        context = self.attn(hidden[0][-1], enc_out)  # (B, enc_dim*2)

        inp = torch.cat([emb, context], dim=1).unsqueeze(1)
        out, hidden = self.lstm(inp, hidden)

        return self.fc(out.squeeze(1)), hidden


# --------------------
# SEQ2SEQ
# --------------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.enc = encoder
        self.dec = decoder

    def forward(self, src, tgt):
        enc_out, h, c = self.enc(src)

        # gộp hidden BiLSTM (TRAIN = INFERENCE)
        h = torch.cat((h[0], h[1]), dim=1).unsqueeze(0)
        c = torch.cat((c[0], c[1]), dim=1).unsqueeze(0)
        hidden = (h, c)

        outputs = []
        x = tgt[:, 0].unsqueeze(1)

        for t in range(1, tgt.size(1)):
            out, hidden = self.dec(x, hidden, enc_out)
            outputs.append(out)
            x = tgt[:, t].unsqueeze(1)

        return torch.stack(outputs, dim=1)


# --------------------
# TAGGER (NEW) - Sequence labeling
# --------------------
class CharTagger(nn.Module):
    """
    BiLSTM tagger:
      input:  (B, T) char ids (NO SOS/EOS)
      output: (B, T, V) logits per position
    """
    def __init__(self, vocab_size: int, emb_dim: int = 128, hid_dim: int = 256, dropout: float = 0.25, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = int(pad_idx)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=self.pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(hid_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T)
        return logits: (B, T, V)
        """
        # lengths for pack (CPU)
        with torch.no_grad():
            lengths = (x != self.pad_idx).sum(dim=1).clamp(min=1).to("cpu")

        emb = self.dropout(self.emb(x))  # (B,T,E)
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))  # (B,T,2H)
        out = self.dropout(out)
        logits = self.fc(out)  # (B,T,V)
        return logits
