from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.orchestrator import CompareResult, Orchestrator


class App(tk.Tk):
    def __init__(self, orch: Orchestrator):
        super().__init__()
        self.orch = orch
        self.results: list[CompareResult] = []

        self.title("Vietnamese Text Correction — Rule vs ML (Tagger/LSTM)")
        self.geometry("1250x720")

        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=8)

        self.path_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.path_var).pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="Chọn tệp lỗi", command=self.pick_file).pack(side="left", padx=6)
        ttk.Button(top, text="Chạy", command=self.run_async).pack(side="left")

        self.status_var = tk.StringVar(value="Chưa chạy")
        ttk.Label(top, textvariable=self.status_var).pack(side="right")

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        left = ttk.Frame(main)
        main.add(left, weight=1)
        ttk.Label(left, text="Danh sách câu").pack(anchor="w")
        self.listbox = tk.Listbox(left)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        right = ttk.PanedWindow(main, orient=tk.HORIZONTAL)
        main.add(right, weight=3)

        self.rule_text = self._make_panel(right, "Sửa theo LUẬT (baseline)")
        self.lstm_text = self._make_panel(right, "Sửa theo HỌC MÁY (Tagger/LSTM)")

    def _make_panel(self, parent: ttk.PanedWindow, title: str) -> tk.Text:
        frame = ttk.Frame(parent)
        parent.add(frame, weight=1)
        ttk.Label(frame, text=title).pack(anchor="w")
        txt = tk.Text(frame, wrap="word")
        txt.pack(fill="both", expand=True)
        txt.configure(state="disabled")
        return txt

    def pick_file(self):
        path = filedialog.askopenfilename(
            title="Chọn tệp lỗi",
            filetypes=[("Text/TSV", "*.txt *.tsv"), ("All files", "*.*")],
        )
        if path:
            self.path_var.set(path)

    def run_async(self):
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("Thiếu tệp", "Bạn chưa chọn tệp lỗi.")
            return

        self.status_var.set("Đang chạy...")
        self.listbox.delete(0, tk.END)
        self._set_text(self.rule_text, "")
        self._set_text(self.lstm_text, "")
        self.results = []

        def worker():
            try:
                res = self.orch.run_file(path)
                self.after(0, lambda: self._on_done(res))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi", str(e)))
                self.after(0, lambda: self.status_var.set("Lỗi"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_done(self, res: list[CompareResult]):
        self.results = res
        for r in res:
            self.listbox.insert(tk.END, f"[{r.idx}] {r.original}")
        self.status_var.set(f"Xong: {len(res)} câu")
        if res:
            self.listbox.selection_set(0)
            self.on_select()

    def on_select(self, event=None):
        if not self.results:
            return
        sel = self.listbox.curselection()
        if not sel:
            return
        r = self.results[sel[0]]

        rule_view = (
            f"INPUT:\n{r.original}\n\n"
            f"OUTPUT:\n{r.baseline_text}\n\n"
            f"CONF: {r.baseline_conf:.2f}\n\n"
            f"NOTES: {r.baseline_notes}\n\n"
            f"ERRORS:\n"
            + "\n".join([f"- ({e.type}) '{e.wrong}' → '{e.right}' @[{e.start},{e.end}]" for e in r.baseline_errors])
        )

        ml_view = (
            f"INPUT:\n{r.original}\n\n"
            f"OUTPUT:\n{r.lstm_text}\n\n"
            f"NOTES: {r.lstm_notes}\n\n"
            f"ERRORS:\n"
            + "\n".join([f"- ({e.type}) '{e.wrong}' → '{e.right}' @[{e.start},{e.end}]" for e in r.lstm_errors])
        )

        self._set_text(self.rule_text, rule_view)
        self._set_text(self.lstm_text, ml_view)

    @staticmethod
    def _set_text(widget: tk.Text, content: str):
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state="disabled")


def main():
    orch = Orchestrator(
        train_pairs_path_for_baseline="data/train.txt",
        checkpoint_path="checkpoints/model.pt",
        vocab_path="checkpoints/vocab.json",
    )
    App(orch).mainloop()


if __name__ == "__main__":
    main()
