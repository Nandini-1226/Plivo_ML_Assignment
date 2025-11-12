import json, time, re
from typing import Dict, List
from .rules import generate_candidates, normalize_email_tokens
from .ranker_onnx import PseudoLikelihoodRanker

class PostProcessor:
    def __init__(self, names_lex_path: str, onnx_model_path: str = None, device: str = "cpu", max_length: int = 64):
        self.names_lex = [x.strip() for x in open(names_lex_path, 'r', encoding='utf-8').read().splitlines() if x.strip()]
        self.ranker = PseudoLikelihoodRanker(onnx_path=onnx_model_path, device=device, max_length=max_length)

    def process_one(self, text: str) -> str:
        cands = generate_candidates(text, self.names_lex)
        # Short-circuit deterministic fixes: if any candidate is a validated email
        # or an obvious phone/currency pattern (₹ followed by digits or 10-digit number),
        # return it immediately and avoid calling the expensive ranker.
        def is_valid_email(s: str) -> bool:
            try:
                s2 = normalize_email_tokens(s)
            except Exception:
                s2 = s
            # Basic email regex + a short whitelist of common TLDs to reduce false positives
            tlds = r"com|org|net|in|edu|gov|co|io|info|biz|me|ai|uk|us|de|jp|cn|au"
            pat = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.({})\b".format(tlds), re.IGNORECASE)
            return bool(pat.search(s2))

        def is_valid_phone_or_rupee(s: str) -> bool:
            # rupee currency: presence of ₹ with some digits
            if '₹' in s:
                digits = re.sub(r"\D", "", s)
                return len(digits) >= 1
            # phone: obvious 10-digit numeric sequence (allow separators/spaces)
            digits = re.sub(r"\D", "", s)
            if len(digits) == 10:
                return True
            # allow country code +91 followed by 10 digits (12 digits total)
            if len(digits) == 12 and digits.startswith('91'):
                return True
            return False

        # Prefer email short-circuit first (higher precision), then phone/currency
        for cand in cands:
            if is_valid_email(cand):
                return cand
        for cand in cands:
            if is_valid_phone_or_rupee(cand):
                return cand

        best = self.ranker.choose_best(cands)
        # Simple punctuation heuristic: ensure trailing period for statements; add '?' if leading "can/shall/will/could"
        lower = best.lower().strip()
        if lower.endswith(('?', '.', ',')) is False:
            if lower.split()[0] in ('can','shall','will','could','would','is','are','do','does','did','should','hey','hello'):
                best = best.rstrip() + '?'
            else:
                best = best.rstrip() + '.'
        return best

def run_file(input_path: str, output_path: str, names_lex_path: str, onnx_model_path: str = None, device: str = "cpu", max_length: int = 64):
    pp = PostProcessor(names_lex_path, onnx_model_path=onnx_model_path, device=device, max_length=max_length)
    rows = [json.loads(line) for line in open(input_path, 'r', encoding='utf-8')]
    out = []
    for r in rows:
        pred = pp.process_one(r["text"])
        out.append({"id": r["id"], "text": pred})
    with open(output_path, 'w', encoding='utf-8') as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
