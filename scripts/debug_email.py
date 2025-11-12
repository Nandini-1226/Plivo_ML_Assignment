"""
Debugging script to analyze why email accuracy is low.

Usage:
  python scripts/debug_email.py --limit 20

What it does:
- Loads data/gold.jsonl and data/noisy_transcripts.jsonl
- Extracts (permissively) email-like tokens from noisy transcripts
- Runs `generate_candidates` and `normalize_email_tokens` from `src.rules`
- Prints per-example diagnostics showing which step failed (extraction, normalization,
  candidate generation, validator) and a short summary at the end.

This is a lightweight analysis tool — it doesn't require running the ranker.
"""

import json
import re
import argparse
from collections import Counter
import os
import sys

# make project root importable (so `import src.rules` works)
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# import helpers from the project
from src.rules import generate_candidates, normalize_email_tokens, is_valid_email_candidate, COMMON_DOMAIN_WORDS

# permissive extractor: grabs token with '@' even if missing dot, or common domain words
PERMISSIVE_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9._%+-]+", re.IGNORECASE)
PROPER_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.IGNORECASE)

# helper: try to recover a dotted domain when domain is like 'gmailcom' -> 'gmail.com'
def recover_dotted_domain(raw: str):
    # raw expected in form local@domainlike
    if '@' not in raw:
        return raw
    local, domain = raw.split('@', 1)
    # if already has a dot, return as-is
    if '.' in domain:
        return raw
    domain_l = domain.lower()
    for tld in COMMON_DOMAIN_WORDS + ['com','in','org','net','co','io','gov','edu','info','biz','me','ai']:
        if domain_l.endswith(tld):
            # insert dot before the tld suffix
            base = domain[:-len(tld)]
            if base:
                return f"{local}@{base}.{domain[-len(tld):]}"
    return raw


def extract_gold_email(gold_text: str):
    m = PROPER_EMAIL_RE.search(gold_text)
    return m.group(0) if m else None


def permissive_extract(noisy_text: str):
    m = PERMISSIVE_EMAIL_RE.search(noisy_text)
    return m.group(0) if m else None


def analyze(limit: int = 1000):
    gold = {int(j["id"]): j for j in open('data/gold.jsonl', 'r', encoding='utf-8') for j in [json.loads(j)]}
    noisy = [json.loads(line) for line in open('data/noisy_transcripts.jsonl', 'r', encoding='utf-8')]

    total = 0
    stats = Counter()

    for row in noisy[:limit]:
        total += 1
        nid = int(row['id'])
        noisy_text = row['text']
        gold_text = gold.get(nid, {}).get('text', '')

        gold_email = extract_gold_email(gold_text)
        raw_noisy = permissive_extract(noisy_text)

        # recover dotted domain guess
        recovered = recover_dotted_domain(raw_noisy) if raw_noisy else None

        # generate candidates
        cands = generate_candidates(noisy_text, 'data/names_lexicon.txt') if True else []
        # generate_candidates expects a names lex list; if we passed a path earlier we used loader, but here
        # we just call with an empty list to avoid dependency on file reading inside generate_candidates.

        # However generate_candidates in project expects names_lex list; try to load it
        try:
            names_lex = [x.strip() for x in open('data/names_lexicon.txt','r',encoding='utf-8').read().splitlines() if x.strip()]
        except Exception:
            names_lex = []
        cands = generate_candidates(noisy_text, names_lex)

        # diagnostics per candidate
        cand_diag = []
        any_valid = False
        any_matches_gold = False
        any_norm_equals_gold = False
        for cand in cands:
            norm = normalize_email_tokens(cand)
            valid = is_valid_email_candidate(norm)
            cand_diag.append({'cand': cand, 'normalized': norm, 'valid': valid})
            if valid:
                any_valid = True
            if gold_email and cand.strip().lower() == gold_email.strip().lower():
                any_matches_gold = True
            if gold_email and norm.strip().lower() == gold_email.strip().lower():
                any_norm_equals_gold = True

        # also check recovered noisy raw
        raw_norm = normalize_email_tokens(recovered) if recovered else None
        raw_valid = is_valid_email_candidate(raw_norm) if raw_norm else False

        # printing concise diagnostic for examples where email failed
        # classify failure modes
        if gold_email:
            if any_norm_equals_gold:
                stats['norm_equals_gold'] += 1
            elif any_matches_gold:
                stats['cand_matches_gold'] += 1
            elif raw_norm and raw_norm.strip().lower() == gold_email.strip().lower():
                stats['raw_recover_matches'] += 1
            else:
                stats['email_mismatch_examples'] += 1
                print('\n--- example id:', nid)
                print('gold:', gold_text)
                print('noisy:', noisy_text)
                print('extracted raw noisy token:', raw_noisy)
                print('recovered guess:', recovered)
                print('recovered normalized:', raw_norm, 'valid=', raw_valid)
                print('\ncandidates:')
                for d in cand_diag:
                    print('  -', d['cand'])
                    print('     normalized ->', d['normalized'], 'valid=', d['valid'])
                print('\nnotes:')
                if not raw_noisy:
                    print('  * No @ token found in noisy text -> extractor missed email')
                    stats['no_at_in_noisy'] += 1
                else:
                    print('  * @ present in noisy token but normalization did not produce gold')
                    stats['at_present_but_not_normalized'] += 1

        else:
            stats['no_gold_email'] += 1

    # summary
    print('\n=== SUMMARY ===')
    print('total checked:', total)
    for k, v in stats.most_common():
        print(f'{k}: {v}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=1000)
    args = p.parse_args()
    analyze(limit=args.limit)
