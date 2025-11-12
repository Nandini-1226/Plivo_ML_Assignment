import re
from typing import List
from rapidfuzz import process, fuzz

# Conservative email/domain lists used for heuristic validation
COMMON_TLDS = ["com","org","net","in","edu","gov","co","io","info","biz","me","ai","uk","us","de","jp","cn","au"]
COMMON_TLDS_RE = "|".join(COMMON_TLDS)
COMMON_DOMAIN_WORDS = ["gmail","yahoo","outlook","hotmail","icloud","protonmail"]

def is_valid_email_candidate(s: str) -> bool:
    # Basic conservative validator: require local@domain.tld with common tld
    pat = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.({})\b".format(COMMON_TLDS_RE), re.IGNORECASE)
    return bool(pat.search(s))

def looks_email_like(s: str) -> bool:
    # Loose check to decide whether to apply at/dot -> @/. substitutions
    pat = re.compile(r"[A-Za-z0-9._%+\-\s]+\s*(?:@|\bat\b)\s*[A-Za-z0-9.\-\s]+\s*(?:\.|\bdot\b)\s*(?:{})(?:\b|$)".format(COMMON_TLDS_RE), re.IGNORECASE)
    return bool(pat.search(s))

EMAIL_TOKEN_PATTERNS = [
    (r'\b\(?(at|@)\)?\b', '@'),
    (r'\b(dot)\b', '.'),
    (r'\s*@\s*', '@'),
    (r'\s*\.\s*', '.')
]

def collapse_spelled_letters(s: str) -> str:
    # Collapse sequences like 'g m a i l' -> 'gmail'
    tokens = s.split()
    out = []
    i = 0
    # Greedy collapse runs of single letters of length >=2
    while i < len(tokens):
        # count how many consecutive single-letter tokens we have
        j = i
        while j < len(tokens) and len(tokens[j]) == 1:
            j += 1
        run_len = j - i
        if run_len >= 2:
            out.append(''.join(tokens[i:j]))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def collapse_spelled_runs_in_email_context(s: str) -> str:
    # Collapse spelled-letter runs only when they appear in an email-like context
    # e.g. 'g m a i l at example dot com' -> 'gmail at example dot com'
    # Handle runs before 'at'/'@' and runs inside domain parts.
    def _collapse_match(m):
        grp = m.group(1)
        collapsed = re.sub(r"[^A-Za-z]", "", grp)
        return collapsed + m.group(2)

    # collapse sequences before '@' or ' at '
    s = re.sub(r"((?:[A-Za-z](?:[ \.]?))+)(\s*(?:@|\bat\b)\b)", _collapse_match, s)
    # collapse sequences between @/at and . / dot when domain is spelled
    def _collapse_between(m):
        left = m.group(1)
        mid = re.sub(r"[^A-Za-z]", "", m.group(2))
        right = m.group(3)
        return left + mid + right
    s = re.sub(r"(\b[A-Za-z0-9._%+\-\s]*?(?:@|\bat\b)\s*)((?:[A-Za-z](?:[ \.]?))+)(\s*(?:\.|\bdot\b)\s*|\b)", _collapse_between, s)
    return s

def normalize_email_tokens(s: str) -> str:
    s2 = s
    # First, conservatively collapse spelled-letter runs in email-like contexts
    try:
        s2 = collapse_spelled_runs_in_email_context(s2)
    except Exception:
        s2 = collapse_spelled_letters(s2)

    # If the string looks email-like, perform token replacements (at/dot -> @/.)
    if looks_email_like(s2) or any(dw in s2.lower() for dw in COMMON_DOMAIN_WORDS):
        for pat, rep in EMAIL_TOKEN_PATTERNS:
            s2 = re.sub(pat, rep, s2, flags=re.IGNORECASE)
        # remove spaces around @ and . inside emails
        s2 = re.sub(r'\s*([@\.])\s*', r'\1', s2)

    # final pass: collapse any remaining single-letter runs generally (safe)
    s2 = collapse_spelled_letters(s2)
    # Fix common case: missing dot before TLD in constructs like user@outlookcom -> user@outlook.com
    try:
        # insert a dot before a known tld when it's attached to the domain without a dot
        s2 = re.sub(r"@([A-Za-z0-9\-]+)({})\b".format(COMMON_TLDS_RE), r"@\1.\2", s2, flags=re.IGNORECASE)
    except Exception:
        pass
    return s2

# Numbers: handle 'double nine', 'triple zero', 'oh' for zero
NUM_WORD = {
    'zero':'0','oh':'0','one':'1','two':'2','three':'3','four':'4','five':'5',
    'six':'6','seven':'7','eight':'8','nine':'9'
}

def words_to_digits(seq: List[str]) -> str:
    # Parse a contiguous sequence of numeric-like tokens from the front of seq.
    # Returns the digit string and the number of tokens consumed.
    out = []
    i = 0
    while i < len(seq):
        tok = seq[i].lower()
        # handle 'double' and 'triple' modifiers
        if tok in ('double', 'triple') and i + 1 < len(seq):
            times = 2 if tok == 'double' else 3
            nxt = seq[i + 1].lower()
            if nxt in NUM_WORD:
                out.append(NUM_WORD[nxt] * times)
                i += 2
                continue
            if re.fullmatch(r"\d", nxt):
                out.append(nxt * times)
                i += 2
                continue
            # if modifier not followed by a numeric token, stop the numeric span
            break

        # direct word→digit mapping (including 'oh' -> '0')
        if tok in NUM_WORD:
            out.append(NUM_WORD[tok])
            i += 1
            continue

        # tokens that are explicit digits (e.g., '5' or '123')
        if re.fullmatch(r"\d+", tok):
            out.append(tok)
            i += 1
            continue

        # anything else ends the contiguous numeric span
        break

    return ''.join(out), i

def normalize_numbers_spoken(s: str) -> str:
    # Replace simple spoken digit sequences with digits
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        digits, consumed = words_to_digits(tokens[i:])
        if consumed > 0 and len(digits) >= 1:
            # treat the contiguous numeric-span as a single numeric token
            out.append(digits)
            i += consumed
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_currency(s: str) -> str:
    # Replace 'rupees ...' preceding digits with ₹
    s = re.sub(r'\brupees\s+', '₹', s, flags=re.IGNORECASE)
    # Insert commas in Indian grouping (basic version) for 5+ digits
    def indian_group(num):
        # last 3, then every 2
        x = str(num)
        if len(x) <= 3: return x
        last3 = x[-3:]
        rest = x[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest: parts.insert(0, rest)
        return ','.join(parts + [last3])
    def repl(m):
        raw = re.sub('[^0-9]', '', m.group(0))
        if not raw: return m.group(0)
        return '₹' + indian_group(int(raw))
    s = re.sub(r'₹\s*[0-9][0-9,\.]*', repl, s)
    return s

def correct_names_with_lexicon(s: str, names_lex: List[str], threshold: int = 90) -> str:
    tokens = s.split()
    out = []
    for t in tokens:
        best = process.extractOne(t, names_lex, scorer=fuzz.ratio)
        if best and best[1] >= threshold:
            out.append(best[0])
        else:
            out.append(t)
    return ' '.join(out)

def generate_candidates(text: str, names_lex: List[str]) -> List[str]:
    cands = set()
    t = text
    # Base clean-ups
    t1 = normalize_email_tokens(t)
    t1 = normalize_numbers_spoken(t1)
    t1 = normalize_currency(t1)
    t1 = correct_names_with_lexicon(t1, names_lex)
    cands.add(t1)

    # Variants
    # Variant 2: only email normalization
    t2 = correct_names_with_lexicon(normalize_email_tokens(text), names_lex)
    cands.add(t2)

    # Variant 3: currency + numbers only
    t3 = normalize_currency(normalize_numbers_spoken(text))
    cands.add(t3)

    # Variant 4: names only
    t4 = correct_names_with_lexicon(text, names_lex)
    cands.add(t4)

    # ensure original too
    cands.add(text)

    # Post-process email local-parts: if a normalized candidate contains an
    # email whose local-part is a straight concatenation of two known names
    # (e.g. siddharthmehta), insert a dot -> siddharth.mehta. Be conservative:
    # require both parts length>=3 or fuzzy-match confidence >=90.
    def _split_concat_localpart(email: str, names_lex: List[str], threshold: int = 90) -> str:
        if '@' not in email:
            return None
        email_l = email.lower()
        local, domain = email_l.split('@', 1)
        # don't touch if already contains separator
        if any(ch in local for ch in ('.', '_', '-')):
            return None
        # require reasonably long local-part
        if len(local) < 6:
            return None
        names_lower = [n.lower() for n in names_lex]
        names_set = set(names_lower)

        best_split = None
        best_score = -1
        for i in range(3, len(local) - 2):
            first = local[:i]
            last = local[i:]
            if len(first) < 3 or len(last) < 3:
                continue
            # exact match check (fast, high precision)
            if first in names_set and last in names_set:
                return f"{first}.{last}@{domain}"
            # fuzzy check
            f1 = process.extractOne(first, names_lex, scorer=fuzz.ratio)
            f2 = process.extractOne(last, names_lex, scorer=fuzz.ratio)
            s1 = f1[1] if f1 else 0
            s2 = f2[1] if f2 else 0
            if s1 >= threshold and s2 >= threshold:
                score = s1 + s2
                if score > best_score:
                    best_score = score
                    best_split = (first, last)

        if best_split:
            return f"{best_split[0]}.{best_split[1]}@{domain}"

        # try a looser split: first name exact/fuzzy + remainder fuzzy
        for i in range(3, len(local) - 2):
            first = local[:i]
            last = local[i:]
            if len(first) < 3 or len(last) < 3:
                continue
            f1 = process.extractOne(first, names_lex, scorer=fuzz.ratio)
            s1 = f1[1] if f1 else 0
            f2 = process.extractOne(last, names_lex, scorer=fuzz.ratio)
            s2 = f2[1] if f2 else 0
            if s1 >= threshold and s2 >= 70:
                return f"{first}.{last}@{domain}"
        return None

    # Apply splitting to any candidate that looks like an email
    new_cands = set()
    for cand in cands:
        c = cand
        try:
            norm = normalize_email_tokens(c)
        except Exception:
            norm = c
        # only consider if it contains '@'
        if '@' in norm:
            split_email = _split_concat_localpart(norm, names_lex)
            if split_email:
                # preserve original casing? we use lower-case normalized form
                new_cands.add(split_email)
                # also keep the original normalized form for safety
                new_cands.add(norm)
                continue
        new_cands.add(c)
    cands = new_cands

    # Post-process to fix glued 'email' prefixes and replace noisy email tokens
    # with cleaned, normalized emails inside candidate sentences. This ensures we
    # produce candidates where the email is separated from surrounding words.
    PERMISSIVE_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9._%+-]+")
    fixed_cands = set()
    for cand in cands:
        s = cand
        # if 'email' is glued to the following token, insert a space: 'Emailmeat' -> 'Email me at'
        s = re.sub(r"\bemail(?=[A-Za-z0-9])", "email ", s, flags=re.IGNORECASE)
        fixed_cands.add(s)
        for m in PERMISSIVE_EMAIL_RE.findall(s):
            try:
                norm_m = normalize_email_tokens(m)
            except Exception:
                norm_m = m
            if is_valid_email_candidate(norm_m):
                # replace the noisy token with the normalized email, inserting spaces
                # around it to avoid joining words (e.g. 'Pleaseconfirmbyemail')
                try:
                    s2 = re.sub(re.escape(m), ' ' + norm_m + ' ', s, flags=re.IGNORECASE)
                except Exception:
                    s2 = s.replace(m, ' ' + norm_m + ' ')
                # ensure proper spacing around the rupee sign and collapse repeated spaces
                s2 = re.sub(r"(?<!\s)₹", " ₹", s2)
                s2 = re.sub(r"\s+", " ", s2).strip()
                fixed_cands.add(s2)
    cands = fixed_cands

    # Deduplicate and limit; but if we detect a validated email candidate, make
    # sure it appears first (high-confidence)
    out = list(cands)
    # If any candidate normalizes to a valid email, extract that canonical email
    email_candidate = None
    for s in out:
        s_norm = normalize_email_tokens(s)
        if is_valid_email_candidate(s_norm):
            # prefer the normalized (clean) email form
            email_candidate = s_norm
            break

    # sort by length (shorter first) and cap
    out = sorted(out, key=lambda x: len(x))[:5]
    if email_candidate:
        # ensure email_candidate is at the front and deduplicated
        out = [email_candidate] + [o for o in out if o != email_candidate]
    return out
