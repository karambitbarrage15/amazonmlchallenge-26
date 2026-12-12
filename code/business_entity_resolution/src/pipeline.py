"""
Memory-conscious entity resolution for the Amazon ML Challenge 2026.

Measured on a random sample of training pairs (do not "fix" these away):
- Only 5.6% of Source-1 entities are singletons. Predicting empty is a zero
  on the other 94.4%.
- After legal-suffix cleanup, only ~43% of true pairs share the exact same
  name tokens. Exact-name blocking cannot see the rest.
- Of the pairs with zero shared name tokens, most are the same address written
  in another script (Hindi/Kannada/Tamil vs English) or a website/domain
  ("starfisheries.com") plus the same street.
- When both sides have a 5/6 digit postal code they agree ~95% of the time,
  but most addresses have no postal code. The last digit group is the code;
  the first 5-digit group on a US address is often the house number.

Blocking is country-partitioned and capped. A key that matches too many
businesses is dropped, because a common token is not evidence. The model then
sees only a small candidate list. Macro F0.5 is computed per Source-1 entity,
which is the leaderboard metric. Pair-level F1 is not.
"""

from __future__ import annotations

import array
import csv
import gc
import heapq
import os
import pickle
import random
import re
import shutil
import sys
import time
import unicodedata
import warnings

# A few France address fields are longer than the csv module's default 128KB cap.
try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)

import numpy as np

try:
    from rapidfuzz.distance import JaroWinkler
    from rapidfuzz.fuzz import ratio as _fuzz_ratio

    def name_jaro(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        return float(JaroWinkler.normalized_similarity(a, b))

    def name_ratio(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        return float(_fuzz_ratio(a, b)) / 100.0

except ImportError:  # pure-Python fallback, fine for a sample, slow on the full test set
    def _jaro(s: str, t: str) -> float:
        if s == t:
            return 1.0
        n, m = len(s), len(t)
        if not n or not m:
            return 0.0
        match_dist = max(n, m) // 2 - 1
        s_match = [False] * n
        t_match = [False] * m
        matches = 0
        trans = 0
        for i in range(n):
            start = max(0, i - match_dist)
            end = min(i + match_dist + 1, m)
            for j in range(start, end):
                if t_match[j] or s[i] != t[j]:
                    continue
                s_match[i] = t_match[j] = True
                matches += 1
                break
        if not matches:
            return 0.0
        k = 0
        for i in range(n):
            if not s_match[i]:
                continue
            while not t_match[k]:
                k += 1
            if s[i] != t[k]:
                trans += 1
            k += 1
        return (
            matches / n + matches / m + (matches - trans / 2) / matches
        ) / 3

    def name_jaro(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        j = _jaro(a, b)
        prefix = 0
        for c1, c2 in zip(a, b):
            if c1 != c2 or prefix == 4:
                break
            prefix += 1
        return j + prefix * 0.1 * (1 - j)

    def name_ratio(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        # cheap stand-in when rapidfuzz is missing: Jaro, not Levenshtein
        return name_jaro(a, b)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

# Real legal / professional forms only. Do not strip group, services,
# industries, solutions, technologies, enterprise, holdings — those words
# identify the business.
LEGAL = {
    "pvt", "ltd", "limited", "private", "corp", "corporation", "inc", "incorporated",
    "llc", "llp", "plc", "pllc", "gmbh", "sarl", "sas", "sasu", "eurl", "snc",
    "sci", "eirl", "selarl", "gie", "ets", "dds", "dmd", "phd", "cpa", "esq",
    "pllc", "llp",
}
LEGAL_LAST = {"co", "company", "sa", "lp", "pc", "md", "dc"}

# Address tokens that must not become blocking keys. They stay in the address
# string so Jaccard still sees them; a separate "rare token" feature ignores them.
GENERIC = {
    "road", "street", "lane", "avenue", "boulevard", "drive", "court", "place",
    "square", "circle", "trail", "highway", "parkway", "terrace", "route", "rue",
    "chemin", "allee", "impasse", "cours", "place", "nagar", "marg", "colony",
    "sector", "block", "floor", "house", "shop", "plot", "flat", "unit", "suite",
    "apartment", "tower", "phase", "stage", "area", "post", "main", "west", "east",
    "north", "south", "near", "opposite", "behind", "beside", "cross", "market",
    "office", "room", "wing", "gate", "park", "ground", "building", "bldg",
    "city", "town", "dist", "district", "taluk", "tehsil", "village", "rural",
    "urban", "india", "france", "usa", "america", "state", "pin", "code",
    "number", "no", "nr", "opp", "hn", "hno", "door", "ward", "circle",
    "maharashtra", "karnataka", "telangana", "gujarat", "rajasthan", "punjab",
    "haryana", "kerala", "bihar", "odisha", "orissa", "jharkhand", "chhattisgarh",
    "uttarakhand", "himachal", "pradesh", "uttar", "madhya", "andhra", "tamil",
    "nadu", "west", "bengal", "delhi", "assam", "goa", "mumbai", "bombay",
    "bangalore", "bengaluru", "chennai", "madras", "kolkata", "calcutta", "pune",
    "poona", "hyderabad", "ahmedabad", "jaipur", "lucknow", "surat", "kanpur",
    "nagpur", "indore", "bhopal", "patna", "vadodara", "baroda", "coimbatore",
    "kochi", "cochin", "thiruvananthapuram", "trivandrum", "visakhapatnam",
    "california", "texas", "florida", "york", "illinois", "pennsylvania", "ohio",
    "georgia", "carolina", "michigan", "jersey", "virginia", "washington",
    "arizona", "massachusetts", "tennessee", "indiana", "missouri", "maryland",
    "wisconsin", "colorado", "minnesota", "alabama", "louisiana", "kentucky",
    "oregon", "oklahoma", "connecticut", "utah", "iowa", "nevada", "arkansas",
    "mississippi", "kansas", "mexico", "nebraska", "idaho", "hawaii", "maine",
    "hampshire", "montana", "rhode", "delaware", "dakota", "alaska", "vermont",
    "wyoming", "district", "columbia",
}

STREET_COMMON = {
    "rd": "road", "ave": "avenue", "av": "avenue", "blvd": "boulevard",
    "bd": "boulevard", "ln": "lane", "hwy": "highway", "pkwy": "parkway",
    "trl": "trail", "ter": "terrace", "cir": "circle", "sq": "square",
    "flr": "floor", "apt": "apartment", "bldg": "building", "nr": "near",
    "opp": "opposite", "sec": "sector", "ste": "suite",
}
STREET_US = {"st": "street", "dr": "drive", "ct": "court", "pl": "place"}

US_STATE = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas",
    "ca": "california", "co": "colorado", "ct": "connecticut", "de": "delaware",
    "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas",
    "ky": "kentucky", "la": "louisiana", "me": "maine", "md": "maryland",
    "ma": "massachusetts", "mi": "michigan", "mn": "minnesota", "ms": "mississippi",
    "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york",
    "nc": "north carolina", "nd": "north dakota", "oh": "ohio", "ok": "oklahoma",
    "or": "oregon", "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina",
    "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah",
    "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming", "dc": "district columbia",
}
IN_STATE = {
    "mh": "maharashtra", "ka": "karnataka", "tn": "tamil nadu", "ts": "telangana",
    "tg": "telangana", "ap": "andhra pradesh", "kl": "kerala", "gj": "gujarat",
    "rj": "rajasthan", "up": "uttar pradesh", "mp": "madhya pradesh",
    "hr": "haryana", "pb": "punjab", "br": "bihar", "wb": "west bengal",
    "dl": "delhi", "od": "odisha", "or": "odisha", "jh": "jharkhand",
    "cg": "chhattisgarh", "ct": "chhattisgarh", "uk": "uttarakhand",
    "hp": "himachal pradesh", "as": "assam", "ga": "goa", "jk": "jammu",
    "py": "puducherry", "ch": "chandigarh", "ga": "goa",
}
ALIAS = {
    "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai",
    "bengaluru": "bangalore", "poona": "pune", "baroda": "vadodara",
    "gurgaon": "gurugram", "trivandrum": "thiruvananthapuram",
    "allahabad": "prayagraj", "banaras": "varanasi", "mangalore": "mangaluru",
    "mysore": "mysuru", "cochin": "kochi", "vizag": "visakhapatnam",
    "calicut": "kozhikode", "trichy": "tiruchirappalli",
}

_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.I)
_LONG_ID = re.compile(r"\d{8,}")
_PIN6 = re.compile(r"\b\d{6}\b")
_PIN33 = re.compile(r"\b(\d{3})\s(\d{3})\b")
_PIN5 = re.compile(r"\b\d{5}\b")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_TLD = re.compile(r"\b(?:https?|www)\b|\.(?:com|net|org|co|in|fr|io|us|eu)\b")


def fold_accents(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def country_key(country: str) -> str:
    return (country or "").strip().upper()


def _is_nonlatin(raw: str) -> int:
    letters = [c for c in raw if c.isalpha()]
    if not letters:
        return 0
    latin = 0
    for ch in letters:
        if ord(ch) < 128:
            latin += 1
            continue
        dec = unicodedata.normalize("NFKD", ch)
        if dec and all(ord(x) < 128 for x in dec):
            latin += 1
    return 1 if (latin / len(letters)) < 0.55 else 0


def parse_name(raw: str) -> tuple[str, str, int]:
    """Return (sorted token string, original-order skeleton prefix, nonlatin flag)."""
    raw = raw or ""
    nonlatin = _is_nonlatin(raw)
    text = fold_accents(raw).lower().replace("&", " and ")
    text = _TLD.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text)
    toks = text.split()
    if not toks:
        return "", "", nonlatin
    cleaned = []
    for i, tok in enumerate(toks):
        last = i == len(toks) - 1
        if tok in LEGAL or (last and tok in LEGAL_LAST):
            continue
        if tok.isdigit():
            continue
        cleaned.append(tok)
    if not cleaned:
        cleaned = [t for t in toks if not t.isdigit()] or toks
    skel = "".join(cleaned)[:12]
    name = " ".join(sorted(set(cleaned)))
    return name, skel, nonlatin


def extract_pin(addr: str, country: str) -> str:
    """Last postal-looking number, never the first house number."""
    if not addr:
        return ""
    c = country_key(country)
    six = _PIN6.findall(addr)
    pair = _PIN33.findall(addr)
    five = _PIN5.findall(addr)
    if "INDIA" in c:
        if six:
            return six[-1]
        if pair:
            a, b = pair[-1]
            return a + b
        return five[-1] if five else ""
    if five:
        return five[-1]
    if six:
        return six[-1]
    if pair and "US" not in c and "FRANCE" not in c:
        a, b = pair[-1]
        return a + b
    return ""


def parse_address(raw: str, country: str) -> tuple[str, str, str]:
    """Return (sorted token string, pin, house-number string)."""
    raw = raw or ""
    text = fold_accents(raw).lower()
    text = _ORDINAL.sub(r"\1", text)
    pin = extract_pin(text, country)
    if pin:
        # Remove the postal code so it is not also treated as a house number.
        if len(pin) == 6 and pin not in text:
            text = text.replace(pin[:3] + " " + pin[3:], " ", 1)
        else:
            text = text.replace(pin, " ", 1)
    text = text.replace("&", " and ")
    text = _NON_ALNUM.sub(" ", text)
    c = country_key(country)
    state_map = US_STATE if c in {"US", "USA", "UNITED STATES"} else IN_STATE if "INDIA" in c else {}
    houses = []
    tokens = []
    for tok in text.split():
        if tok in ALIAS:
            tok = ALIAS[tok]
        if tok in state_map:
            tokens.extend(state_map[tok].split())
            continue
        mapped = STREET_COMMON.get(tok)
        if mapped is None and c in {"US", "USA", "UNITED STATES"}:
            mapped = STREET_US.get(tok)
        if mapped:
            tok = mapped
        if tok.isdigit():
            tok = tok.lstrip("0") or "0"
            if tok != "0" and 2 <= len(tok) <= 4:
                houses.append(tok)
                tokens.append(tok)
            continue
        # Drop "de"/"du"/"st" leftovers. State abbreviations were expanded above.
        if len(tok) <= 2:
            continue
        tokens.append(tok)
    addr = " ".join(sorted(set(tokens)))
    house = " ".join(sorted(set(houses)))
    return addr, pin, house


def shared_rare(a: str, b: str) -> int:
    if not a or not b:
        return 0
    sa = {t for t in a.split() if len(t) >= 5 and t not in GENERIC and not t.isdigit()}
    sb = {t for t in b.split() if len(t) >= 5 and t not in GENERIC and not t.isdigit()}
    return len(sa & sb)


def _jaccard(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    return inter / len(sa | sb)


def _containment(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def _edit_le1(a: str, b: str) -> int:
    """1 if the tokens differ by one edit, 2 otherwise. Exact matches return 0."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return 2
    if la == lb:
        return 1 if sum(x != y for x, y in zip(a, b)) == 1 else 2
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = skipped = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            skipped += 1
            if skipped > 1:
                return 2
            j += 1
    return 1


def token_edit1_frac(n1: str, n2: str) -> float:
    """Share of long tokens that are one typo away, not an exact match.

    Tokens shorter than 6 letters are ignored. Short words like 'stone' and
    'store' are different businesses often enough to hurt F0.5.
    """
    t1 = [t for t in n1.split() if len(t) >= 6]
    t2 = [t for t in n2.split() if len(t) >= 6]
    if not t1 or not t2:
        return 0.0

    def frac(src: list[str], dst: list[str]) -> float:
        exact = set(dst)
        hit = 0
        for tok in src:
            if tok in exact:
                continue
            if any(_edit_le1(tok, other) == 1 for other in dst):
                hit += 1
        return hit / len(src)

    return max(frac(t1, t2), frac(t2, t1))


def initialism_match(n1: str, n2: str) -> float:
    """1 when one name is exactly the initials of the other, like IBM."""
    def hit(short: list[str], long: list[str]) -> float:
        if len(short) != 1 or len(long) < 2:
            return 0.0
        token = short[0]
        if not token.isalpha() or not 2 <= len(token) <= 6:
            return 0.0
        initials = "".join(part[0] for part in long if part.isalpha())
        return 1.0 if initials == token else 0.0

    a, b = n1.split(), n2.split()
    if not a or not b:
        return 0.0
    return max(hit(a, b), hit(b, a))


def long_ids(name_raw: str, addr_raw: str) -> str:
    """Phone or registration numbers of 8 digits or more. Postal codes are shorter."""
    text = f"{name_raw or ''} {addr_raw or ''}"[:2000]
    found = []
    for num in _LONG_ID.findall(text):
        num = num.lstrip("0")
        if len(num) >= 8:
            found.append(num)
    return " ".join(sorted(set(found)))


def long_id_match(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 if set(a.split()) & set(b.split()) else 0.0


def _char_dice(a: str, b: str, n: int = 3) -> float:
    if not a or not b:
        return 0.0
    a = a.replace(" ", "")
    b = b.replace(" ", "")
    if a == b:
        return 1.0
    def grams(s: str) -> set[str]:
        if len(s) <= n:
            return {s} if s else set()
        return {s[i : i + n] for i in range(len(s) - n + 1)}
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    return (2.0 * inter) / (len(ga) + len(gb))


def _coverage(a: str, b: str) -> float:
    """Fraction of one name's tokens found inside the other's concatenated skeleton.

    This is what links 'Star Fisheries' to 'starfisheries.com' after the TLD is removed.
    """
    if not a or not b:
        return 0.0
    ta = [t for t in a.split() if len(t) >= 3]
    tb = [t for t in b.split() if len(t) >= 3]
    if not ta or not tb:
        return 0.0
    sa, sb = "".join(ta), "".join(tb)

    def cov(ts: list[str], skeleton: str) -> float:
        return sum(t in skeleton for t in ts) / len(ts)

    return max(cov(ta, sb), cov(tb, sa))


_SDX = {}
for _chars, _digit in (
    ("bfpv", "1"), ("cgjkqsxz", "2"), ("dt", "3"), ("l", "4"), ("mn", "5"), ("r", "6"),
):
    for _ch in _chars:
        _SDX[_ch] = _digit


def soundex(token: str) -> str:
    """American Soundex. Used as a pair feature, not as a blocking key.

    A Soundex blocking key collapses too many unrelated names (every Smith)
    and would blow the candidate lists. Jaro already covers Latin typos once
    a candidate has been retrieved.
    """
    letters = "".join(ch for ch in token.lower() if "a" <= ch <= "z")
    if not letters:
        return ""
    out = [letters[0].upper()]
    prev = _SDX.get(letters[0], "")
    for ch in letters[1:]:
        code = _SDX.get(ch)
        if not code:
            if ch not in "hw":
                prev = ""
            continue
        if code != prev:
            out.append(code)
            if len(out) == 4:
                break
        prev = code
    return "".join(out).ljust(4, "0")


def _longest_soundex(name: str) -> str:
    if not name:
        return ""
    return soundex(max(name.split(), key=len))


FEATURE_NAMES = [
    "name_jaccard", "name_containment", "name_jaro", "name_ratio", "exact_name",
    "domain_coverage", "nonlatin_either", "addr_jaccard", "addr_containment",
    "addr_char_dice", "name_char_dice", "house_match", "house_conflict",
    "pin_match", "pin_conflict", "shared_rare", "shared_name", "len_ratio",
    "addr_x_nonlatin", "addr_x_coverage", "name_x_addr", "soundex_match",
    "token_edit1_frac", "initialism_match",
    "addr_edit1_frac", "long_id_match",
]


def features(n1, a1, p1, h1, nl1, n2, a2, p2, h2, nl2, ids1="", ids2="") -> list[float]:
    nj = _jaccard(n1, n2)
    aj = _jaccard(a1, a2)
    cov = _coverage(n1, n2)
    nl = 1.0 if (nl1 or nl2) else 0.0
    hs1 = set(h1.split()) if h1 else set()
    hs2 = set(h2.split()) if h2 else set()
    if hs1 and hs2:
        house_match = 1.0 if hs1 & hs2 else 0.0
        house_conflict = 1.0 if not (hs1 & hs2) else 0.0
    else:
        house_match = 0.0
        house_conflict = 0.0
    if p1 and p2:
        pin_match = 1.0 if p1 == p2 else 0.0
        pin_conflict = 1.0 if p1 != p2 else 0.0
    else:
        pin_match = 0.0
        pin_conflict = 0.0
    sn = 0.0
    if n1 and n2:
        sn = min(len(set(n1.split()) & set(n2.split())), 5) / 5.0
    rare = min(shared_rare(a1, a2), 6) / 6.0
    if n1 and n2:
        len_ratio = min(len(n1), len(n2)) / max(len(n1), len(n2))
    else:
        len_ratio = 0.0
    return [
        nj,
        _containment(n1, n2),
        name_jaro(n1, n2),
        name_ratio(n1, n2),
        1.0 if n1 and n1 == n2 else 0.0,
        cov,
        nl,
        aj,
        _containment(a1, a2),
        _char_dice(a1, a2),
        _char_dice(n1, n2),
        house_match,
        house_conflict,
        pin_match,
        pin_conflict,
        rare,
        sn,
        len_ratio,
        aj * nl,
        aj * cov,
        nj * aj,
        1.0 if _longest_soundex(n1) and _longest_soundex(n1) == _longest_soundex(n2) else 0.0,
        token_edit1_frac(n1, n2),
        initialism_match(n1, n2),
        token_edit1_frac(a1, a2),
        long_id_match(ids1, ids2),
    ]


def rule_scores(X: np.ndarray) -> np.ndarray:
    """High-precision fallback. Returns 1.0 / 0.0 so a 0.5 threshold works."""
    nj = X[:, 0]
    jw = X[:, 2]
    exact = X[:, 4]
    cov = X[:, 5]
    nl = X[:, 6]
    aj = X[:, 7]
    house_c = X[:, 12]
    pin_m = X[:, 13]
    pin_c = X[:, 14]
    rare = X[:, 15]
    accept = (
        ((exact > 0.5) & (aj >= 0.15) & (pin_c < 0.5))
        | ((nj >= 0.67) & (aj >= 0.30) & (pin_c < 0.5))
        | ((jw >= 0.94) & (aj >= 0.35) & (pin_c < 0.5))
        | ((cov >= 0.66) & (aj >= 0.40) & (pin_c < 0.5) & (house_c < 0.5))
        | ((nl > 0.5) & (aj >= 0.55) & (rare >= 0.30) & (pin_c < 0.5))
        | ((pin_m > 0.5) & (nj >= 0.50) & (house_c < 0.5))
    )
    return accept.astype(np.float64)


# ---------------------------------------------------------------------------
# Blocking index
# ---------------------------------------------------------------------------

EXACT_CAP = 40
NAME_CAP = 60
ADDR_CAP = 40
SKEL_CAP = 25
PREFIX_CAP = 30
PIN_CAP = 40
MAX_CANDIDATES = 40

_NAME_STOP = {"the", "and", "of", "for", "und", "des", "du", "de", "la", "le", "les"}


class BlockIndex:
    """Country-prefixed posting lists. Overflowing keys are deleted, not truncated.

    Truncating a popular key keeps an arbitrary 40 businesses and still causes
    false merges. Deleting it forces the query to use a rarer token or the address.
    """

    def __init__(self) -> None:
        self.eids: list[str] = []
        self.names: list[str] = []
        self.addrs: list[str] = []
        self.pins: list[str] = []
        self.houses: list[str] = []
        self.ids: list[str] = []
        self.nonlatin = bytearray()
        self.post: dict[str, array.array | bool] = {}
        self.n_dropped = 0

    def _add(self, key: str, i: int, cap: int) -> None:
        slot = self.post.get(key, None)
        if slot is False:
            return
        if slot is None:
            buf = array.array("I")
            buf.append(i)
            self.post[key] = buf
            return
        if len(slot) >= cap:
            self.post[key] = False
            self.n_dropped += 1
            return
        slot.append(i)

    def add_raw(self, eid: str, business_name: str, business_address: str, country: str) -> None:
        name, skel, nonlatin = parse_name(business_name)
        addr, pin, house = parse_address(business_address, country)
        ids = long_ids(business_name, business_address)
        self._add_parsed(eid, country_key(country), name, skel, addr, pin, house, nonlatin, ids)

    def _add_parsed(self, eid, country, name, skel, addr, pin, house, nonlatin, ids) -> None:
        i = len(self.eids)
        self.eids.append(eid)
        self.names.append(name)
        self.addrs.append(addr)
        self.pins.append(pin)
        self.houses.append(house)
        self.ids.append(ids)
        self.nonlatin.append(nonlatin)
        pref = country + "\t"
        if name:
            self._add(pref + "E\t" + name, i, EXACT_CAP)
            seen = set()
            for tok in name.split():
                if len(tok) < 3 or tok in _NAME_STOP or tok in seen:
                    continue
                seen.add(tok)
                self._add(pref + "N\t" + tok, i, NAME_CAP)
            if len(skel) >= 10:
                self._add(pref + "C\t" + skel, i, SKEL_CAP)
            longest = max(name.split(), key=len)
            if len(longest) >= 6:
                self._add(pref + "P\t" + longest[:5], i, PREFIX_CAP)
        if addr:
            seen = set()
            for tok in addr.split():
                if len(tok) < 4 or tok in GENERIC or tok in seen:
                    continue
                seen.add(tok)
                self._add(pref + "A\t" + tok, i, ADDR_CAP)
        if pin:
            self._add(pref + "Z\t" + pin, i, PIN_CAP)

    def finalize(self) -> None:
        dead = [k for k, v in self.post.items() if v is False]
        for k in dead:
            del self.post[k]

    def __len__(self) -> int:
        return len(self.eids)

    def candidates(self, country: str, name: str, skel: str, addr: str, pin: str) -> list[int]:
        scores: dict[int, int] = {}

        def bump(key: str, weight: int) -> None:
            slot = self.post.get(key)
            if not slot:
                return
            for i in slot:  # type: ignore[union-attr]
                scores[i] = scores.get(i, 0) + weight

        pref = country_key(country) + "\t"
        if name:
            bump(pref + "E\t" + name, 10)
            for tok in name.split():
                if len(tok) >= 3 and tok not in _NAME_STOP:
                    bump(pref + "N\t" + tok, 3)
            longest = max(name.split(), key=len)
            if len(longest) >= 6:
                bump(pref + "P\t" + longest[:5], 2)
        if skel and len(skel) >= 10:
            bump(pref + "C\t" + skel, 4)
        if addr:
            for tok in addr.split():
                if len(tok) >= 4 and tok not in GENERIC:
                    bump(pref + "A\t" + tok, 2)
        if pin:
            bump(pref + "Z\t" + pin, 5)
        if not scores:
            return []
        if len(scores) <= MAX_CANDIDATES:
            return list(scores)
        return heapq.nlargest(MAX_CANDIDATES, scores, key=scores.__getitem__)


def build_index(paths: list[str], index: BlockIndex | None = None) -> BlockIndex:
    index = index or BlockIndex()
    t0 = time.time()
    n = 0
    for path in paths:
        print(f"Indexing {path}")
        with open(path, encoding="utf-8", errors="ignore", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                index.add_raw(
                    row["entity_id"],
                    row.get("business_name") or "",
                    row.get("business_address") or "",
                    row.get("country") or "",
                )
                n += 1
                if n % 500000 == 0:
                    print(f"  {n:,} target rows in {time.time() - t0:.0f}s")
    index.finalize()
    print(
        f"Index ready: {n:,} rows, {len(index.post):,} keys, "
        f"{index.n_dropped:,} saturated keys dropped, {time.time() - t0:.0f}s"
    )
    return index


# ---------------------------------------------------------------------------
# Metric and training
# ---------------------------------------------------------------------------

def entity_f05(pred: set[str], gold: set[str]) -> float:
    """Leaderboard F0.5 for one Source-1 entity, including the singleton rule."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    precision = tp / len(pred)
    recall = tp / len(gold)
    return (1.25 * precision * recall) / (0.25 * precision + recall)


def macro_f05(preds: dict[str, set[str]], golds: dict[str, set[str]]) -> float:
    if not golds:
        return 0.0
    total = 0.0
    for sid, gold in golds.items():
        total += entity_f05(preds.get(sid, set()), gold)
    return total / len(golds)


def load_ground_truth(path: str, wanted: set[str] | None = None) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = row["source1_entity_id"]
            if wanted is not None and sid not in wanted:
                continue
            raw = (row.get("matched_entity_ids") or "").strip()
            out[sid] = set(raw.split(",")) if raw else set()
            if wanted is not None and len(out) == len(wanted):
                break
    return out


def reservoir_source1(path: str, k: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    chosen: list[dict] = []
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            item = {
                "entity_id": row["entity_id"],
                "business_name": row.get("business_name") or "",
                "business_address": row.get("business_address") or "",
                "country": row.get("country") or "",
            }
            if i < k:
                chosen.append(item)
            else:
                j = rng.randint(0, i)
                if j < k:
                    chosen[j] = item
    return chosen


def _pair_matrix(index: BlockIndex, rows: list[dict], golds: dict[str, set[str]]):
    """Candidates the model will actually score, plus labels. Also returns blocking recall."""
    xs: list[list[float]] = []
    ys: list[int] = []
    groups: list[list[tuple[str, str]]] = []  # per entity: (eid, cand_eid) aligned with rows of X later
    true_hit = 0
    true_tot = 0
    # We store features in entity-major order so threshold search can slice them.
    entity_slices = []
    cursor = 0
    for row in rows:
        sid = row["entity_id"]
        name, skel, nl = parse_name(row["business_name"])
        addr, pin, house = parse_address(row["business_address"], row["country"])
        ids = long_ids(row["business_name"], row["business_address"])
        cand_ids = index.candidates(row["country"], name, skel, addr, pin)
        gold = golds.get(sid, set())
        got = set()
        start = cursor
        for ci in cand_ids:
            ceid = index.eids[ci]
            got.add(ceid)
            xs.append(features(
                name, addr, pin, house, nl,
                index.names[ci], index.addrs[ci], index.pins[ci], index.houses[ci], index.nonlatin[ci],
                ids, index.ids[ci],
            ))
            ys.append(1 if ceid in gold else 0)
            cursor += 1
        entity_slices.append((sid, start, cursor, gold, [index.eids[i] for i in cand_ids]))
        true_tot += len(gold)
        true_hit += len(gold & got)
    X = np.asarray(xs, dtype=np.float32) if xs else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.asarray(ys, dtype=np.int8) if ys else np.zeros(0, dtype=np.int8)
    recall = true_hit / true_tot if true_tot else 0.0
    return X, y, entity_slices, recall


def _predict_from_slices(scores: np.ndarray, slices, threshold: float) -> dict[str, set[str]]:
    preds = {}
    for sid, start, end, _gold, cand_eids in slices:
        chosen = set()
        if start == end:
            preds[sid] = chosen
            continue
        sl = scores[start:end]
        for eid, s in zip(cand_eids, sl):
            if s >= threshold:
                chosen.add(eid)
        preds[sid] = chosen
    return preds


def _gold_map(slices) -> dict[str, set[str]]:
    return {sid: gold for sid, _a, _b, gold, _c in slices}


def best_threshold(scores: np.ndarray, slices) -> tuple[float, float]:
    golds = _gold_map(slices)
    best_t, best_s = 0.5, -1.0
    # Coarse sweep then a finer pass around the winner. F0.5 is precision-heavy,
    # so the useful range is the high end, but singletons make the low end matter too.
    grid = [i / 100 for i in range(20, 96, 2)]
    for t in grid:
        preds = _predict_from_slices(scores, slices, t)
        s = macro_f05(preds, golds)
        if s > best_s:
            best_t, best_s = t, s
    fine_lo = max(0.05, best_t - 0.03)
    fine_hi = min(0.98, best_t + 0.03)
    t = fine_lo
    while t <= fine_hi + 1e-9:
        preds = _predict_from_slices(scores, slices, t)
        s = macro_f05(preds, golds)
        if s > best_s:
            best_t, best_s = t, s
        t = round(t + 0.005, 4)
    return best_t, best_s


class Scorer:
    def __init__(self, kind: str, threshold: float, model=None, scaler=None):
        self.kind = kind
        self.threshold = threshold
        self.model = model
        self.scaler = scaler

    def score(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.kind == "rules":
            return rule_scores(X)
        # LightGBM was fit on a numpy array. Sklearn warns on every batch otherwise,
        # and that warning flood is what fills the Colab log.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            if self.kind == "logreg":
                Xs = self.scaler.transform(X)
                return self.model.predict_proba(Xs)[:, 1]
            return self.model.predict_proba(X)[:, 1]


def fit_scorer(X_train, y_train, val_slices_builder):
    """Fit rules, logistic regression, and LightGBM. Keep the best on the validation entities.

    `val_slices_builder(scorer_without_threshold) -> (scores, slices)` is called so each
    model is judged by macro F0.5, not by pair accuracy.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    results = []

    # Rules have no fit. Threshold 0.5 on a 0/1 score.
    rule = Scorer("rules", 0.5)
    results.append(("rules", rule))

    if len(y_train) and y_train.min() != y_train.max():
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        logreg = LogisticRegression(max_iter=400, C=1.0, solver="lbfgs")
        logreg.fit(Xs, y_train)
        results.append(("logreg", Scorer("logreg", 0.5, logreg, scaler)))

        import lightgbm as lgb

        pos = max(int(y_train.sum()), 1)
        neg = max(int(len(y_train) - pos), 1)
        # Keep a mild precision bias: do not fully up-weight the positive class.
        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.06,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            scale_pos_weight=min(3.0, neg / pos),
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        order = np.argsort(clf.feature_importances_)[::-1]
        top = ", ".join(f"{FEATURE_NAMES[i]}={clf.feature_importances_[i]:.0f}" for i in order[:8])
        print("  lightgbm importance:", top)
        results.append(("lightgbm", Scorer("lightgbm", 0.5, clf)))

    best = None
    best_name = ""
    best_score = -1.0
    details = []
    for name, scorer in results:
        scores, slices = val_slices_builder(scorer)
        if name == "rules":
            t, s = 0.5, macro_f05(_predict_from_slices(scores, slices, 0.5), _gold_map(slices))
        else:
            t, s = best_threshold(scores, slices)
            scorer.threshold = t
        details.append((name, t, s))
        print(f"  {name:10s}  threshold={t:.3f}  val macro F0.5={s:.4f}")
        if s > best_score:
            best, best_name, best_score = scorer, name, s
    print(f"Selected {best_name} at threshold {best.threshold:.3f} (val F0.5={best_score:.4f})")
    return best, details


def blocking_and_score(index: BlockIndex, rows: list[dict], golds: dict[str, set[str]], scorer: Scorer):
    X, y, slices, recall = _pair_matrix(index, rows, golds)
    scores = scorer.score(X)
    preds = _predict_from_slices(scores, slices, scorer.threshold)
    return macro_f05(preds, _gold_map(slices)), recall, int(y.sum()) if len(y) else 0, len(y)


def iter_source1(path: str):
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield row


def write_predictions(s1_path: str, index: BlockIndex, scorer: Scorer, match_path: str, cand_path: str) -> None:
    """Stream Source 1. Batch model calls so LightGBM is not invoked once per entity."""
    t0 = time.time()
    n = 0
    matched_entities = 0
    batch_rows = []
    batch_parsed = []

    def flush(out_m, out_c):
        nonlocal matched_entities
        if not batch_rows:
            return
        xs = []
        spans = []
        cursor = 0
        cand_lists = []
        for parsed in batch_parsed:
            country, name, skel, addr, pin, house, nl, ids = parsed
            cands = index.candidates(country, name, skel, addr, pin)
            eids = []
            for ci in cands:
                xs.append(features(
                    name, addr, pin, house, nl,
                    index.names[ci], index.addrs[ci], index.pins[ci], index.houses[ci], index.nonlatin[ci],
                    ids, index.ids[ci],
                ))
                eids.append(index.eids[ci])
            spans.append((cursor, cursor + len(eids)))
            cand_lists.append(eids)
            cursor += len(eids)
        X = np.asarray(xs, dtype=np.float32) if xs else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        scores = scorer.score(X) if xs else np.zeros(0)
        for row, (start, end), eids in zip(batch_rows, spans, cand_lists):
            chosen = []
            if start != end:
                for eid, s in zip(eids, scores[start:end]):
                    if s >= scorer.threshold:
                        chosen.append(eid)
            # unique, stable
            cand_s = ",".join(sorted(set(eids)))
            match_s = ",".join(sorted(set(chosen)))
            out_c.write(f"{row['entity_id']}\t{cand_s}\n")
            out_m.write(f"{row['entity_id']}\t{match_s}\n")
            if match_s:
                matched_entities += 1
        batch_rows.clear()
        batch_parsed.clear()

    with open(match_path, "w", encoding="utf-8", newline="") as out_m, open(
        cand_path, "w", encoding="utf-8", newline=""
    ) as out_c:
        out_m.write("source1_entity_id\tmatched_entity_ids\n")
        out_c.write("source1_entity_id\tcandidate_entity_ids\n")
        for row in iter_source1(s1_path):
            name, skel, nl = parse_name(row.get("business_name") or "")
            addr, pin, house = parse_address(row.get("business_address") or "", row.get("country") or "")
            ids = long_ids(row.get("business_name") or "", row.get("business_address") or "")
            batch_rows.append(row)
            batch_parsed.append((row.get("country") or "", name, skel, addr, pin, house, nl, ids))
            n += 1
            if len(batch_rows) >= 512:
                flush(out_m, out_c)
            if n % 200000 == 0:
                print(f"  scored {n:,} source-1 entities in {time.time() - t0:.0f}s")
        flush(out_m, out_c)
    print(
        f"Wrote predictions for {n:,} entities ({matched_entities:,} non-empty) "
        f"in {time.time() - t0:.0f}s"
    )


def _safe_country(country: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", country_key(country))
    return cleaned or "UNK"


def shard_sources(paths: list[str], out_dir: str) -> dict[str, str]:
    """Split Source 2/3 into one TSV per country so only one country sits in RAM.

    Returns {country_key: filepath}. Raw text is copied; normalization happens
    later, when that country is indexed.
    """
    os.makedirs(out_dir, exist_ok=True)
    handles: dict[str, tuple[str, object]] = {}
    n = 0
    t0 = time.time()
    try:
        for path in paths:
            print(f"Sharding {path}")
            with open(path, encoding="utf-8", errors="ignore", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    c = country_key(row.get("country") or "") or "UNK"
                    if c not in handles:
                        fp_path = os.path.join(out_dir, _safe_country(c) + ".tsv")
                        fp = open(fp_path, "w", encoding="utf-8", newline="")
                        fp.write("entity_id\tbusiness_name\tbusiness_address\tcountry\n")
                        handles[c] = (fp_path, fp)
                    name = (row.get("business_name") or "").replace("\t", " ").replace("\n", " ")
                    addr = (row.get("business_address") or "").replace("\t", " ").replace("\n", " ")
                    handles[c][1].write(
                        f"{row['entity_id']}\t{name}\t{addr}\t{row.get('country') or ''}\n"
                    )
                    n += 1
                    if n % 1000000 == 0:
                        print(f"  sharded {n:,} rows in {time.time() - t0:.0f}s")
    finally:
        for _path, fp in handles.values():
            fp.close()
    print(f"Sharded {n:,} rows into {len(handles)} countries: {sorted(handles)}")
    return {c: path for c, (path, _fp) in handles.items()}


def _offset_slices(slices, offset: int):
    return [
        (sid, start + offset, end + offset, gold, cands)
        for sid, start, end, gold, cands in slices
    ]


def _accumulate_country(index, rows, golds, bucket):
    """Append this country's pair matrix onto bucket = [X_parts, y_parts, slices, hit, tot]."""
    if not rows:
        return
    X, y, slices, recall = _pair_matrix(index, rows, golds)
    offset = sum(len(p) for p in bucket[0])
    bucket[0].append(X)
    bucket[1].append(y)
    bucket[2].extend(_offset_slices(slices, offset))
    # recall was hit/tot for this country only; keep raw counts via the gold sizes
    hit = 0
    tot = 0
    for sid, _s, _e, gold, cands in slices:
        tot += len(gold)
        hit += len(set(gold) & set(cands))
    bucket[3] += hit
    bucket[4] += tot
    return recall


def _stack_bucket(bucket):
    parts = [p for p in bucket[0] if len(p)]
    X = np.concatenate(parts, axis=0) if parts else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    yparts = [p for p in bucket[1] if len(p)]
    y = np.concatenate(yparts, axis=0) if yparts else np.zeros(0, dtype=np.int8)
    recall = bucket[3] / bucket[4] if bucket[4] else 0.0
    return X, y, bucket[2], recall


def train_and_calibrate(s1_path, s2_path, s3_path, gt_path, sample_size=20000, seed=42, shard_dir=None):
    """Fit on a Source-1 sample. Index one country at a time so Colab stays under ~13GB."""
    print(f"Sampling {sample_size:,} Source-1 entities...")
    rows = reservoir_source1(s1_path, sample_size, seed=seed)
    wanted = {r["entity_id"] for r in rows}
    golds = load_ground_truth(gt_path, wanted)
    for r in rows:
        golds.setdefault(r["entity_id"], set())
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    n_train = int(n * 0.60)
    n_val = int(n * 0.20)
    splits = {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "report": rows[n_train + n_val :],
    }
    print(
        f"Split: train {len(splits['train']):,}  val {len(splits['val']):,}  "
        f"report {len(splits['report']):,}"
    )
    by_country = {name: {} for name in splits}
    for name, group in splits.items():
        for row in group:
            by_country[name].setdefault(country_key(row["country"]) or "UNK", []).append(row)

    shard_dir = shard_dir or os.path.join(os.path.dirname(s2_path), "_shards_train")
    shards = shard_sources([s2_path, s3_path], shard_dir)
    buckets = {name: [[], [], [], 0, 0] for name in splits}

    for country, path in shards.items():
        print(f"\n=== Country {country} ===")
        index = build_index([path])
        for name in splits:
            _accumulate_country(index, by_country[name].get(country, []), golds, buckets[name])
        del index
        gc.collect()

    # Source-1 countries that never appeared in Source 2/3 still count in the metric.
    present = set(shards)
    for name in splits:
        missing_rows = []
        for c, group in by_country[name].items():
            if c not in present:
                missing_rows.extend(group)
        if missing_rows:
            _accumulate_country(BlockIndex(), missing_rows, golds, buckets[name])

    X_train, y_train, _train_slices, train_recall = _stack_bucket(buckets["train"])
    X_val, _y_val, val_slices, val_recall = _stack_bucket(buckets["val"])
    print(
        f"\nTrain pairs={len(y_train):,}  positives={int(y_train.sum()) if len(y_train) else 0:,}  "
        f"blocking recall={train_recall:.3f}"
    )
    print(f"Val blocking recall={val_recall:.3f}")

    def val_builder(scorer: Scorer):
        return scorer.score(X_val), val_slices

    print("Fitting models and sweeping thresholds on macro F0.5...")
    scorer, details = fit_scorer(X_train, y_train, val_builder)

    X_report, y_report, report_slices, report_recall = _stack_bucket(buckets["report"])
    report_scores = scorer.score(X_report)
    report_preds = _predict_from_slices(report_scores, report_slices, scorer.threshold)
    report_f = macro_f05(report_preds, _gold_map(report_slices))
    print(f"REPORT macro F0.5={report_f:.4f}  blocking recall={report_recall:.3f}")
    print("Trust the report number. The validation number was used to pick the model and threshold.")
    del X_train, X_val, X_report, buckets
    gc.collect()
    if os.path.basename(shard_dir).startswith("_shards") or "shards" in os.path.basename(shard_dir):
        shutil.rmtree(shard_dir, ignore_errors=True)
    return scorer, {
        "train_blocking_recall": train_recall,
        "val_blocking_recall": val_recall,
        "report_blocking_recall": report_recall,
        "report_f05": report_f,
        "details": details,
        "positives": int(y_train.sum()) if len(y_train) else 0,
        "pairs": int(len(y_train)),
        "report_positives": int(y_report.sum()) if len(y_report) else 0,
    }


def predict_test(s1_path, s2_path, s3_path, scorer: Scorer, match_path: str, cand_path: str, shard_dir=None):
    """Score every Source-1 row, one country at a time."""
    shard_dir = shard_dir or os.path.join(os.path.dirname(s2_path), "_shards_test")
    shards = shard_sources([s2_path, s3_path], shard_dir)
    seen_ids = set()
    t0 = time.time()
    n = 0
    matched_entities = 0
    with open(match_path, "w", encoding="utf-8", newline="") as out_m, open(
        cand_path, "w", encoding="utf-8", newline=""
    ) as out_c:
        out_m.write("source1_entity_id\tmatched_entity_ids\n")
        out_c.write("source1_entity_id\tcandidate_entity_ids\n")
        for country, path in shards.items():
            print(f"\n=== Predicting country {country} ===")
            index = build_index([path])
            batch_rows = []
            batch_parsed = []

            def flush():
                nonlocal matched_entities
                if not batch_rows:
                    return
                xs = []
                spans = []
                cursor = 0
                cand_lists = []
                for parsed in batch_parsed:
                    _country, name, skel, addr, pin, house, nl, ids = parsed
                    cands = index.candidates(_country, name, skel, addr, pin)
                    eids = []
                    for ci in cands:
                        xs.append(features(
                            name, addr, pin, house, nl,
                            index.names[ci], index.addrs[ci], index.pins[ci],
                            index.houses[ci], index.nonlatin[ci],
                            ids, index.ids[ci],
                        ))
                        eids.append(index.eids[ci])
                    spans.append((cursor, cursor + len(eids)))
                    cand_lists.append(eids)
                    cursor += len(eids)
                X = np.asarray(xs, dtype=np.float32) if xs else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
                scores = scorer.score(X) if len(xs) else np.zeros(0)
                for row, (start, end), eids in zip(batch_rows, spans, cand_lists):
                    chosen = []
                    if start != end:
                        for eid, s in zip(eids, scores[start:end]):
                            if s >= scorer.threshold:
                                chosen.append(eid)
                    out_c.write(f"{row['entity_id']}\t{','.join(sorted(set(eids)))}\n")
                    match_s = ",".join(sorted(set(chosen)))
                    out_m.write(f"{row['entity_id']}\t{match_s}\n")
                    if match_s:
                        matched_entities += 1
                batch_rows.clear()
                batch_parsed.clear()

            for row in iter_source1(s1_path):
                if (country_key(row.get("country") or "") or "UNK") != country:
                    continue
                name, skel, nl = parse_name(row.get("business_name") or "")
                addr, pin, house = parse_address(row.get("business_address") or "", row.get("country") or "")
                ids = long_ids(row.get("business_name") or "", row.get("business_address") or "")
                batch_rows.append(row)
                batch_parsed.append((row.get("country") or "", name, skel, addr, pin, house, nl, ids))
                seen_ids.add(row["entity_id"])
                n += 1
                if len(batch_rows) >= 512:
                    flush()
                if n % 200000 == 0:
                    print(f"  scored {n:,} source-1 entities in {time.time() - t0:.0f}s")
            flush()
            del index
            gc.collect()

        # Countries present in Source 1 but absent from Source 2/3: legal singletons.
        for row in iter_source1(s1_path):
            if row["entity_id"] in seen_ids:
                continue
            out_m.write(f"{row['entity_id']}\t\n")
            out_c.write(f"{row['entity_id']}\t\n")
            n += 1
    print(
        f"Wrote predictions for {n:,} entities ({matched_entities:,} non-empty) "
        f"in {time.time() - t0:.0f}s"
    )
    if shard_dir and (os.path.basename(shard_dir).startswith("_shards") or "shards" in os.path.basename(shard_dir)):
        shutil.rmtree(shard_dir, ignore_errors=True)


def save_scorer(scorer: Scorer, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scorer, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_scorer(path: str) -> Scorer:
    with open(path, "rb") as f:
        scorer = pickle.load(f)
    if not isinstance(scorer, Scorer):
        raise TypeError(f"{path} did not contain a Scorer")
    return scorer
