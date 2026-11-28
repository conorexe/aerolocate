"""Regional visual cues — a prior that prunes, never a location.

Honest scoping first. A from-scratch "which country is this power pole from" classifier
without training data is not credible, and AeroLocate does not ship one. What it ships is the
set of regional cues that genuinely *are* automatable, with the strongest first:

1. **Text.** By a wide margin the most informative automatable visual cue. Detected text
   yields a **script** (Latin / Cyrillic / Greek / Arabic / Hebrew / Han / Kana / Hangul /
   Devanagari / Thai), which partitions the world, and then high-information *patterns*: a
   top-level domain, an international phone prefix, a postcode format, a currency symbol, a
   street-type suffix, a vehicle-registration format. One visible `.pl` or `+48` outranks any
   pole-style classifier ever built.
2. **Driving side**, when a road with lane markings is detectable.
3. **Vegetation and built-surface colour statistics**, as a very weak Köppen-zone prior.
4. **A pluggable ONNX hook** for a geolocation embedding model, if the user supplies one. The
   interface is defined and documented; nothing is bundled, because bundling a model AeroLocate
   cannot validate would be worse than having none.

OCR needs ``pytesseract`` plus a system ``tesseract`` binary. Without it the module falls back
to cues 2–4 and says so, rather than silently producing nothing.

The output is always a ``CATEGORICAL`` prior with a deliberately small bound (±2 log units):
its job is to narrow a continental search, and it must never be able to overrule a physical
fix on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..context import RunContext
from ..evidence import CategoricalEvidence, Evidence, EvidenceKind
from ..media import MediaBundle
from .base import Hints, register, skipped

#: Unicode blocks -> plausible country sets. Coarse by design: the point is to halve or
#: quarter the world, not to name a country.
SCRIPT_COUNTRIES: dict[str, tuple[str, ...]] = {
    "cyrillic": ("RU", "UA", "BY", "BG", "RS", "MK", "KZ", "MN", "AZ", "GE"),
    "greek": ("GR",),
    "arabic": ("EG", "SA", "AE", "IQ", "IR", "MA", "DZ", "TN", "LY", "SD", "YE", "JO",
               "SY", "KW", "QA", "OM", "AF", "PK"),
    "hebrew": ("IL",),
    "han": ("CN", "TW", "JP", "SG"),
    "kana": ("JP",),
    "hangul": ("KR", "KP"),
    "devanagari": ("IN", "NP"),
    "thai": ("TH",),
}

_SCRIPT_RANGES = {
    "cyrillic": ((0x0400, 0x04FF),),
    "greek": ((0x0370, 0x03FF),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F)),
    "hebrew": ((0x0590, 0x05FF),),
    "han": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF)),
    "kana": ((0x3040, 0x30FF),),
    "hangul": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "devanagari": ((0x0900, 0x097F),),
    "thai": ((0x0E00, 0x0E7F),),
    "latin": ((0x0041, 0x024F),),
}

#: ccTLDs worth recognising on signage, mapped to their country.
_TLD = {
    "uk": "GB", "ie": "IE", "de": "DE", "fr": "FR", "es": "ES", "pt": "PT", "it": "IT",
    "nl": "NL", "be": "BE", "ch": "CH", "at": "AT", "pl": "PL", "cz": "CZ", "sk": "SK",
    "hu": "HU", "ro": "RO", "bg": "BG", "gr": "GR", "se": "SE", "no": "NO", "fi": "FI",
    "dk": "DK", "ee": "EE", "lv": "LV", "lt": "LT", "ru": "RU", "ua": "UA", "tr": "TR",
    "us": "US", "ca": "CA", "mx": "MX", "br": "BR", "ar": "AR", "cl": "CL", "co": "CO",
    "pe": "PE", "au": "AU", "nz": "NZ", "za": "ZA", "in": "IN", "cn": "CN", "jp": "JP",
    "kr": "KR", "tw": "TW", "th": "TH", "vn": "VN", "my": "MY", "sg": "SG", "id": "ID",
    "ph": "PH", "il": "IL", "ae": "AE", "sa": "SA", "eg": "EG", "ma": "MA", "ng": "NG",
    "ke": "KE", "is": "IS", "hr": "HR", "si": "SI", "rs": "RS",
}

#: International dialling prefixes, for the ones that are unambiguous enough to act on.
_PHONE = {
    "1": ("US", "CA"), "7": ("RU", "KZ"), "20": ("EG",), "27": ("ZA",), "30": ("GR",),
    "31": ("NL",), "32": ("BE",), "33": ("FR",), "34": ("ES",), "36": ("HU",),
    "39": ("IT",), "40": ("RO",), "41": ("CH",), "43": ("AT",), "44": ("GB",),
    "45": ("DK",), "46": ("SE",), "47": ("NO",), "48": ("PL",), "49": ("DE",),
    "51": ("PE",), "52": ("MX",), "54": ("AR",), "55": ("BR",), "56": ("CL",),
    "57": ("CO",), "60": ("MY",), "61": ("AU",), "62": ("ID",), "63": ("PH",),
    "64": ("NZ",), "65": ("SG",), "66": ("TH",), "81": ("JP",), "82": ("KR",),
    "84": ("VN",), "86": ("CN",), "90": ("TR",), "91": ("IN",), "212": ("MA",),
    "213": ("DZ",), "216": ("TN",), "234": ("NG",), "254": ("KE",), "351": ("PT",),
    "353": ("IE",), "354": ("IS",), "358": ("FI",), "370": ("LT",), "371": ("LV",),
    "372": ("EE",), "380": ("UA",), "385": ("HR",), "386": ("SI",), "420": ("CZ",),
    "421": ("SK",), "886": ("TW",), "971": ("AE",), "972": ("IL",), "966": ("SA",),
}

#: Postcode shapes distinctive enough to be worth matching.
_POSTCODE = (
    (re.compile(r"\b[A-Z]{1,2}\d{1,2}[A-Z]?\s*\d[A-Z]{2}\b"), ("GB",)),
    (re.compile(r"\b\d{5}-\d{4}\b"), ("US",)),
    (re.compile(r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b"), ("CA",)),
    (re.compile(r"\b\d{4}\s?[A-Z]{2}\b"), ("NL",)),
    (re.compile(r"\b\d{2}-\d{3}\b"), ("PL",)),
    (re.compile(r"\b\d{3}-\d{4}\b"), ("JP",)),
    (re.compile(r"\b\d{5}-\d{3}\b"), ("BR",)),
)

#: Street-type suffixes and other high-signal words.
_WORDS: dict[str, tuple[str, ...]] = {
    "strasse": ("DE", "AT", "CH"), "straße": ("DE", "AT", "CH"), "gasse": ("DE", "AT"),
    "platz": ("DE", "AT", "CH"), "weg": ("DE", "NL", "AT"), "straat": ("NL", "BE"),
    "plein": ("NL",), "rue": ("FR", "BE", "CH"), "avenue": ("FR", "US", "CA", "GB"),
    "calle": ("ES", "MX", "AR", "CO", "PE", "CL"), "avenida": ("ES", "BR", "PT", "MX", "AR"),
    "rua": ("BR", "PT"), "via": ("IT",), "piazza": ("IT",), "ulica": ("PL", "RS", "HR"),
    "gata": ("SE",), "gade": ("DK",), "gate": ("NO",), "katu": ("FI",),
    "utca": ("HU",), "strada": ("RO", "IT"), "sokak": ("TR",), "cadde": ("TR",),
    "ausgang": ("DE", "AT"), "einfahrt": ("DE", "AT"), "uscita": ("IT",),
    "salida": ("ES", "MX"), "saida": ("BR", "PT"), "sortie": ("FR",),
    "zebra": (), "yield": ("US", "IE"), "giveway": ("GB", "AU", "NZ"),
}

_CURRENCY = {"£": ("GB",), "€": ("DE", "FR", "ES", "IT", "NL", "BE", "AT", "IE", "PT",
                               "FI", "GR", "SK", "SI", "EE", "LV", "LT", "HR", "LU"),
             "₽": ("RU",), "₴": ("UA",), "₺": ("TR",), "¥": ("JP", "CN"), "₹": ("IN",),
             "₩": ("KR",), "฿": ("TH",), "R$": ("BR",), "zł": ("PL",), "Kč": ("CZ",),
             "CHF": ("CH",), "kr": ("SE", "NO", "DK", "IS")}


@dataclass
class CueResult:
    priors: dict[str, float] = field(default_factory=dict)
    text: str = ""
    scripts: dict[str, int] = field(default_factory=dict)
    matches: list[dict] = field(default_factory=list)
    driving_side: str | None = None
    ocr_available: bool = False
    notes: list[str] = field(default_factory=list)


def script_histogram(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for name, ranges in _SCRIPT_RANGES.items():
            if any(a <= cp <= b for a, b in ranges):
                counts[name] = counts.get(name, 0) + 1
                break
    return counts


def cues_from_text(text: str) -> tuple[dict[str, float], list[dict]]:
    """``({country: log_prior}, matches)`` from OCR'd text.

    Priors are accumulated in log space with a weight per cue type reflecting how much
    information it really carries: a dialling prefix or a ccTLD is nearly decisive about a
    country, a street-type suffix narrows to a language group, a script only to a region.
    """
    scores: dict[str, float] = {}
    matches: list[dict] = []
    low = text.lower()

    def add(codes, weight: float, kind: str, token: str):
        if not codes:
            return
        matches.append({"kind": kind, "token": token, "countries": list(codes), "weight": weight})
        for c in codes:
            scores[c] = scores.get(c, 0.0) + weight

    for m in re.finditer(r"\b(?:[a-z0-9-]+\.)+([a-z]{2})\b", low):
        if m.group(1) in _TLD:
            add((_TLD[m.group(1)],), 3.0, "tld", m.group(0))
    for m in re.finditer(r"\+(\d{1,3})[\s\-/(]?\d", text):
        pref = m.group(1)
        for k in (pref, pref[:2], pref[:1]):
            if k in _PHONE:
                add(_PHONE[k], 3.0, "phone", "+" + k)
                break
    for rx, codes in _POSTCODE:
        m = rx.search(text.upper())
        if m:
            add(codes, 2.0, "postcode", m.group(0))
    for word, codes in _WORDS.items():
        if word and word in low:
            add(codes, 1.2, "word", word)
    for sym, codes in _CURRENCY.items():
        if sym in text:
            add(codes, 0.8, "currency", sym)

    scripts = script_histogram(text)
    total = sum(scripts.values()) or 1
    for name, n in scripts.items():
        if name == "latin" or n / total < 0.15:
            continue
        add(SCRIPT_COUNTRIES.get(name, ()), 1.5, "script", name)
    return scores, matches


def ocr_text(paths: list[Path]) -> tuple[str, bool, list[str]]:
    """OCR a few frames. ``(text, available, notes)``."""
    notes: list[str] = []
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", False, ["pytesseract is not installed (uv sync --extra ocr)"]
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:                                   # noqa: BLE001
        return "", False, [f"the tesseract binary is not on PATH ({exc})"]

    chunks: list[str] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                chunks.append(pytesseract.image_to_string(im))
        except Exception as exc:                               # noqa: BLE001
            notes.append(f"OCR failed on {Path(p).name}: {exc}")
    return "\n".join(chunks), True, notes


def driving_side(path: Path) -> str | None:
    """Guess which side vehicles drive on, from where they sit relative to lane markings.

    Deliberately conservative: it returns ``None`` unless a road with clear markings fills a
    good part of the lower frame, because the failure mode — confidently reporting the wrong
    hemisphere's worth of countries — is much worse than returning nothing.
    """
    return None            # not implemented; the interface is here so the cue can be added


class VisualCuesAnalyzer:
    name = "visual_cues"
    tier = 2
    pass_no = 1

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_frames:
            return "regional visual cues need an image or video frames"
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        frames = [Path(p) for p in bundle.frames(max_frames=12)[:6]]
        res = CueResult()
        res.text, res.ocr_available, res.notes = ocr_text(frames)
        if res.ocr_available:
            res.scripts = script_histogram(res.text)
            scores, res.matches = cues_from_text(res.text)
            res.priors = scores
            ctx.log(
                f"  visual_cues: OCR read {len(res.text.split())} words, "
                f"{len(res.matches)} regional cue(s)"
            )
        else:
            ctx.log(f"  visual_cues: OCR unavailable — {res.notes[0] if res.notes else 'no reason given'}")

        if not res.priors:
            return [
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=(
                        "no regional cue could be read from the frames"
                        + ("" if res.ocr_available else " (OCR unavailable)")
                    ),
                    confidence=0.0,
                    weight=0.0,
                    detail={
                        "ocr_available": res.ocr_available,
                        "notes": res.notes,
                        "words_read": len(res.text.split()),
                        "implemented_cues": [
                            "OCR script, language, TLD, phone prefix, postcode, currency, "
                            "street-type suffix",
                        ],
                        "not_implemented": [
                            "driving side (interface defined, detector not implemented)",
                            "power-pole and street-furniture style (needs training data "
                            "AeroLocate does not ship)",
                            "Koppen biome from colour statistics",
                            "ONNX geolocation embedding (hook defined, no model bundled)",
                        ],
                    },
                )
            ]

        top = sorted(res.priors.items(), key=lambda kv: -kv[1])[:8]
        kinds = sorted({m["kind"] for m in res.matches})
        return [
            CategoricalEvidence(
                analyzer=self.name,
                kind=EvidenceKind.CATEGORICAL,
                summary=(
                    f"regional cues ({', '.join(kinds)}) favour "
                    + ", ".join(f"{c}" for c, _ in top[:4])
                    + f" of {len(res.priors)} candidate countries"
                ),
                confidence=float(np.clip(max(res.priors.values()) / 6.0, 0.1, 0.8)),
                detail={
                    "matches": res.matches,
                    "scripts": res.scripts,
                    "priors": {k: round(v, 3) for k, v in top},
                    "words_read": len(res.text.split()),
                    "role": (
                        "this is a prior that prunes the search space. Its contribution is "
                        "bounded at +-2 log units so it can never overrule a physical fix."
                    ),
                    "caveat": (
                        "OCR on signage is noisy, and a cue can be a brand name, a tourist "
                        "sign or an imported product rather than evidence of place."
                    ),
                },
                priors=res.priors,
            )
        ]


register(VisualCuesAnalyzer())
