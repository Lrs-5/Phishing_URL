"""URL-only lexical and structural feature extraction. No network requests are made."""
import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlparse

SUSPICIOUS_WORDS = {
    "login", "verify", "update", "secure", "account", "bank", "signin",
    "password", "confirm", "wallet", "billing", "payment", "support",
    "recover", "webscr", "ebayisapi", "credential", "auth"
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "bit.do", "cutt.ly", "rebrand.ly"
}


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_features(url: str) -> dict:
    raw = str(url).strip()
    candidate = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else "http://" + raw
    try:
        parsed = urlparse(candidate)
    except ValueError:
        parsed = urlparse("")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    full = raw.lower()
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0
    labels = [x for x in host.split(".") if x]
    tokens = re.split(r"[^a-z0-9]+", full)
    try:
        port = parsed.port
    except ValueError:
        port = None
    return {
        "url_length": len(raw),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_at": raw.count("@"),
        "count_question": raw.count("?"),
        "count_equal": raw.count("="),
        "count_underscore": raw.count("_"),
        "count_percent": raw.count("%"),
        "count_slash": raw.count("/"),
        "count_digits": sum(c.isdigit() for c in raw),
        "count_letters": sum(c.isalpha() for c in raw),
        "digit_ratio": sum(c.isdigit() for c in raw) / max(len(raw), 1),
        "special_char_count": sum(not c.isalnum() for c in raw),
        "subdomain_count": max(len(labels) - 2, 0),
        "has_ip_address": has_ip,
        "https_scheme": int(parsed.scheme.lower() == "https"),
        "has_port": int(port is not None),
        "has_double_slash_path": int("//" in path),
        "has_at_symbol": int("@" in raw),
        "has_hyphen_in_hostname": int("-" in host),
        "has_punycode": int("xn--" in host),
        "is_shortened_url": int(host in SHORTENERS),
        "suspicious_keyword_count": sum(1 for t in tokens if t in SUSPICIOUS_WORDS),
        "has_suspicious_keyword": int(any(t in SUSPICIOUS_WORDS for t in tokens)),
        "hostname_entropy": _entropy(host),
        "url_entropy": _entropy(raw),
        "tld_length": len(host.rsplit(".", 1)[-1]) if "." in host else 0,
    }


def feature_frame(urls):
    import pandas as pd
    return pd.DataFrame([extract_features(u) for u in urls])
