"""Megfigyelhető e-mail-jellemzők és magyarázható, szabályalapú kockázatértékelés.

Nincs hálózati kérés, linkmegnyitás vagy mellékletfuttatás. A hiányzó adat None.
"""

import ipaddress
import re
import unicodedata
from email.utils import parseaddr
from html import unescape
from pathlib import PureWindowsPath
from urllib.parse import urlsplit

URL_PATTERN = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
URGENCY_TERMS = (
    "urgent", "immediately", "action required", "within 24 hours", "account will be suspended",
    "sürgős", "azonnal", "haladéktalanul", "24 órán belül", "fiókja zárolásra kerül",
)
CREDENTIAL_TERMS = (
    "password", "verify your account", "confirm your account", "login", "credit card",
    "credentials", "jelszó", "bejelentkezés", "bankkártya", "erősítse meg fiókját",
)
DANGEROUS_EXTENSIONS = {
    ".exe", ".scr", ".com", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar",
    ".msi", ".docm", ".xlsm", ".pptm", ".lnk", ".iso", ".hta",
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl"}


def fold_text(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def find_terms(text, terms):
    normalized = fold_text(text)
    return [term for term in terms if re.search(r"(?<!\w)" + re.escape(fold_text(term)) + r"(?!\w)", normalized)]


def sender_domain(value):
    if not value:
        return None
    try:
        address = parseaddr(value)[1]
    except (ValueError, TypeError):
        return None
    if not re.fullmatch(r"[^\s<>@]+@[^\s<>@]+\.[^\s<>@]+", address):
        return None
    return address.rsplit("@", 1)[1].casefold().rstrip(".")


def extract_features(record):
    text = unescape(str(record.get("subject", "")) + "\n" + str(record.get("body", "")))
    # A forrás urls oszlopa vegyes (jelző vagy lista); kizárólag szövegből dolgozunk.
    urls = sorted({match.rstrip(".,;!?)]}") for match in URL_PATTERN.findall(text)})
    url_features = dict.fromkeys(
        ("url_ip_host", "url_http", "url_punycode", "url_shortener", "url_userinfo"), False
    )
    invalid_urls = 0
    for raw in urls:
        try:
            parsed = urlsplit("https://" + raw if raw.casefold().startswith("www.") else raw)
            host = (parsed.hostname or "").casefold()
            if not host:
                invalid_urls += 1
                continue
            try:
                ipaddress.ip_address(host)
                url_features["url_ip_host"] = True
            except ValueError:
                pass
            url_features["url_http"] |= raw.casefold().startswith("http://")
            url_features["url_punycode"] |= any(part.startswith("xn--") for part in host.split("."))
            url_features["url_shortener"] |= host in SHORTENERS
            url_features["url_userinfo"] |= parsed.username is not None
        except ValueError:
            invalid_urls += 1
    sender = record.get("sender") or ""
    reply_to = record.get("reply_to") or ""
    domain, reply_domain = sender_domain(sender), sender_domain(reply_to)
    attachments = record.get("attachments")
    if attachments is not None and (
        not isinstance(attachments, list) or not all(isinstance(name, str) for name in attachments)
    ):
        raise ValueError("Az attachments mező fájlnevek listája vagy null lehet.")
    risky = None if attachments is None else any(
        PureWindowsPath(name).suffix.casefold() in DANGEROUS_EXTENSIONS for name in attachments
    )
    urgency = find_terms(text, URGENCY_TERMS)
    credentials = find_terms(text, CREDENTIAL_TERMS)
    return {
        "sender_known": bool(sender),
        "sender_syntax_invalid": None if not sender else domain is None,
        "reply_to_domain_mismatch": None if domain is None or reply_domain is None else domain != reply_domain,
        "url_count": len(urls),
        "invalid_url_count": invalid_urls,
        **url_features,
        "urgency": bool(urgency),
        "urgency_terms": urgency,
        "credential_request": bool(credentials),
        "credential_terms": credentials,
        "attachments_known": attachments is not None,
        "attachment_count": None if attachments is None else len(attachments),
        "dangerous_attachment_extension": risky,
    }


REASONS = {
    "model_positive": "A szöveges modell adathalásznak sorolta a levelet.",
    "sender_syntax_invalid": "Szokatlan feladócím-formátum.",
    "reply_to_domain_mismatch": "A feladó és a válaszcím domainje eltér.",
    "url_ip_host": "Legalább egy link IP-címet tartalmaz domain helyett.",
    "url_http": "Legalább egy link HTTP-sémát használ.",
    "url_punycode": "Legalább egy link punycode-domainre mutat.",
    "url_shortener": "A linkek között ismert rövidítőformátum szerepel.",
    "url_userinfo": "Legalább egy URL felhasználónév-részt tartalmaz.",
    "urgency": "Sürgető kifejezés található a szövegben.",
    "credential_request": "Hozzáféréshez vagy érzékeny adathoz kapcsolódó kifejezés található.",
    "dangerous_attachment_extension": "Futtatható vagy aktív tartalmú mellékletre utaló kiterjesztés.",
}


def validate_risk_config(config):
    weights = config.get("weights", {})
    if set(weights) != set(REASONS):
        raise ValueError("A kockázati konfiguráció jellemzőlistája hiányos vagy ismeretlen elemet tartalmaz.")
    if any(type(points) is not int or not 0 <= points <= 100 for points in weights.values()):
        raise ValueError("A kockázati súlyok 0 és 100 közötti egész számok lehetnek.")
    thresholds = config.get("thresholds", {})
    medium, high = thresholds.get("medium"), thresholds.get("high")
    if type(medium) is not int or type(high) is not int or not 0 < medium < high <= 100:
        raise ValueError("Hibás kockázati küszöbértékek.")


def assess_risk(features, predicted_label, config):
    flags = {**features, "model_positive": int(predicted_label) == 1}
    reasons = [
        {"feature": name, "points": points, "reason": REASONS[name]}
        for name, points in config["weights"].items() if flags.get(name) is True
    ]
    score = min(100, sum(item["points"] for item in reasons))
    thresholds = config["thresholds"]
    category = "magas" if score >= thresholds["high"] else "közepes" if score >= thresholds["medium"] else "alacsony"
    unknown = []
    if not features["sender_known"]:
        unknown.append("feladó")
    if features["reply_to_domain_mismatch"] is None:
        unknown.append("feladó és válaszcím összevetése")
    if not features["attachments_known"]:
        unknown.append("mellékletek")
    return {"score": score, "category": category, "reasons": reasons, "unknown_checks": unknown}
