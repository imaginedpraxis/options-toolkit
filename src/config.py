import os
from pathlib import Path
from zoneinfo import ZoneInfo

# -----------------------------
# Tiny .env loader (no deps)
# -----------------------------
def _load_env(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # support: export KEY=val
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        # strip simple inline comments
        if "#" in v:
            v = v.split("#", 1)[0].rstrip()
        # do not override already-set process env
        os.environ.setdefault(k, v)

_load_env()  # load early (safe no-op if file missing)

# -----------------------------
# Helpers
# -----------------------------
def env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}

def _as_decimal(x: str | float | None, default: float) -> float:
    """Accept percent or decimal (e.g., '4.25' => 0.0425, '0.0425' => 0.0425)."""
    try:
        if x is None:
            return default
        v = float(x)
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return default

# -----------------------------
# DB path resolution
# -----------------------------
def _resolve_db_path() -> str:
    env_db_path = os.getenv("DB_PATH")
    if env_db_path:
        p = Path(os.path.expandvars(os.path.expanduser(env_db_path)))
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)
    db_dir = Path(os.path.expandvars(os.path.expanduser(os.getenv("DB_DIR", "db"))))
    db_dir.mkdir(parents=True, exist_ok=True)
    return str(db_dir / os.getenv("DB_FILE", "moneyzz.sqlite"))

DB_PATH = _resolve_db_path()

# -----------------------------
# Timezone (project default)
# -----------------------------
def _resolve_tz(default_tz: str = "Europe/Athens") -> ZoneInfo:
    tz_name = os.getenv("TIMEZONE", default_tz)
    try:
        return ZoneInfo(tz_name)
    except Exception:
        # fallback if invalid timezone set
        return ZoneInfo(default_tz)

TIMEZONE = _resolve_tz()

# -----------------------------
# Core knobs
# -----------------------------
RISK_FREE_RATE = _as_decimal(os.getenv("RISK_FREE_RATE", "4.25"), 0.0425)
ACCOUNT_SIZE   = float(os.getenv("ACCOUNT_SIZE", "10000"))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.02"))

# Optional free API key
FREE_API_KEY   = os.getenv("FREE_API_KEY", "demo")

__all__ = [
    "DB_PATH", "TIMEZONE",
    "RISK_FREE_RATE", "ACCOUNT_SIZE", "RISK_PER_TRADE",
    "FREE_API_KEY",
    "env_bool",
]
