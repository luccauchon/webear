"""Paramètres du téléchargeur (aucune dépendance IBKR ici)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class IBConfig:
    host: str = "127.0.0.1"
    port: int = 7496          # TWS live 7496 | TWS paper 7497 | Gateway 4001/4002
    client_id: int = 21       # doit être unique par session API
    timeout: float = 60.0     # secondes par requête
    readonly: bool = True     # API en lecture seule : aucune chance d'envoyer un ordre
    account: str = ""         # ex. "U22094866" (évite l'ambiguïté multi-comptes)


@dataclass(frozen=True)
class PaceConfig:
    min_interval: float = 0.6   # >= 0.35 s (IB refuse 6+ requêtes identiques en 2 s)
    max_requests: int = 60      # limite documentée : 60 requêtes / 10 min
    window: float = 600.0
    max_retries: int = 6
    backoff: float = 30.0       # pause de base sur "pacing violation"


# Durée maximale par requête selon la taille de chandelle.
# (alignée sur des journées UTC -> partitionnement disque simple)
CHUNK_BY_BAR: dict[str, str] = {
    "1 min": "1 D",
    "2 mins": "1 D",
    "3 mins": "1 D",
    "5 mins": "1 D",
    "10 mins": "1 D",
    "15 mins": "1 W",
    "30 mins": "1 W",
    "1 hour": "1 W",
    "1 day": "1 Y",
}


@dataclass(frozen=True)
class JobConfig:
    years: float = 1.0
    bar_size: str = "1 min"
    what_to_show: str | None = None      # None -> défaut selon le type de contrat
    use_rth: bool = False                # False = session étendue / overnight futures
    end: datetime | None = None          # None -> maintenant (UTC)
    data_dir: Path = Path("data")
    chunk: str | None = None             # None -> CHUNK_BY_BAR
    force: bool = False                  # re-télécharge même si présent
    refresh_empty: bool = False          # re-tente les journées marquées "vides"
    max_empty_streak: int = 20           # arrêt après N blocs vides consécutifs
    skip_weekends: bool | None = None    # None -> auto (oui pour index/actions)
    roll_days: int = 8                   # roll futures : expiry - N jours (chaîne de contrats datés)