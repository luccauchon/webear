"""wbmoomoo — helpers options via moomoo OpenD (credit spreads + gamma exposure).

Nommé `wbmoomoo` pour ne pas masquer le SDK `moomoo` installé. Les helpers sont
exposés à la racine du package:
    from wbmoomoo import sell_credit_spread, get_credit_spread_price
    from wbmoomoo import get_gamma_exposure
    from wbmoomoo.spread_trading import cancel_order

Le SDK reste importable normalement: `from moomoo import OpenQuoteContext`.
"""

from .spread_trading import (
    cancel_order,
    get_credit_spread_price,
    list_open_orders,
    sell_credit_spread,
)
from .gex import get_gamma_exposure

__all__ = [
    "get_credit_spread_price",
    "sell_credit_spread",
    "cancel_order",
    "list_open_orders",
    "get_gamma_exposure",
]
