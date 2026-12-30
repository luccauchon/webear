"""wbmoomoo — helpers de trading de credit spreads SPX via moomoo OpenD.

Nommé `wbmoomoo` pour ne pas masquer le SDK `moomoo` installé. Les helpers sont
exposés à la racine du package:
    from wbmoomoo import sell_credit_spread, get_credit_spread_price
    from wbmoomoo.spread_trading import cancel_order

Le SDK reste importable normalement: `from moomoo import OpenQuoteContext`.
"""

from .spread_trading import (
    cancel_order,
    get_credit_spread_price,
    list_open_orders,
    sell_credit_spread,
)

__all__ = [
    "get_credit_spread_price",
    "sell_credit_spread",
    "cancel_order",
    "list_open_orders",
]
