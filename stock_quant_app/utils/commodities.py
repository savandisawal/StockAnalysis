"""Supported global commodity futures and their Yahoo Finance symbols."""

GLOBAL_COMMODITIES = {
    "GLOBAL_GOLD": {
        "name": "Gold",
        "contract": "COMEX continuous futures",
        "yahoo_symbol": "GC=F",
        "quote_unit": "USD / troy ounce",
    },
    "GLOBAL_SILVER": {
        "name": "Silver",
        "contract": "COMEX continuous futures",
        "yahoo_symbol": "SI=F",
        "quote_unit": "USD / troy ounce",
    },
    "GLOBAL_WTI_CRUDE": {
        "name": "WTI Crude Oil",
        "contract": "NYMEX continuous futures",
        "yahoo_symbol": "CL=F",
        "quote_unit": "USD / barrel",
    },
    "GLOBAL_BRENT_CRUDE": {
        "name": "Brent Crude Oil",
        "contract": "ICE continuous futures",
        "yahoo_symbol": "BZ=F",
        "quote_unit": "USD / barrel",
    },
    "GLOBAL_NATURAL_GAS": {
        "name": "Natural Gas",
        "contract": "NYMEX continuous futures",
        "yahoo_symbol": "NG=F",
        "quote_unit": "USD / MMBtu",
    },
    "GLOBAL_COPPER": {
        "name": "Copper",
        "contract": "COMEX continuous futures",
        "yahoo_symbol": "HG=F",
        "quote_unit": "USD / pound",
    },
}


def get_commodity(instrument: str) -> dict | None:
    """Return metadata for a supported commodity instrument ID."""
    return GLOBAL_COMMODITIES.get(instrument.strip().upper())


def get_commodity_name(instrument: str) -> str:
    """Return a display name for a supported commodity or its original ID."""
    commodity = get_commodity(instrument)
    return commodity["name"] if commodity else instrument.strip().upper()


def get_global_commodities() -> list[str]:
    """Return supported global commodity instrument IDs."""
    return list(GLOBAL_COMMODITIES)
