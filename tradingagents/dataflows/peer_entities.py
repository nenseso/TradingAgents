"""Business peers, named independently of whether a public listing exists."""

MEMORY_PEERS = ["Samsung Electronics", "SK hynix", "CXMT", "SanDisk", "WDC"]
DEFAULT_PEERS = {
    "MU": MEMORY_PEERS,
    "SNDK": ["Micron", "Samsung Electronics", "SK hynix", "CXMT", "WDC"],
    "WDC": ["Seagate", "SanDisk", "Micron", "Samsung Electronics", "SK hynix"],
    "NVDA": ["AMD", "Intel", "Broadcom", "Google", "Microsoft"],
    "AVGO": ["Marvell", "NVIDIA", "AMD", "Google", "Microsoft"],
}
# A name need not have a US cashtag. Only real public listings go to ticker-only APIs.
PEER_TICKERS = {
    "Samsung Electronics": "005930.KS",
    "SK hynix": "000660.KS",
    "SanDisk": "SNDK",
    "WDC": "WDC",
    "Seagate": "STX",
    "Micron": "MU",
    "Marvell": "MRVL",
    "NVIDIA": "NVDA",
    "AMD": "AMD",
    "Intel": "INTC",
    "Broadcom": "AVGO",
    "Google": "GOOGL",
    "Microsoft": "MSFT",
}


def peers_for(ticker: str, config: dict) -> list[str]:
    return (config.get("related_entities") or {}).get(
        ticker.upper(), DEFAULT_PEERS.get(ticker.upper(), [])
    )
