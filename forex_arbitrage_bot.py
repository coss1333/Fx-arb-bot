import os
import math
import asyncio
import aiohttp
from typing import Dict, List, Tuple, Optional, Set
from dotenv import load_dotenv
from datetime import datetime, timezone

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "60"))
MIN_PROFIT_PCT = float(os.getenv("MIN_PROFIT_PCT", "0.10"))           # e.g., 0.10 = 0.10%
FEE_PCT_PER_HOP = float(os.getenv("FEE_PCT_PER_HOP", "0.03"))         # e.g., 0.03 = 0.03%
MAX_CYCLES_PER_SCAN = int(os.getenv("MAX_CYCLES_PER_SCAN", "10"))

INITIAL_BASE = os.getenv("INITIAL_BASE", "EUR").strip().upper()
INITIAL_AMOUNT = float(os.getenv("INITIAL_AMOUNT", "10000"))

DATA_SOURCE = os.getenv("DATA_SOURCE", "exchangerate_host").strip()
EXCHANGERATE_HOST_URL = os.getenv("EXCHANGERATE_HOST_URL", "https://api.exchangerate.host/latest?base=USD").strip()

INC = os.getenv("CURRENCIES_INCLUDE", "ALL").strip()
EXC = os.getenv("CURRENCIES_EXCLUDE", "").strip()

if INC.upper() != "ALL":
    CURRENCIES_INCLUDE = [c.strip().upper() for c in INC.split(",") if c.strip()]
else:
    CURRENCIES_INCLUDE = "ALL"
CURRENCIES_EXCLUDE: Set[str] = set([c.strip().upper() for c in EXC.split(",") if c.strip()])

assert TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, "Please set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env"

# --------------------- Utilities ---------------------

def now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

async def send_telegram(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, timeout=30) as resp:
            if resp.status != 200:
                body = await resp.text()
                print(f"Telegram error {resp.status}: {body}")

# --------------------- Rates fetchers ---------------------

async def fetch_exchangerate_host() -> Dict[str, float]:
    """
    Returns dict: currency -> rate for USD->currency (USD base).
    Example: {'EUR': 0.94, 'JPY': 155.2, ...}
    """
    async with aiohttp.ClientSession() as session:
        async with session.get(EXCHANGERATE_HOST_URL, timeout=30) as resp:
            resp.raise_for_status()
            data = await resp.json()
            rates = data.get("rates", {})
            # Normalize keys to upper
            rates = {k.upper(): float(v) for k, v in rates.items() if isinstance(v, (int, float))}
            rates["USD"] = 1.0  # ensure base present
            return rates

async def fetch_rates() -> Dict[str, float]:
    if DATA_SOURCE == "exchangerate_host":
        return await fetch_exchangerate_host()
    else:
        raise RuntimeError(f"Unsupported DATA_SOURCE={DATA_SOURCE}")

# --------------------- Graph & arbitrage ---------------------

def build_cross_rates(usd_rates: Dict[str, float]) -> Dict[Tuple[str, str], float]:
    """
    Given USD->X rates, compute A->B rate = rate(USD->B)/rate(USD->A).
    Returns dict of (A,B) -> rate
    """
    currencies = list(usd_rates.keys())
    cross = {}
    for a in currencies:
        ra = usd_rates.get(a)
        if ra is None or ra <= 0:
            continue
        for b in currencies:
            if a == b:
                continue
            rb = usd_rates.get(b)
            if rb is None or rb <= 0:
                continue
            cross[(a, b)] = rb / ra
    return cross

def filter_currencies(usd_rates: Dict[str, float]) -> List[str]:
    all_ccy = sorted(usd_rates.keys())
    if CURRENCIES_INCLUDE == "ALL":
        chosen = [c for c in all_ccy if c not in CURRENCIES_EXCLUDE]
    else:
        chosen = [c for c in CURRENCIES_INCLUDE if c in usd_rates and c not in CURRENCIES_EXCLUDE]
    # Ensure at least 3 to form a triangle
    return [c for c in chosen if c.isalpha() and len(c) == 3]

def bellman_ford_negative_cycles(currencies: List[str], edges: Dict[Tuple[str, str], float], fee_pct: float):
    """
    edges: (u,v) -> rate
    We use weights w(u->v) = -log(rate * (1 - fee_pct/100))
    Returns list of cycles as list[str] with start==end (closed path).
    """
    n = len(currencies)
    idx = {c: i for i, c in enumerate(currencies)}
    w = {}
    fee = max(0.0, fee_pct) / 100.0
    for (u, v), r in edges.items():
        if u in idx and v in idx and r > 0:
            eff = r * (1.0 - fee)
            if eff <= 0:
                continue
            w[(u, v)] = -math.log(eff)

    cycles = []
    seen_cycle_signatures = set()

    for src in currencies:
        dist = [float('inf')] * n
        parent = [-1] * n
        dist[idx[src]] = 0.0

        # Relax edges n-1 times
        for _ in range(n - 1):
            updated = False
            for (u, v), weight in w.items():
                ui = idx[u]; vi = idx[v]
                if dist[ui] + weight < dist[vi]:
                    dist[vi] = dist[ui] + weight
                    parent[vi] = ui
                    updated = True
            if not updated:
                break

        # Check for negative cycles
        cycle_node = None
        for (u, v), weight in w.items():
            ui = idx[u]; vi = idx[v]
            if dist[ui] + weight < dist[vi]:
                parent[vi] = ui
                cycle_node = vi
                break

        if cycle_node is not None:
            # Find a node guaranteed to be in the cycle
            for _ in range(n):
                cycle_node = parent[cycle_node]

            # Reconstruct cycle
            cycle = []
            cur = cycle_node
            while True:
                cycle.append(cur)
                cur = parent[cur]
                if cur == cycle_node or cur == -1:
                    break
            if cur == -1:
                continue  # failed reconstruction

            # order nodes and map back to codes
            cycle_nodes = list(reversed(cycle))
            cycle_ccy = [currencies[i] for i in cycle_nodes]
            # normalize rotation (lexicographically smallest start) to dedupe
            if cycle_ccy:
                best = None
                for k in range(len(cycle_ccy)):
                    rotated = cycle_ccy[k:] + cycle_ccy[:k]
                    if (best is None) or (rotated < best):
                        best = rotated
                cycle_ccy = best + [best[0]]

            sig = "->".join(cycle_ccy)
            if sig not in seen_cycle_signatures:
                seen_cycle_signatures.add(sig)
                cycles.append(cycle_ccy)

    return cycles

def cycle_profit_pct(cycle: List[str], edges: Dict[Tuple[str, str], float], fee_pct: float) -> float:
    fee = max(0.0, fee_pct) / 100.0
    total = 1.0
    for i in range(len(cycle) - 1):
        a, b = cycle[i], cycle[i+1]
        r = edges.get((a, b))
        if not r or r <= 0:
            return -999.0
        total *= r * (1.0 - fee)
    # profit in percent relative to 1.0
    return (total - 1.0) * 100.0

def simulate_pnl(cycle: List[str], edges: Dict[Tuple[str, str], float], fee_pct: float, base: str, amount: float) -> Optional[Tuple[float, List[Tuple[str,str,float,float,float]]]]:
    """
    Simulate starting with `amount` of `base`. If cycle starts not at `base`, we rotate it.
    Returns (final_amount, hops) where hops is list of tuples (from, to, rate, eff_rate, amount_after).
    """
    if len(cycle) < 2 or cycle[0] != cycle[-1]:
        return None
    if base not in cycle:
        # rotate to existing start; we'll still compute PnL but it's in cycle[0]
        start_idx = 0
    else:
        start_idx = cycle.index(base)
    rot = cycle[start_idx:] + cycle[1:start_idx+1]
    amt = amount
    fee = max(0.0, fee_pct) / 100.0
    hops = []
    for i in range(len(rot) - 1):
        a, b = rot[i], rot[i+1]
        r = edges.get((a, b))
        if not r or r <= 0:
            return None
        eff = r * (1.0 - fee)
        amt = amt * eff
        hops.append((a, b, r, eff, amt))
    return amt, hops

# --------------------- Main loop ---------------------

async def scan_once():
    try:
        usd_rates = await fetch_rates()
    except Exception as e:
        await send_telegram(f"⚠️ FX BOT: error fetching rates: {e}")
        return

    cur_list = filter_currencies(usd_rates)
    if len(cur_list) < 3:
        await send_telegram("⚠️ FX BOT: not enough currencies after filtering.")
        return

    cross = build_cross_rates(usd_rates)
    cycles = bellman_ford_negative_cycles(cur_list, cross, FEE_PCT_PER_HOP)

    # Rank cycles by profit
    scored = []
    for cyc in cycles:
        p = cycle_profit_pct(cyc, cross, FEE_PCT_PER_HOP)
        if p > MIN_PROFIT_PCT:
            scored.append((p, cyc))
    scored.sort(reverse=True, key=lambda x: x[0])

    alerts = 0
    for p, cyc in scored[:MAX_CYCLES_PER_SCAN]:
        sim = simulate_pnl(cyc, cross, FEE_PCT_PER_HOP, INITIAL_BASE, INITIAL_AMOUNT)
        if not sim:
            continue
        final_amt, hops = sim
        pnl = final_amt - INITIAL_AMOUNT
        lines = []
        lines.append(f"🔁 <b>FX Arbitrage Cycle</b>  ({now_ts()})")
        lines.append(f"Cycle: <code>{' → '.join(cyc)}</code>")
        lines.append(f"Net profit: <b>{p:.3f}%</b>  | Example: {INITIAL_AMOUNT:.2f} {INITIAL_BASE} → {final_amt:.2f} ({pnl:+.2f} {INITIAL_BASE})")
        lines.append("Hops:")
        for (a,b,r,eff,amt_after) in hops:
            lines.append(f"• {a} → {b}  rate={r:.6f}, eff={eff:.6f}, after={amt_after:.4f} {b}")
        msg = "\n".join(lines)
        await send_telegram(msg)
        alerts += 1

    if alerts == 0:
        print(f"[{now_ts()}] No cycles above threshold ({MIN_PROFIT_PCT:.3f}%).")

async def main():
    await send_telegram("✅ FX BOT started. Scanning for triangular/multi-currency arbitrage...")
    while True:
        await scan_once()
        await asyncio.sleep(POLL_INTERVAL_SEC)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped.")
