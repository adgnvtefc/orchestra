"""How amounts are written for a person: counts, tokens, durations. Shared by the interfaces
that show them (cli.py, pages.py), so "1.2M" and "11h 32m" read the same everywhere."""


MILLION, TEN_THOUSAND, THOUSAND = 1_000_000, 10_000, 1000
HOUR, MINUTE = 3600, 60  # in seconds


def count(n: int, noun: str) -> str:
    """1 -> "1 call", 4163 -> "4,163 calls"."""
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def tokens(n: int) -> str:
    """1234567 -> 1.2M, 45678 -> 46K, 999 -> 999."""
    if n >= MILLION:
        return f"{n / MILLION:.1f}M"
    if n >= TEN_THOUSAND:
        return f"{n / THOUSAND:.0f}K"
    return f"{n:,}"


def duration(seconds: float) -> str:
    """41520 -> 11h 32m, 250 -> 4m 10s, 9.8 -> 9.8s."""
    if seconds >= HOUR:
        return f"{int(seconds // HOUR)}h {int(seconds % HOUR // MINUTE)}m"
    if seconds >= MINUTE:
        return f"{int(seconds // MINUTE)}m {int(seconds % MINUTE)}s"
    return f"{seconds:.1f}s"
