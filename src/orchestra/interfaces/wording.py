"""How amounts are written for a person: counts, tokens, durations. Shared by the interfaces
that show them (cli.py, pages.py), so "1.2M" and "11h 32m" read the same everywhere."""


def count(n: int, noun: str) -> str:
    """1 -> "1 call", 4163 -> "4,163 calls"."""
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def tokens(n: int) -> str:
    """1234567 -> 1.2M, 45678 -> 46K, 999 -> 999."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1000:.0f}K"
    return f"{n:,}"


def duration(seconds: float) -> str:
    """41520 -> 11h 32m, 250 -> 4m 10s, 9.8 -> 9.8s."""
    if seconds >= 3600:
        return f"{int(seconds // 3600)}h {int(seconds % 3600 // 60)}m"
    if seconds >= 60:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{seconds:.1f}s"
