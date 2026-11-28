"""The run context: cache, network policy, parallelism and logging.

Every analyzer takes a ``RunContext``. It is the single place that decides whether the
process is allowed to touch the network, which keeps the leakage surface auditable: an
analyzer that cannot reach ``ctx.allow_network`` cannot phone home.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .cache import Cache


class OfflineError(RuntimeError):
    """Raised when a module needs the network and ``--offline`` was given."""


def default_workers() -> int:
    """Leave one core free so an interactive machine stays usable."""
    n = os.cpu_count() or 4
    return max(1, min(n - 1, 32))


def _stderr_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@dataclass
class RunContext:
    out_dir: Path
    cache: Cache
    offline: bool = False
    workers: int = field(default_factory=default_workers)
    log: Callable[[str], None] = _stderr_log
    #: Wall-clock seconds any single network fetch may take before giving up.
    timeout_s: float = 300.0
    #: Set by the CLI so analyzers can report what the user asked to skip.
    only: frozenset[str] = frozenset()
    skip: frozenset[str] = frozenset()
    #: Permission for multi-gigabyte downloads — one UTC day of ADS-B history is about 4 GB
    #: streamed. A tool should not start that on its own because an analyzer felt like it, so
    #: the Doppler module declines and explains unless the user opts in explicitly.
    allow_bulk: bool = False
    started: float = field(default_factory=time.time)

    @classmethod
    def create(
        cls,
        out_dir: str | Path,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        workers: int | None = None,
        log: Callable[[str], None] | None = None,
        only: list[str] | None = None,
        skip: list[str] | None = None,
        allow_bulk: bool = False,
    ) -> RunContext:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        return cls(
            out_dir=out,
            cache=Cache(cache_dir),
            offline=offline,
            workers=workers or default_workers(),
            log=log or _stderr_log,
            only=frozenset(only or ()),
            skip=frozenset(skip or ()),
            allow_bulk=allow_bulk,
        )

    # --------------------------------------------------------------- network policy

    def allow_network(self, what: str, discloses: str) -> None:
        """Gate every outbound request.

        ``what`` names the service, ``discloses`` states in plain words what the request
        tells that service. Both are logged, so a run's full disclosure history is in its
        log — this is the only way out to the network in the codebase.
        """
        if self.offline:
            raise OfflineError(f"{what} needs the network, and --offline was given")
        self.log(f"  net  {what}: discloses {discloses}")

    def wants(self, analyzer: str) -> bool:
        if analyzer in self.skip:
            return False
        return not self.only or analyzer in self.only

    def artifact(self, *parts: str) -> Path:
        p = self.out_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def elapsed(self) -> float:
        return time.time() - self.started
