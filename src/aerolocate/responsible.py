"""The responsible-use notice, shown on every run.

Deliberately not suppressible. There is no flag to turn this off, and adding one would
defeat its purpose: the notice is the one part of the tool that addresses the person
operating it rather than the media.
"""

from __future__ import annotations

NOTICE = """\
AeroLocate infers where and when media was recorded from physical signals left in it.

  Use it on your own media, on consenting subjects, on public verification
  challenges, or in authorised journalism, forensics and research.

  Do not use it to locate people who have not chosen to share where they are.

A result is an inference, not a fact. Read the verdict and its p-value before believing
a location: every search returns a winner, including a search over a region that cannot
contain the answer."""

SHORT = (
    "Responsible use: your own media, consenting subjects, public challenges or authorised "
    "work only. A result is an inference, not a fact."
)


def banner(width: int = 78) -> str:
    """The notice, boxed for a terminal.

    Long lines are wrapped rather than allowed to overflow: an unwrapped line pushes the
    right-hand border out and the box stops looking like a box, which is a small thing that
    makes the most important text on screen look broken.
    """
    import textwrap

    inner = width - 4
    rule = "─" * (width - 2)
    out = [f"┌{rule}┐"]
    for raw in NOTICE.splitlines():
        if not raw.strip():
            out.append(f"│ {'':<{inner}} │")
            continue
        indent = " " * (len(raw) - len(raw.lstrip()))
        for part in textwrap.wrap(raw.strip(), inner - len(indent)) or [""]:
            out.append(f"│ {indent + part:<{inner}} │")
    out.append(f"└{rule}┘")
    return "\n".join(out)
