"""Clients for every external data source AeroLocate touches.

Every outbound network call in the project lives in this package, and every one of them goes
through ``RunContext.allow_network`` first, which logs what the request discloses and raises
under ``--offline``. That is deliberate: it makes the leakage surface (DESIGN.md §7)
auditable by reading one directory rather than the whole codebase.
"""
