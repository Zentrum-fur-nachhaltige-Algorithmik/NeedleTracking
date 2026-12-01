"""Locate the grassmann-gr24 package without installing it.

The library is a separate repository (github.com/Zentrum-fur-nachhaltige-Algorithmik/gr24-pipeline)
and is not pip-installable -- it has no setup.py -- so it has to be found on
disk.  This used to be a single hardcoded `../../grassmann-gr24`, which silently
broke the moment this repository was moved relative to it.  Instead we search,
in order:

  1. $GRASSMANN_GR24, if set -- the explicit override, and the one to use in CI
     or anywhere the layout is not a checkout side by side.
  2. an already-importable `grassmann` (installed, or on PYTHONPATH).
  3. a walk up the directory tree looking for `grassmann-gr24/grassmann`, which
     covers the library being a sibling of this repository, a sibling of its
     parent, or nested under a `gr24/` directory.

If all three fail the error names the search so it can be fixed, rather than
raising a bare ImportError from three frames deeper.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MARKER = os.path.join("grassmann", "__init__.py")


def find_library() -> str | None:
    """Absolute path to a grassmann-gr24 checkout, or None."""
    env = os.environ.get("GRASSMANN_GR24")
    if env and os.path.isfile(os.path.join(env, _MARKER)):
        return os.path.abspath(env)

    if importlib.util.find_spec("grassmann") is not None:
        return None                       # already importable; nothing to add

    base = _HERE
    seen = set()
    while base not in seen:               # walk up to the filesystem root
        seen.add(base)
        for cand in (os.path.join(base, "grassmann-gr24"),
                     os.path.join(base, "gr24", "grassmann-gr24")):
            if os.path.isfile(os.path.join(cand, _MARKER)):
                return os.path.abspath(cand)
        base = os.path.dirname(base)
    return None


REPO_PATH = find_library()
if REPO_PATH and REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

if importlib.util.find_spec("grassmann") is None:
    raise ImportError(
        "Could not find the grassmann-gr24 library.\n"
        "  Searched: $GRASSMANN_GR24, sys.path, and every ancestor of\n"
        f"  {_HERE}\n"
        "  for 'grassmann-gr24/grassmann' or 'gr24/grassmann-gr24/grassmann'.\n"
        "  Clone https://github.com/Zentrum-fur-nachhaltige-Algorithmik/gr24-pipeline\n"
        "  as 'grassmann-gr24' next to this\n"
        "  repository, or set GRASSMANN_GR24 to an existing checkout."
    )

from grassmann import gaussian as GA        # noqa: E402
from grassmann import grassmann as G        # noqa: E402
from grassmann import quaternion as Q       # noqa: E402
from grassmann import jacobian as JAC       # noqa: E402

__all__ = ["GA", "G", "Q", "JAC", "REPO_PATH", "find_library"]
