"""Stub for ``tree_sitter_languages``.

The BFCL leaderboard builds its Java/JavaScript parsers at import time.  We only
exercise the Python prompting path, so ``get_parser`` returns a sentinel whose
``parse`` refuses to run.  Import succeeds; any Java/JS parsing would raise
loudly instead of silently returning a wrong tree.
"""


class _UnavailableParser:
    language = "unsupported"

    def parse(self, *_args, **_kwargs):
        raise RuntimeError("tree_sitter_languages is stubbed out; only the Python "
                           "call path is supported on this cluster")


def get_parser(*_args, **_kwargs):
    return _UnavailableParser()
