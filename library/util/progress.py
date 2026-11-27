"""Terminal progress shared by NPC's data passes."""
import os
import sys

from tqdm import tqdm


def progress(iterable, description):
    """Show a transient batch bar, with plain logs when stderr is redirected."""
    setting = os.environ.get("NPC_PROGRESS")
    enabled = sys.stderr.isatty() if setting is None else setting == "1"
    return tqdm(iterable, desc=description, unit="batch", dynamic_ncols=True,
                leave=False, disable=not enabled, file=sys.stderr)


def progress_print(*values):
    """Print an existing batch log without overwriting the active bar."""
    tqdm.write(" ".join(map(str, values)), file=sys.stdout)
