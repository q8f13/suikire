"""Natural sort for manga page ordering."""

from pathlib import Path

from natsort import natsorted, ns


def natural_sort(paths: list[Path]) -> list[Path]:
    """Sort paths by filename using natural sort (page_2 before page_10).

    Args:
        paths: Unsorted list of image paths.

    Returns:
        Sorted list of paths by basename.
    """
    return natsorted(paths, key=lambda p: p.name, alg=ns.IGNORECASE)
