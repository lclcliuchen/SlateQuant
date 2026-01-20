"""Check local decoder destinations before scoring or calibration."""

from pathlib import Path


def _new_destination(output, *inputs):
    if output is None:
        return None
    target = Path(output)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {target}")
    if not target.parent.is_dir():
        raise ValueError("Checkpoint destination needs an existing parent directory")
    # Resolve intermediate links and compare directory identities. Path spelling
    # is insufficient on case-insensitive file systems.
    parent = target.parent.resolve(strict=True)
    directories = set()
    for ancestor in (parent, *parent.parents):
        info = ancestor.stat()
        directories.add((info.st_dev, info.st_ino))
    for source in inputs:
        if source is None:
            continue
        folder = Path(source)
        if folder.is_dir():
            info = folder.stat()
            if (info.st_dev, info.st_ino) in directories:
                raise ValueError("Checkpoint output must be outside input directories")
    return target
