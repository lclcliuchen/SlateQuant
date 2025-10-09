"""Check registered module paths without constructing a decoder."""

from .model import _SOURCE_TYPES


def _module_graph(records, projections):
    """Return all paths for each module and verify repeated registrations."""
    if not isinstance(records, list) or not records:
        raise ValueError("Invalid registered module topology")
    modules = {}
    owners = {}
    types = {}
    for entry in records:
        if not isinstance(entry, dict) or set(entry) != {"paths", "type"}:
            raise ValueError("Invalid registered module topology record")
        paths, kind = entry["paths"], entry["type"]
        if (
            not isinstance(paths, list)
            or not paths
            or not isinstance(kind, str)
            or not kind
            or not all(isinstance(path, str) for path in paths)
            or paths != sorted(paths)
        ):
            raise ValueError("Invalid registered module topology paths or type")
        primary = paths[0]
        for path in paths:
            if path in owners or (
                path and (path.startswith(".") or path.endswith(".") or ".." in path)
            ):
                raise ValueError(
                    "Duplicate or malformed registered module topology path"
                )
            owners[path] = primary
        modules[primary] = paths
        types[primary] = kind
    if modules.get("") != [""] or list(modules) != sorted(modules):
        raise ValueError("Invalid registered module topology root or order")
    for name in projections:
        if name not in modules or types[name] not in _SOURCE_TYPES.values():
            raise ValueError(
                "Incompatible registered module topology for packed projection"
            )
    # All paths to a shared parent must expose the same child module under
    # the same name. Count actual edges without expanding a Cartesian product.
    children = {}
    for path, child in owners.items():
        if not path:
            continue
        parent, _, leaf = path.rpartition(".")
        if parent not in owners or owners[parent] in projections:
            raise ValueError("Invalid parent in registered module topology")
        key = (owners[parent], leaf)
        previous, count = children.get(key, (child, 0))
        if previous != child:
            raise ValueError("Conflicting child in registered module topology")
        children[key] = (child, count + 1)
    if any(count != len(modules[owner]) for (owner, _), (_, count) in children.items()):
        raise ValueError("Incomplete shared paths in registered module topology")
    return owners, modules
