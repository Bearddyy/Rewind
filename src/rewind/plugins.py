"""Loading tools from outside the package.

Tools register themselves when their module is imported, so loading a plugin
is just importing it. Sources, in order:

* the ``rewind.tools`` entry-point group (pip-installed tool packages);
* ``*.py`` files in ``~/.config/rewind/tools/``;
* ``*.py`` files in ``.rewind/tools/`` under the working directory.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
import sys
from importlib.metadata import entry_points
from pathlib import Path


def plugin_dirs(cwd: Path) -> list[Path]:
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return [config / "rewind" / "tools", cwd / ".rewind" / "tools"]


def reload_tools(cwd: Path) -> list[str]:
    """Reload built-in and external tools after the web UI requests a restart."""
    import rewind.tools as package

    for module in pkgutil.iter_modules(package.__path__):
        if module.name in {"base", "_kernel"}:
            continue
        fullname = f"{package.__name__}.{module.name}"
        if fullname in sys.modules:
            importlib.reload(sys.modules[fullname])
        else:
            importlib.import_module(fullname)
    return load_plugins(cwd)


def load_plugins(cwd: Path) -> list[str]:
    """Import all plugins; returns what was loaded (for display)."""
    loaded: list[str] = []
    for ep in entry_points(group="rewind.tools"):
        ep.load()
        loaded.append(f"entry point {ep.name}")
    for directory in plugin_dirs(cwd):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.py")):
            name = f"rewind_plugin_{abs(hash(path.resolve()))}_{path.stem}"
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded.append(str(path))
    return loaded
