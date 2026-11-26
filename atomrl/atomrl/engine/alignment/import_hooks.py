# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run a callback when the import system executes a named module."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Callable
from types import ModuleType


def after_import(fullname: str, callback: Callable[[ModuleType], None]) -> None:
    """Call ``callback(module)`` once ``fullname`` has executed.

    If the module is already imported, the callback runs now. Otherwise a
    meta-path finder wraps the module's loader, so the callback runs right after
    the module body executes.

    Args:
        fullname: Dotted module name to watch.
        callback: Receives the executed module object.
    """
    module = sys.modules.get(fullname)
    if module is not None:
        callback(module)
        return
    sys.meta_path.insert(0, _AfterImportFinder(fullname, callback))


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Finder that delegates to PathFinder and wraps the loader's exec_module."""

    def __init__(self, fullname: str, callback: Callable[[ModuleType], None]) -> None:
        self._fullname = fullname
        self._callback = callback

    def find_spec(self, fullname, path, target=None):
        if fullname != self._fullname:
            return None
        # Step aside while asking PathFinder, or this finder recurses into itself.
        sys.meta_path.remove(self)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module
        callback = self._callback

        def exec_module(module: ModuleType) -> None:
            orig_exec(module)
            callback(module)

        loader.exec_module = exec_module
        return spec
