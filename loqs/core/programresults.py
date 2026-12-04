#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3.1                                                                         #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

"""The deprecated name `ProgramResults`, now an alias of `HistoryResults`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loqs.core.historyresults import (  # noqa: F401
        HistoryResults as ProgramResults,
    )


def _deprecated_program_results() -> Any:
    """Warn that `ProgramResults` is deprecated and return `HistoryResults`."""
    from loqs.core.historyresults import HistoryResults

    warnings.warn(
        "ProgramResults is a deprecated alias of HistoryResults and will be "
        "removed in a later release; use HistoryResults instead (loqs-migrate "
        "rewrites it).",
        DeprecationWarning,
        stacklevel=3,
    )
    return HistoryResults


def __getattr__(name: str) -> Any:
    if name == "ProgramResults":
        return _deprecated_program_results()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
