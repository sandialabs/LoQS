#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3.1                                                                         #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

"""Rewrite direct `ProgramResults(...)` calls to `HistoryResults(...)`,
and flag the same file's other `ProgramResults` uses for review.

Before 1.4 `ProgramResults` was the class `run()` returned; since 1.4 it
is the abstract umbrella over `HistoryResults` and `OutputResults`, and
building it directly is deprecated. A call can only be old code, so it is
rewritten (see [](api:rewrite_programresults_construction)). Any other use
(`isinstance`, a hint, a base class) is valid in 1.4 and means the
umbrella there, while source carries no version, so [](api:RENAMES) has no
entry for it and it is never rewritten. In a file that held a call, though,
such a use most likely meant the full-history class, so it is flagged for
review there, and only there; 1.4 code with no call is never flagged.
"""

from __future__ import annotations

import libcst as cst
from libcst.codemod import CodemodContext
from libcst.codemod.visitors import AddImportsVisitor, RemoveImportsVisitor
from libcst.metadata import (
    MetadataWrapper,
    PositionProvider,
    QualifiedNameProvider,
)

from loqs.tools.migrate.report import (
    ManualReviewItem,
    MigrationResult,
    RewriteItem,
    remap_manual_review,
    remap_rewrites,
)

_NEW_NAME = "HistoryResults"

# Each qualified name the umbrella resolves to, mapped to the module that
# holds `HistoryResults` through the same path.
_OLD_TO_NEW_MODULE = {
    "loqs.core.ProgramResults": "loqs.core",
    "loqs.core.programresults.ProgramResults": "loqs.core.historyresults",
}

_FLAG_MESSAGE = (
    "Since 1.4, ProgramResults also covers OutputResults; narrow this use "
    "to HistoryResults if the code reads histories."
)


class _ProgramResultsRewriter(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (PositionProvider, QualifiedNameProvider)

    def __init__(self, context: CodemodContext) -> None:
        self.context = context
        self.rewrites: list[RewriteItem] = []
        self.use_lines: set[int] = set()
        self._excluded: set[int] = set()

    def _umbrella(self, node: cst.CSTNode) -> str | None:
        for qn in self.get_metadata(QualifiedNameProvider, node, set()):
            if qn.name in _OLD_TO_NEW_MODULE:
                return qn.name
        return None

    def _exclude(self, node: cst.CSTNode) -> None:
        self._excluded.add(id(node))
        if isinstance(node, cst.Attribute):
            self._excluded.add(id(node.attr))

    def _line(self, node: cst.CSTNode) -> int:
        return self.get_metadata(PositionProvider, node).start.line

    def visit_Import(self, node: cst.Import) -> bool:
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        return False

    def visit_Call(self, node: cst.Call) -> None:
        if self._umbrella(node.func):
            self._exclude(node.func)

    def visit_Attribute(self, node: cst.Attribute) -> None:
        if node.attr.value == "read" and self._umbrella(node.value):
            self._exclude(node.value)
        elif id(node) not in self._excluded and self._umbrella(node):
            self.use_lines.add(self._line(node))

    def visit_Name(self, node: cst.Name) -> None:
        if id(node) not in self._excluded and self._umbrella(node):
            self.use_lines.add(self._line(node))

    def leave_Call(
        self, original_node: cst.Call, updated_node: cst.Call
    ) -> cst.BaseExpression:
        qualified = self._umbrella(original_node.func)
        if qualified is None:
            return updated_node
        func = updated_node.func
        new_module = _OLD_TO_NEW_MODULE[qualified]
        if isinstance(func, cst.Name):
            AddImportsVisitor.add_needed_import(
                self.context, new_module, _NEW_NAME
            )
            RemoveImportsVisitor.remove_unused_import(
                self.context,
                qualified.rsplit(".", 1)[0],
                "ProgramResults",
                None if func.value == "ProgramResults" else func.value,
            )
            new_func: cst.BaseExpression = cst.Name(_NEW_NAME)
        elif isinstance(func, cst.Attribute):
            if qualified == "loqs.core.ProgramResults":
                new_func = func.with_changes(attr=cst.Name(_NEW_NAME))
            else:
                AddImportsVisitor.add_needed_import(self.context, new_module)
                new_func = cst.parse_expression(f"{new_module}.{_NEW_NAME}")
        else:
            return updated_node
        self.rewrites.append(
            RewriteItem(
                line=self._line(original_node),
                message=f"ProgramResults(...) -> {_NEW_NAME}(...)",
            )
        )
        return updated_node.with_changes(func=new_func)


def rewrite_programresults_construction(source: str) -> MigrationResult:
    """Rewrite every direct `ProgramResults(...)` call in `source` to the
    same call on `HistoryResults`, adding the import it needs, and flag
    each other line using `ProgramResults` for review when at least one
    call was rewritten (see the module docstring). `isinstance` checks,
    hints, base classes, `ProgramResults.read` and the import itself (while
    anything still uses it) are left as they are.

    Parameters
    ----------
    source:
        The full text of a `.py` file (or an extracted code cell).
    """
    if "ProgramResults" not in source:
        return MigrationResult(
            source=source, changed=False, manual_review=[], rewrites=[]
        )

    context = CodemodContext()
    module = cst.parse_module(source)
    wrapper = MetadataWrapper(module)
    transformer = _ProgramResultsRewriter(context)
    new_module = wrapper.visit(transformer)
    if not transformer.rewrites:
        return MigrationResult(
            source=source, changed=False, manual_review=[], rewrites=[]
        )
    new_module = AddImportsVisitor(context).transform_module(new_module)
    new_module = RemoveImportsVisitor(context).transform_module(new_module)
    new_source = new_module.code

    flags = [
        ManualReviewItem(line=line, message=_FLAG_MESSAGE, api_version="1.4")
        for line in sorted(transformer.use_lines)
    ]
    return MigrationResult(
        source=new_source,
        changed=new_source != source,
        manual_review=remap_manual_review(source, new_source, flags),
        rewrites=remap_rewrites(source, new_source, transformer.rewrites),
    )
