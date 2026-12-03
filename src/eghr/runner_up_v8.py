"""Explicit experimental no-reset policy for the current 40-entry-disabled engine.

The canonical profile now retains actual runner-up scores without resetting ties.
This explicit installer restores the same corrected policy without editing source files.
"""
from __future__ import annotations
import ast, hashlib
from pathlib import Path
from eghr.legacy import normalization_monolith as legacy

SOURCE_SHA256 = "84d5432c3385de5ae58561154fa285d7691e36aa6ed92f5c0f1178bd11c71a4a"

def install_no_reset():
    source=Path(legacy.__file__)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise RuntimeError("The experiment requires the exact verified rule-free source")
    parsed=ast.parse(source.read_text(encoding="utf-8"))
    functions=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=="sequence_aligner"]
    if len(functions)!=1:
        raise RuntimeError("Expected one sequence_aligner definition")
    # Restore the uninstrumented original function, then use its explicit guard.
    tree=ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[]))
    exec(compile(tree,str(source)+"::<explicit-no-reset>","exec"),legacy.__dict__)
    legacy._USE_V8_RUNNER_UP_NO_RESET=True
    return dict(policy="v8_no_reset",original_source_sha256=SOURCE_SHA256,
        executable_ast_sha256=hashlib.sha256(ast.unparse(tree).encode()).hexdigest(),
        change="Disable only the runner-up reset using its explicit process-local guard.")
