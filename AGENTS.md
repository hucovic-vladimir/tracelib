# AGENTS.md (tracelib)

This repo is one part of the thesis workspace at `~/school/dip`. Read `../AGENTS.md` first;
it describes the full layout, build steps, and conventions.

Repo-specific rules:
- Only library code (trace parsing, CCT/call-graph structures, builders, serialization, python bindings)
  and the TED algorithms/cost models belong here. Test drivers go to `../test-project`, scripts to
  `../experiments`, models to `../models`, data to `../data`.
- `external/tokenizers-cpp` is a gitignored, patched upstream clone; recreate with
  `external/setup-tokenizers-cpp.sh`. Change the patch file if you change that code.
