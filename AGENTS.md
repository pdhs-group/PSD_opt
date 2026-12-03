# AGENTS

## Python Environment

For this entire project, use:

`C:\Users\px2030\miniforge3\envs\Opt-env\python.exe`

## Notes

- Write longer records, plans, notes, or conclusions in `note/long/` only when the user explicitly asks for them.
- After completing each task, append one brief sentence describing the work to `note/short/YYYY-MM-DD.txt`, using the current local date. Keep all tasks from the same day in the same file.

## 脚本原件归档

除非用户明确另有指定，删除、替换或完全重写脚本前，将当前工作区原件保存到仓库根目录的 `tmp/<原文件修改时间UTC>/<原仓库相对路径>`。时间目录使用 `YYYYMMDDTHHMMSS.fffffffffZ`，取原文件的最后修改时间。整目录原样迁移到用户指定的归档位置时保留内部结构。普通局部编辑无需备份整个脚本。

先核对归档与原件内容一致，再移走原件或写入新版本。遇同路径同时间且内容相同可复用已有归档；内容不同则在时间目录名后追加序号。禁止覆盖已有版本。清理临时文件时同样保留库中相对路径。

## Priorities

This repository contains scientific simulation software operated by technical users.

Prioritize, in this order:

1. numerical correctness;
2. transparent and explicit program state;
3. ease of debugging;
4. computational efficiency;
5. convenience and graceful degradation.

A clear failure is preferable to a plausible but incorrect simulation result.

## Fail-fast behavior

- Reject invalid inputs and invalid internal states at the earliest meaningful location.
- Required parameters, configuration keys, and object attributes must not have implicit defaults.
- Access required state directly. Do not use `getattr(..., default)` or `dict.get(..., default)` for required values.
- Do not catch exceptions merely to continue execution.
- Standard Python exceptions and tracebacks are acceptable.

## No implicit recovery

Unless explicitly requested, do not introduce:

- fallback algorithms or backup execution paths;
- automatic parameter inference;
- silent clipping, normalization, or replacement of invalid values;
- arbitrary epsilon terms added to avoid numerical failures;
- automatic skipping of invalid particles, cells, or records;
- backward-compatibility wrappers;
- placeholder objects or dummy arrays that allow execution to continue.

A numerical safeguard is permitted only when it is part of the documented numerical method.

## Numerical behavior

- Do not change equations, discretizations, tolerances, random-number usage, conservation corrections, or solver behavior as part of refactoring.
- Keep the correspondence between mathematics and code visible.
- Prefer direct implementations over unnecessary abstraction or generalization.
- Avoid unrelated cleanup.
- Make the smallest coherent change required by the task.

## Validation

After a change:

- run the smallest relevant test or validation case;
- check relevant conservation laws, invariants, or analytical solutions;
- add failure tests when invalid input handling is changed;
- report whether numerical output or deterministic random-seed behavior changed;
- report checks that could not be run.

Before changing solver architecture, numerical safeguards, error handling, or input validation, read `.codex/docs/scientific-coding-guidelines.md`.
