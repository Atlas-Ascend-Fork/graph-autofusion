# MLIR Agent Collaboration and Git Commit Guide

---

## 1. Development Verification
For basic UT verification, refer to the `Docker build solution` and `local build solution` in autofuse/mlir/README.md, and perform build verification.

NPU case verification:
```bash
bash autofuse/tests/st/codegen/ascir_tool/test_ascir.sh --mode=0 --case=<case_name>
```

---

## 2. Branch Roles

```text
Personal feature branch ──PR──> niuyuhu:af-mlir ──PR──> cann:develop
                              ↑
                              └── ordinary Merge cann:develop
```

| Role | Repository and Branch | Purpose |
|---|---|---|
| Official target branch | `cann/graph-autofusion:develop` | Final merge target for MLIR code |
| Team integration branch | `niuyuhu/graph-autofusion:af-mlir` | Aggregate all MLIR feature PRs and continuously sync with the official develop |
| Personal development branch | `<developer>/graph-autofusion:feat/mlir-<topic>` | Isolated branch for a single requirement/bug/migration task |

MLIR collaboration uses `develop` as the mainline. Do not merge `master` into `af-mlir`, and do not create MLIR feature branches from `master`.

**Non-negotiable rules:**

1. `af-mlir` is a long-term branch shared by multiple people. Rebase and force push are forbidden.
2. `develop → af-mlir` uses ordinary Merge, not Squash.
3. `af-mlir → develop` uses ordinary Merge. Squash must be disabled before merging.
4. A personal exclusive feature branch can be rebased onto the latest `af-mlir`. A feature branch shared by multiple people uses Merge.
5. Squash Merge is recommended for merging feature PRs into `af-mlir`.
6. Do not push feature code directly to the shared `af-mlir`. Always go through a PR.
7. Do not use `git add .`/`git add -A`. Stage the files involved in the task explicitly.
8. Do not commit files outside the task, such as build, coverage, log, screenshot, dump, kernel_meta, or temporary documentation files.
9. Do not overwrite the user workspace with commands such as `git reset --hard` or `git checkout --`.
10. When you find files or commits of unknown origin, stop first. Do not hide the problem by overwriting an entire side with `ours`/`theirs`.

**Remote conventions:** Do not identify a repository by its remote name alone. Run `git remote -v` first and identify roles by URL (`cann/graph-autofusion` is recommended to be named `upstream`; `niuyuhu/graph-autofusion` is recommended to be named `origin` or `team`; your own fork is usually `origin`).

---

## 3. Agent Automatic Execution Protocol

When handling MLIR Git/PR tasks, execute in the following order:

1. Read this document and the repository root `AGENTS.md` completely.
2. Check the current branch, remotes, workspace status, and the latest SHA of the target branch.
3. Identify the source repository, source branch, target repository, and target branch. Do not hardcode remote names.
4. Record and protect all dirty files and untracked files outside the task.
5. Perform only the modifications, commits, pushes, or PR operations within the authorized scope.
6. Before committing, present the changed files, key diffs, verification results, and unverified items.
7. Use normal push. Only `--force-with-lease` after a personal feature rebase is allowed.
8. Fetch again after pushing and verify that the local SHA matches the remote SHA.
9. Report the source/target SHAs, commits, file count, verification results, and residual risks in the final report.

When you explicitly say "commit", "push", "create a PR", or "resolve conflicts", the agent may complete the corresponding operations consecutively after the preceding gates pass, without repeatedly asking about each safe, reversible, routine step. The following operations still require explicit authorization:

- Force push to the shared `af-mlir`.
- Deleting remote branches or tags.
- Closing, merging, or modifying PRs outside the current task scope.
- Discarding or overwriting existing user modifications.
- Changing the target repository or target branch of a PR.

---

## 4. Pre-Commit Checklist

- [ ] The feature branch has been created from or synced with the latest `team/af-mlir`.
- [ ] The diff has been checked file by file. `git add .` or `git add -A` has not been used.
- [ ] New features or bug fixes have corresponding tests. Items that have not been run are explicitly stated.
- [ ] C++, Python, documentation, and configuration files have passed the corresponding format/static checks.
- [ ] The commit message follows `<type>: <brief description>`.
- [ ] The PR description follows the repository template, with test results and uncovered items filled in truthfully.
- [ ] Both `develop → af-mlir` and `af-mlir → develop` use ordinary Merge. Squash is explicitly disabled for `af-mlir → develop`.
- [ ] The remote SHA and the PR file list have been verified after pushing.

---

## 5. Security Red Lines

- Do not hardcode passwords, tokens, accounts, private server addresses, or private installation paths. Read the GitCode API token only from the `GITCODE_API_TOKEN` environment variable or the local Git configuration. Do not write it into scripts or commits, and do not expose it in command output or logs.
- Do not write CANN/NPU server information into official documents.
