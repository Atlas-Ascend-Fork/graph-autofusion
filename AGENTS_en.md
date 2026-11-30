# AGENTS.md

This file provides guidance for agents working in the Graph-autofusion repository. All responses default to Chinese, and commands, paths, and code stay in their original form.

## Project Overview

Graph-autofusion is a collection of fusion acceleration components for Ascend chips. It currently includes major components such as SuperKernel, Autofuse, Multistream (multi-stream planning), and model_specialization (model specialization). The project reduces task scheduling and data movement overhead through capabilities such as SuperKernel, automatic fusion, and ASCIR/AscendC codegen.

### Key Directories

| Directory | Purpose |
|------|------|
| `super_kernel/` | SuperKernel component source code, Python/C++ tests, and device-side verification cases |
| `autofuse/` | Autofuse automatic fusion component source code, optimization passes, codegen, and test frameworks |
| `multistream/` | Multistream pure-Python multi-stream planning component |
| `model_specialization/` | Model specialization component (specialized kernels, source code, and tests) |
| `cmake/` | CMake common scripts, dependencies, and packaging logic |
| `scripts/` | Build, test, OAT check, and other scripts |
| `docs/` | Build, design, specification, and component description documents |
| `.claude/skills/` | Project-specific agent skills |

## Build and Test

### Build

**Skill to use**: `af-build-runner`

**Trigger scenarios**: Compilation, build, build, cmake, make, packaging, build.sh, build failures, build options, and third-party dependencies.

Key requirement: All build commands must limit the parallelism. Prefer `-j 8` to avoid Autofuse build OOM.

```bash
sh build.sh --pkg -j 8
sh build.sh --pkg --no-autofuse -j 8
cmake --build build --target <target> -j 8
```

### Test Development and Execution

**Skill to use**: `af-test-developer`

**Trigger scenarios**: Writing tests, UT, ST, gtest, pytest, mock, coverage, test failures, and running tests.

Common commands:

```bash
sh build.sh -u --module=superkernel --impl=py
sh build.sh -u --module=superkernel --impl=cpp
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
```

## Requirement Development and Design Documents

Before adding functions, requirements, or features or modifying key flows, clarify the assumptions, impact scope, and verification method first.

In any scenario that outputs a design document/spec (the user directly requests writing a design document, outputting a design scheme, requirement design, and so on), **read** `docs/guidelines/design_document_template.md` **first** and then output in the template format. Every section of the template must be covered. Even if the skill used has its own format requirements, this template prevails.

The design document must additionally complete:

- [ ] **Cross-feature impact**: Read `docs/guidelines/cross_feature_check.md` and analyze the impact on SuperKernel, Autofuse, packaging delivery, Python/C++ APIs, and test scenarios item by item.
- [ ] **Coding red lines**: Read `docs/guidelines/编码红线.md` and confirm that the scheme does not touch the red lines of security, resources, ABI/API, graph-rewrite determinism, and runtime lifecycle.
- [ ] **Test design**: Describe the UT/ST/RDV/pytest/gtest coverage strategy according to the change type.
- [ ] **Performance evaluation**: When compilation passes, codegen, runtime scheduling, copies, or logs are involved, clarify the performance impact.

Example output:

```markdown
### Design Document Check Results
- [x] Cross-feature impact: Checked the Autofuse optimize/codegen and SuperKernel delivery scenarios against cross_feature_check.md. No additional impact
- [x] Coding red lines: Checked resource lifecycle, ABI/API, graph-rewrite determinism, and runtime API constraints. No violation
- [x] Test design: Added optimize UT and codegen E2E ST, covering positive and abnormal inputs
```

### Sequence Diagram Colors

In feature designs, problem analyses, and PR descriptions, sequence diagrams that involve flow changes should mark the original flow, the changed flow, and the corresponding key steps. Provide a legend beside the diagram, and use both colors and text labels inside the diagram.

- **Light red 'Original flow'** marks the call order, key branches, and confirmed problem points before the change.
- **Light green 'Current implementation'** marks the call order after the change, noting the added or adjusted steps.
- **Light blue 'Proposed scheme'** marks the target flow or later changes that have not landed. When the scheme is still in the design phase, mark the target flow with this color.

In a Mermaid `sequenceDiagram`, prefer `rect rgba(...)` to mark the related steps, and use `Note over` to state the phase and key changes. Shared steps can keep the default style for easy comparison.

## Development Conventions

### GitCode PR / Issue / CI

GitCode PR, Issue, and pipeline operations use the project default skills:

- Creating a PR, viewing PR comments, and viewing the PR diff: `gitcode-pr`
- Viewing Issues: `gitcode-issue`
- Triggering or viewing pipelines: `gitcode-pipeline`
- Missing skills or installing the default skills: `default-skills`

The GitCode API token is obtained in the following order:

1. The environment variable `GITCODE_API_TOKEN`.
2. The current repository configuration `git config --local --get gitcode.token`.

Agents must not output or log the token value. When checking the repository configuration, only confirm whether the configuration exists. When calling the GitCode API, pass the token through temporary environment variables
to prevent the token from appearing in command output or logs.

### Code Review

**Skill to use**: `af-code-reviewer`

**Trigger scenarios**: Code review, review, PR inspection, code conventions, contribution conventions, clang-format, commit message, PR template, pre-commit, and code check.

Read the following before code review:

- `docs/guidelines/编码红线.md`
- `docs/guidelines/cross_feature_check.md`
- `CONTRIBUTING.md`
- `.clang-format`
- `.pre-commit-config.yaml`

### Autofuse Template Semantic Naming

Before adding a template, implementation strategy, API branch, or fallback, and before grouping, graph-rewrite, or reuse mapping changes that affect names, read and follow:

- [Codegen semantic naming conventions](docs/en/autofuse/design/features/codegen.md#template-semantic-naming): Unified vocabulary, final API collection, full identity, uncertain states, and test and performance requirements.
- [Schedule semantic information propagation](docs/en/autofuse/design/features/schedule.md#template-semantic-propagation): Strategies, group-level roles, successful conversions, and copy/fallback rules.

Name adaptation must be delivered with the template. When only numeric parameters change, state the basis for reusing the existing classification. List the collection points, identity/reuse handling, and behavioral test evidence in the PR. Do not use the default parent name or `Adaptive` to cover omissions. Reuse common helpers and existing tests, and do not build separate naming vocabularies, template lists, or selection algorithms. Automatic CI check integration is still pending, and developers and reviewers must check according to the preceding conventions.

### Code Style

- Follow the Google open source coding style and the project `.clang-format`.
- C++ uses 4-space indentation, a line width of 120, and no tabs.
- `if` / `for` / `while` / `do-while` statements should use braces.
- Do not add hardcoded keys, accounts, public network addresses, chip type judgments, or framework type judgments.
- Do not perform requirement-irrelevant refactoring, formatting, or cleanup.
- After modifying a C++ file, run `clang-format -i <file>` on the related files first.

## Think Before Coding

**Do not assume. Do not hide confusion. Put the trade-offs on the table.**

Before implementation:

- State your assumptions explicitly. If you are unsure, ask.
- If multiple interpretations exist, list them all instead of silently picking one.
- If a simpler solution exists, say so. Raise objections when necessary.
- If anything is unclear, stop. Point out the confusion. Ask.

## Minimal Complete Change

**A minimal change is the smallest complete solution that fulfills the requirement. It is not the fewest code lines or the fewest files.**

- Modify only the scope directly related to the requirement.
- Prefer reusing the existing architecture, abstractions, APIs, and extension points. Do not bypass the existing design with local special cases.
- When the existing structure cannot correctly carry the requirement, make the boundary adjustments, abstraction additions, or API extensions necessary for completing the requirement.
- Keep responsibilities clear, dependency directions stable, and behavior deterministic, and use implementations consistent with similar functions.
- Do not introduce duplicate logic, implicit state, temporary branches, cross-layer calls, or hard-to-maintain special paths to reduce the current change.
- Do not implement functions beyond the requirement, do not add unrequested 'flexibility' or configurability, and do not add error handling for impossible scenarios.
- Do not abstract one-off code. If the abstraction is necessary for architecture consistency or avoiding duplicate logic, state its necessity.
- Do not take the opportunity to perform requirement-irrelevant refactoring, formatting, cleanup, or speculative design.

Distinguish the following three types of changes:

- **Required change**: Without it, the requirement cannot be fulfilled.
- **Consistency change**: Without it, the existing architecture, APIs, or behavior of similar functions would break.
- **Convenient change**: The code may become 'cleaner', but it is not necessary for this requirement.

Only the first two types are allowed; the third type is forbidden. Every change must be able to state its necessity for fulfilling the requirement, keeping architecture consistency, fixing the impact introduced by this change, or providing necessary verification coverage.

When the following situations occur, stop stacking local modifications, re-examine the design, and avoid forming a 'patch graveyard':

- The same logic has multiple special branches.
- Multiple layers repeatedly judge the same condition.
- New code cannot reuse the existing abstractions.
- Implicit state or callbacks are added to bypass API limitations.
- Tests can cover only specific samples and cannot express general rules.
- After the change, the responsibilities of callers, implementers, and testers become unclear.

If local patching conflicts with the architecture design, prefer a structured change of moderate scope, and clearly state the reason for the larger scope, alternatives, and risks. The structured change must focus only on the boundaries involved in the current requirement, and must not handle other historical issues along the way.

Ask yourself: 'Is this the smallest complete solution, or did I leave structural patches to change less code?'

## Precise Modification

**Change only what must be changed and what keeps the architecture loop closed; clean up only what you made messy.**

When editing existing code:

- Do not 'improve' adjacent code, comments, or formatting.
- Do not refactor what has no problem.
- Match the existing style, even if you would write it differently.
- If you notice unrelated dead code, point it out instead of deleting it.

When your change produces orphaned code:

- Delete imports, variables, and functions that became unused because of your change.
- Do not delete dead code that existed before, unless requested.

Acceptance criterion: Every change must be traceable to the user request, or clearly proven to be an architecture-consistency, impact-fix, or verification change necessary for implementing the request.

## Goal-Driven Execution

**Define success criteria. Verify in loops until they are met.**

Convert tasks into verifiable goals:

- 'Add validation' -> 'Write tests for invalid inputs and make them pass'.
- 'Fix a bug' -> 'Write a test that reproduces the bug and make it pass'.
- 'Refactor X' -> 'Ensure tests pass before and after the refactoring'.

For multi-step tasks, briefly state the plan:

```text
1. [Step] -> Verify: [Check item]
2. [Step] -> Verify: [Check item]
3. [Step] -> Verify: [Check item]
```

Clear success criteria let you iterate in loops independently. Vague criteria ('make it work') require constant communication and confirmation.
