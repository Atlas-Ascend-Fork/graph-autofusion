# Coding Redlines

The following rules apply to Graph-autofusion requirement design, coding, and code review. Changes that touch the redlines must be rejected or redesigned.

## General Rules

### 1. Do Not Hardcode Sensitive Information or High-Risk Sensitive Words

Do not hardcode passwords, keys, tokens, accounts, public IP addresses, domain names, email addresses, or large arrays with unclear purposes in source code, scripts, configurations, or test data. Fake data required for testing must be obviously invalid placeholder values.

### 2. Validate External Input Before Using It as an Index, Length, or Offset

Data from users, models, graph attributes, configurations, Python input parameters, files, or runtime returns must be range-checked before being used as an array index, memory length, pointer offset, loop count, or shape dimension.

### 3. Integer Operations Must Prevent Overflow, Reversal, and Division by 0

Integer operations involving shape, tensor size, buffer size, tiling size, block count, thread count, byte count, and offsets must be boundary-checked. Exercise extra caution when operation results are used for memory allocation or copy.

### 4. Resource Release Must Cover Exception Branches

For resources such as memory, file handles, shared library handles, runtime resources, streams/events, temporary directories, and Python reference counts, the ownership and release path must be specified. Exception branches must not leak resources.

### 5. Check the Size Before Memory Allocation and Verify Success After Allocation

Do not allocate memory of length 0 or large unvalidated memory blocks. After allocation by an external allocator or the runtime returns, check the pointer and status code.

### 6. Do Not Rely on Unspecified Evaluation Order or Undefined Behavior

Do not write code such as `func(a++, a)` that depends on parameter evaluation order. Do not use dangling references, out-of-bounds access, uninitialized variables, or invalid access through type aliasing.

### 7. Do Not Expand the Modification Scope Without Reason

Do not modify unrelated modules, format unrelated files, or refactor or delete existing code in the name of a requirement. Record and describe unrelated issues found, unless the user explicitly requests handling them.

## Graph-autofusion Rules

### 1. Evaluate API/ABI Compatibility When Modifying External APIs

The C/C++ APIs exported by shared libraries, Python bindings, script parameters, configuration items, run package installation paths, and wheel content are all compatibility boundaries. Before modifying an API signature, structure layout, enum value, default parameter, or artifact naming, describe the compatibility impact.

### 2. Do Not Hardcode Chip Types, Platform Types, or Framework Types in Code

Do not determine core logic by hardcoding chip models, SoC strings, frontend framework names, or network names. If capabilities must be differentiated, query them through the CANN/runtime/platform capability APIs and describe the compatibility strategy.

### 3. Graph Rewriting Must Keep Data Edges and Control Edges Equivalent

When an Autofuse pass inserts, deletes, replaces, or reorders nodes, both data dependencies and control dependencies must be considered. Do not verify only output tensors while ignoring execution order constraints.

### 4. Describe Dependency Reasons When Adding Passes with Sequence Dependencies

When adding passes or adjusting pass order, describe the prerequisites, subsequent impact, and reasons why decoupling is impossible in the design and code comments.

### 5. Graph Rewriting Results Must Be Deterministic

When adding, deleting, or modifying graph nodes, do not generate the final graph structure based on the `std::unordered_map` traversal order or object pointer address order. When a stable order is required, use node names, topological order, or explicit sorting.

### 6. Do Not Add Massive Logs Enabled by Default on High-Frequency Call Paths

Do not add a large number of logs enabled by default in compile-time core loops, runtime scheduling, kernel launch, memory copy, or per-operator paths. If logs must be added, describe the switch, level, and performance impact.

### 7. Calling `rt*` / `aclrt*` / AscendC APIs Must Satisfy Lifecycle Constraints

For synchronous copy calls, the source and destination memory must be valid immediately. After an asynchronous copy call, the host/device memory must remain valid until the task actually completes. Check that size > 0 before the call and check the return value after the call.

### 8. Do Not Use Non-Open runtime APIs

For `rt` APIs, use only the open APIs declared in the CANN public header files. Do not call non-open APIs directly bypassing the wrappers.

### 9. Python/C++ Bindings Must Handle Reference Counts and Exceptions Correctly

CPython extension or pybind related code must specify object ownership, reference counts, the GIL, exception conversion, and error returns. Do not swallow underlying errors.

### 10. Build Scripts Must Not Break Incremental and Offline Builds

After CMake, `build.sh`, third-party dependency download, or packaging logic is modified, consider the first build, incremental build, offline dependencies, `--no-autofuse`, and specified output path scenarios.

### 11. Temporary Test Artifacts Must Not Enter the Repository

Artifacts generated by tests, such as code, logs, coverage, build outputs, run packages, and temporary kernel_meta, must be located in ignored directories and must not be committed.

### 12. Global/Static Object Destruction Must Not Rely on Cross-SO Calls

Global objects, static singletons, or deferred destruction objects must not trigger cross-shared-library resource release during process exit. Provide an explicit Finalize/Cleanup process when cleanup is required.
