# Design of Autofuse MLIR Reusing SymEngine for Symbolic Expressions

> Status: Draft (the AFIR symbolic base capabilities are implemented; the complete ShapeEnv/Host Tiling scheme is not yet finished)
> Date: 2026-07-31
> Update date: 2026-08-06
> Decision: the symbolic expression capability belongs to AFIR; currently it is implemented by the three layers of `AFIRSymbolicSupport`, `AFIRDialect`, and `AFIRTransforms`,
> with the core type `mlir::afir::Expression`; the new MLIR symbolic layer does not depend on `af::Expression`/`aihac_symbolizer_af`
> Document type: Component design

> 2026-08-05 directory landing update: the design-phase `AFIRSymbolicCore` below corresponds to the current
> `AFIRSymbolicSupport` target under `mlir/dialect/AFIR/Support`; `AFIRSymbolic` corresponds to
> `mlir/dialect/AFIR/Transforms/Symbolic`, uniformly compiled into the `AFIRTransforms` target. The IR materializer has moved into
> `mlir/dialect/AFIR/IR`, and the bridge is not required to depend on transforms. The original names below are kept to record how the design formed.
> Related document: [ScheduledResult to MLIR Migration Design](./2026-07-27-schedule-att-mlir-migration-design_en.md)

> Implemented: `ExprAttr`, typed repeats/strides, the pure C++ Expression support, `SymbolicBuilder`,
> `afir.symbolic_eval`, the simplify/safety/lowering/no-symbolic passes, and corresponding UTs/LIT tests. Not yet finished: the complete SSA/runtime guard lowering of ShapeEnv constraints,
> the Host Tiling Module, the legacy/MLIR full-corpus cross-check, and multi-thread/E2E/package acceptance.

### Design Document Check Results

- [x] Cross-feature impacts: checked item by item per `cross_feature_check.md` for SuperKernel, Autofuse optimize/codegen, Python/C++, build packaging, and test paths
- [x] Coding red lines: expression input boundaries, integer overflow and division by 0, resource lifecycles, ABI/API, graph rewrite determinism, and cross-SO static destruction have been checked
- [x] Test design: cases for attributes, the symbolic service, the bridge, SSA materialization, lowering, dump/reload, concurrency, and the legacy cross-check are given
- [x] Performance evaluation: the parse cache lifecycle is limited, the verifier is forbidden from unconditionally executing expensive expand, and the evaluation methods of compilation duration, memory, and artifacts are given

# Introduction

## Purpose

This document explains how Autofuse's MLIR path continues to use SymEngine while avoiding bringing SymEngine's in-process objects and the legacy
`ShapeEnv` implicit state into the IR.

The design uses a three-layer boundary:

1. `ExprAttr` stores only serializable canonical expression text, so that `repeats`, `strides`, axis size, workspace, and performance formulas can
   cross passes and be dumped/reloaded.
2. `mlir::afir::Expression` wraps SymEngine at compile time, centrally handling parsing, simplification, substitution, free symbols, proofs, and constant evaluation.
3. Only when an expression has real consumers does `afir.symbolic_eval` connect it into SSA; it is then lowered to standard MLIR dialects, and the final artifacts do not depend on
   SymEngine.

Dynamic Shape symbols and tiling parameters enter computation through explicit SSA bindings. Expressions without consumers continue to be stored as attributes, without generating
useless SSA early. This keeps the behavior of the legacy ATT Expression and provides stable input for the later Host Tiling Module.

The target readers are maintainers of the Autofuse MLIR bridge, AFIR dialect, ATT, Codegen, build, and tests.

## Scope

This design includes:

- `ExprAttr` in AFIR wrapping only the canonical string;
- the MLIR compile-time SymEngine service layer;
- the frozen boundary of ShapeEnv to MLIR explicit constraints and symbol sources;
- on-demand materialization of expression attributes into SSA;
- the validation, fold, canonicalize, and lowering of `afir.symbolic_eval`;
- the calling boundaries of the bridge, AFIR passes, the Host Tiling Module, and EmitC/AscendC lowering;
- the build, packaging, error handling, performance, security, and test schemes;
- the atomic migration of repeats/strides from bare StringAttr to ExprAttr.

This design does not include:

- not replacing SymEngine and not building a general CAS in-house;
- not rewriting the ATT solver algorithms in this phase;
- not requiring the one-time deletion of `af::Expression` inside legacy ATT/common in this phase;
- not modifying the public layout of `FusedScheduledResult`, `ScheduledResult`, or `ScheduleGroup`;
- not changing the existing tiling data, kernel entry, or Python `CodegenResult` ABI/API;
- not requiring expressions to become SSA before they have consumers;
- not introducing cross-pass, process-level, or global static expression caches;
- not letting the finally generated host tiling C++, AscendC kernels, or runtime scheduling code link SymEngine; the compiler-side Host Tiling generation pass may use SymEngine.

# Overall Description

## Software Overview

### Project Introduction

Currently ATT, common, and the bridge call SymEngine indirectly through `af::Expression`. The migrated ATT, Codegen, and Schedule are all based on
AFIR, so the new symbolic capability belongs to `mlir::afir`, wrapping SymEngine directly without depending on the legacy wrapper.

`af::Expression` currently handles:

- Expression construction and the basic canonical form;
- `expand + simplify`;
- Replace/Subs;
- FreeSymbols/ContainVar;
- constant evaluation and type judgment;
- equivalence, ordering, numerator and denominator;
- C++ string printing and serialization.

`ScheduleToAfir` currently calls `Expression::Simplify().Serialize()` in the bridge, then saves the result as an ordinary `StringAttr`.
For example, `AscTensorGroupsAttr.repeats` is a generic `Attribute` array in TableGen, actually usually holding strings. During migration only the legacy
adapter's `.cpp` files need to read `af::Expression`. Starting from `ExprAttr`, the AFIR dialect, passes, tools, and the new ATT path no longer
contain or link legacy types.

Ordinary strings can hold content, but have no type constraints and no unified validation. `ExprAttr` stores only the canonical expression, without duplicating semantics or
re-computable data:

- The result value domain is decided by the owning field or the `symbolic_eval` result type;
- FreeSymbols can be computed on demand by SymEngine;
- The current single grammar is managed by the `#afir.expr` dialect schema and the golden corpus; a Module/Dialect-level format version is introduced only when it is confirmed that multiple grammar versions must be read simultaneously;
- SSA bindings belong to the materializer and must not be copied into metadata attributes.

Therefore, the IR is responsible for storing stable semantics, and SymEngine objects exist only briefly at compile time.

### Product Environment

- The repository introduces SymEngine 0.12.0 through `add_cann_third_party(symengine)`.
- `AFIRSymbolicCore` is a compile-time static library linking `symengine` directly, but contains no MLIR headers and is not installed as a runtime SO.
- The dependency direction is fixed as `AFIRSymbolicCore -> AFIRDialect -> AFIRSymbolic`, avoiding link cycles. `af-opt` depends on
  `AFIRSymbolic`, not on `aihac_symbolizer_af`.
- The legacy `aihac_symbolizer_af` stays unchanged during migration. The old and new implementations are cross-checked against the same corpus, and the legacy parser/printer is deleted after the legacy path retires.
- These targets are built only when `ENABLE_AUTOFUSE_MLIR=ON`. With the switch off, no LLVM/MLIR dependencies are added and the legacy
  symbolic library dependencies are unchanged.

The legacy grammar is not fully compatible with `SymEngine::parse`. For example, legacy uses `Max`, `Ceiling`, `Rational`, `ExpectEq`, and
`LogicAnd`, while the SymEngine native parser uses `max`, `ceiling`, `Eq`, and `And`. Therefore `AFIRSymbolicCore` needs a compatible
parser/printer, and legacy strings must not be handed directly to the native parser.

The Host Tiling generation pass and `af-opt` can use SymEngine at compile time. Dynamic Shape expressions are lowered to
`index`, `arith`, `math`, `scf`, or EmitC expressions. The generated host tiling code receives Shape values at runtime and performs ordinary arithmetic,
but the host, kernel, and runtime artifacts do not link SymEngine.

## Software Functions

This requirement provides the following capabilities:

1. The `#afir.expr<"...">` typed attribute, persisting only the canonical expression string;
2. The `AFIRSymbolicCore`/`AFIRSymbolic` compile-time services, unifying parse, serialize, simplify, substitute, free-symbol, constant-eval, and compare/prove;
3. `SymbolBindingMap`, binding leaf symbols or complete sub-expressions to SSA Values;
4. `afir.symbolic_eval`, establishing SSA use-def when the expression is first used by a real consumer;
5. `MaterializeSymbolicExpr`, preferring to reuse bound SSA, then recursively lowering to `index/arith/math`;
6. The `ExprAttr` verifier and the typed accessors of the three expression arrays;
7. The bidirectional cross-check tests between legacy `af::Expression` and `mlir::afir::Expression`;
8. The explicit failure/fallback strategies for unsupported expressions, invalid inputs, and complexity limit exceeded.

## Design Constraints

1. `ExprAttr` stores only `StringAttr`; it must not store `SymEngine::RCP`, `af::Expression` pointers, or process addresses.
2. Semantics crossing passes must exist in the IR; any parse cache is only a performance optimization, and losing it must not affect correctness.
3. MLIR passes must not call SymEngine scattered directly; Core capabilities go through `mlir::afir::Expression`, and pass-side calls go through `AFIRSymbolic`.
4. SymEngine operations after the bridge must be context-explicit or context-free; implicitly reading the legacy thread-local `ShapeEnv` is forbidden.
5. ShapeEnv replacements, guards, asserts, and symbol sources must be frozen at the bridge boundary into IR or explicit adapter inputs.
6. Expressions without consumers keep only the attribute, without generating orphan `arith`/`index` ops.
7. After an expression produces SSA, real consumers must exist; useless results may be deleted by DCE.
8. Before final Codegen, all consumed `afir.symbolic_eval` must complete lowering; remaining ops are a pipeline error.
9. Expression equality and stable ordering must not use pointer addresses, process-random hashes, or unordered container traversal orders.
10. Shape, stride, workspace, and tiling parameters use integer semantics; division, modulo, overflow, and positivity preconditions must be explicit.
11. The verifier must not unconditionally execute the potentially exponentially expanding `expand + simplify` for every attribute.
12. Build and test parallelism is limited to `-j 8`.

## Assumptions and Dependencies

- The existing `af::Expression::Serialize()` string is the migration input contract; the compatibility parser of `AFIRSymbolicCore` must parse that grammar and output a stable canonical string.
- SymEngine upgrades must not directly change `#afir.expr` text; the legacy/new parser, printer, and numeric golden corpus must run before the dialect grammar is explicitly updated.
- If in the future the same tool must read multiple incompatible grammars, a Module/Dialect-level format version (such as `afir.expr_format`) and parser dispatch must be designed before modifying the grammar; versions are not repeatedly stored in each `ExprAttr`.
- `ScheduleToAfir` can access the current ShapeEnv and can read guards/asserts; the axis sizes, `size_vars`, `shape_exprs`, `origin_vars`, and `var_relations` already determined by the Schedule are frozen as Module/func metadata. Input Shape symbols are bound to `tensor.dim` in Host Tiling, and tiling parameters such as `tile_size` are bound to fields of the Host Tiling function's `tilingdata` argument; the Bridge must freeze the stable field mappings at the same time, no longer leaving these sources as unresolved free symbols.
- The value domains of `repeats`, `strides`, axis size, align, and workspace default to non-negative integers; concrete divisors must be positive, not relying only on the default assumption.
- performance/cost expressions may contain Rational, double, Pow, and Log, and must not be forcibly lowered with `index` semantics.
- The current `AscTensorGroupsAttr` repeat/stride parameters already allow arbitrary attributes, so switching to typed attributes does not require modifying the public C++ ABI.
- The existing in-repo `.mlir` tests and debug files contain StringAttr; during atomic migration they are upgraded together in the same change as TableGen/bridge; after the typed array is tightened, directly reading external legacy StringAttr IR is not promised. If external compatibility becomes a hard requirement, the two-phase migration through the normalize pass must be adopted first.

# Requirement Analysis and Design

## Overall Description

The data flow is as follows:

```mermaid
flowchart TD
    A["legacy af::Expression + ShapeEnv"] --> B["legacy bridge adapter: freeze + serialize"]
    B --> C["#afir.expr typed attributes"]
    B --> D["shape guards/asserts and symbol sources"]
    C --> E["AFIR passes and dump/reload"]
    D --> E
    E --> F{"expression has a real consumer?"}
    F -- "no" --> G["keep metadata only"]
    F -- "yes" --> H["SymbolBindingMap + AFIRSymbolic"]
    H --> I["reuse bound SSA or create afir.symbolic_eval"]
    I --> J["fold/canonicalize/CSE"]
    J --> K["lower to index/arith/math/scf"]
    K --> L["Host Tiling Module / EmitC / AscendC"]

    M["mlir::afir::Expression + SymEngine"] --> C
    M --> H
    M --> J
    M -. "compile time only" .-> K
```

The diagram has three key boundaries:

- `ExprAttr(StringAttr)` stores the persistable expression.
- `afir.symbolic_eval` marks that the expression starts participating in SSA use-def.
- Standard dialect lowering converts the symbolic expression into ordinary IR; from here the pipeline no longer needs SymEngine.

## Functional Requirement 1: Minimal Typed ExprAttr

### 1. Introduction

Adds `ExprAttr`, replacing the bare `StringAttr` in `repeats` and `strides` with a validated canonical string:

```tablegen
def ExprAttr : AFIR_Attr<"Expr", "expr"> {
  let summary = "Symbolic expression in AFIR canonical string form backed by SymEngine";
  let parameters = (ins "StringAttr":$value);
  let assemblyFormat = "`<` $value `>`";
  let genVerifyDecl = 1;
}
```

Text form:

```mlir
#afir.expr<"Ceiling((s0 / tile_size))">
```

`ExprAttr` does not store `kind` and `symbols`, for the following reasons:

- The integer semantics of `repeats/strides` are decided by the owning field, and the computation type of `afir.symbolic_eval` is decided by the operand/result type; if the Attr also stored `kind`, there would be two possibly conflicting semantic sources;
- FreeSymbols are computed on demand by `mlir::afir::Expression`; `symbols` is derived data, and persisting it adds consistency validation and IR redundancy;
- The symbol bindings of `afir.symbolic_eval` are defined by the operand-normalized placeholders `__arg0 ... __argN-1` and the operand order, not depending on a `symbols` array;
- `__arg0 ... __argN-1` is reserved as the AFIR internal placeholder namespace; the original canonical expression must not use them as user symbols, and normalization/verifier must reject collisions;
- The current canonical grammar is managed by the `#afir.expr` schema and the golden corpus. If multiple incompatible grammars must be read simultaneously in the future, prefer adding a format version at the Module/Dialect level, rather than repeatedly storing it in each `ExprAttr`.

`AscTensorGroupsAttr` is tightened to a typed array:

```tablegen
OptionalArrayRefParameter<"ExprAttr", "array of repeat expressions">:$repeats,
OptionalArrayRefParameter<"ExprAttr", "array of stride expressions">:$strides,
OptionalArrayRefParameter<"ExprAttr", "array of vectorized stride expressions">:$vectorized_strides,
```

### 2. Input

- The canonical expression string produced by the legacy bridge;
- The StringAttr of repeat/stride/axis/shape/guards in legacy AFIR;
- Hand-written or dump/reloaded MLIR text.

### 3. Processing

The attribute verifier performs:

1. Checks the value byte length and basic lexical boundaries;
2. Calls `mlir::afir::Expression::Parse`;
3. Checks that the string output by the compatibility printer after parse is exactly identical to value;
4. Rejects empty expressions, invalid syntax, not fully consumed tokens, and unsupported nodes;
5. Converts SymEngine parse/memory exceptions into MLIR diagnostics.

The verifier does only parse/canonical checks, without calling generic `expand + simplify`, and without reading ShapeEnv.

The MLIR-side conversion interface returns the new namespace type:

```cpp
FailureOr<mlir::afir::Expression> parseExpr(ExprAttr attr);
```

Adding the following is forbidden:

```cpp
af::Expression toExpr(ExprAttr attr);
```

### 4. Output

- The C++ accessor is tightened from `ArrayRef<Attribute>` to `ArrayRef<ExprAttr>`;
- The three empty-array arguments in `AscTensorGroupsArrayAttr::constBuilderCall` are synchronously changed to `ArrayRef<ExprAttr>{}`, with all explicit builder calls modified in sync;
- The ATT MLIR path obtains type-safe handles;
- Attribute equality is decided by the canonical `StringAttr value`;
- Identical attributes are uniqued by MLIRContext, not depending on SymEngine pointers/hashes.

## Functional Requirement 2: Freeze the ShapeEnv Context

### 1. Introduction

The current `Expression::Simplify()` implicitly reads the thread-local `ShapeEnv`. MLIR passes cannot continue depending on this state, otherwise:

- The same IR gets different results in `af-opt` and in-process pipelines;
- Replacements are lost after dump/reload;
- Pass concurrency and re-entrancy are hard to prove;
- Expression semantics cannot be recovered from the IR itself.

Therefore, the legacy-to-MLIR bridge is the only place reading `ShapeEnv`. After the bridge returns, all information must be recoverable from the IR or explicit inputs.

### 2. Input

- The current thread-local ShapeEnv;
- Origin variables;
- symbol-to-source;
- replacements;
- check/assert guards;
- All Expressions in `FusedScheduledResult`.

### 3. Processing

The bridge freezes in the following order:

1. Completes replacements and the simplifications that need to keep legacy behavior under the current ShapeEnv;
2. Serializes into canonical expressions;
3. Records the actual FreeSymbols; ordinary metadata is output in symbol name dictionary order;
4. Binds input Shape symbols to stable `tensor.dim` results, and binds tiling symbols such as `tile_size` to fields of the Host Tiling function's `tilingdata` argument;
5. Freezes the axis sizes, `size_vars`, `shape_exprs`, `origin_vars`, and `var_relations` determined by the Schedule into Module/func typed metadata, keeping their field/coordinate mappings;
6. Converts compile-time guards/asserts into typed constraints; when runtime checks are needed, uses standard `cf.assert` or `scf.if` control flow, instead of keeping only string metadata;
7. Binds complete dynamic dimension expressions to the corresponding `tensor.dim` results;
8. After the bridge returns, the MLIR symbolic services use only the frozen IR and no longer read the ambient ShapeEnv.

Symbol sources fall into two categories:

```text
leaf binding:
  s0 -> %arg0.dim0

expression binding:
  (100 + s0) -> %arg0.dim0
```

`tile_size` is not an unresolved ShapeEnv free symbol. It comes from a field of the Host Tiling function's `tilingdata` argument, provided at lowering time by the corresponding
SSA load. Although the axis size, `size_vars`, and relation expressions are already determined at the Schedule stage, their dynamic inputs still need binding through
explicit source mappings. Expression text cannot replace runtime SSA values.

The second category is for the case where the current dynamic dimension expression is not a single leaf symbol. The materializer checks complete expression bindings first, then processes leaf symbols recursively, avoiding wrongly assuming `%dim == s0`.

### 4. Output

- `afir.symbolic_value = #afir.expr<"...">` on `tensor.dim` or function arguments;
- Stably sorted shape guards/asserts on the function/module;
- An AFIR Module not depending on the ShapeEnv TLS.

If some consumed expression still contains unbindable free symbols, materialization must fail and report the symbol name, expression, and owning op, without generating undefined SSA.

The persistence boundaries of bindings and constraints are as follows:

- `ExprAttr` stores only the expression text; owning fields such as `tensor.dim`/function arguments store typed shape expressions and stable source coordinates;
- `SymbolBindingMap` serves only as a temporary index of the current materialization, not entering the IR; after dump/reload it is reconstructed from the preceding owning fields and explicit operands;
- Compile-time guards/asserts use AFIR-namespace Module/func-level typed metadata: `afir.shape_guards`, `afir.shape_asserts`, and `afir.var_relations`; when runtime checks are needed they must be materialized into standard `cf.assert` or `scf.if` control flow, and Phase 1 adds no AFIR op that only wraps assert;
- Scheduling, source, and plan metadata use `afir.*`, such as `afir.original_graph_name`, `afir.stage_id`, `afir.template_id`, and `afir.score_func`; target information and backend-generated schemas use `ascendc.*`;
- C++ maps, TLS, or process-level caches that cannot be traced back to the IR are not used as the basis of correctness.

## Functional Requirement 3: AFIRSymbolicCore and the AFIR Expression

### 1. Introduction

Adds the `AFIRSymbolicCore` library that depends on neither MLIR headers nor graph_metadef:

```text
Directory: mlir/symbolic/Core/ (adjustable per the existing CMake layout at implementation time)
CMake target: AFIRSymbolicCore
C++ namespace: mlir::afir
Core type: mlir::afir::Expression
The only third-party symbol dependency: symengine
```

It directly holds and operates SymEngine nodes, contains no MLIR or `graph/symbolizer/symbolic.h` headers, does not link `aihac_symbolizer_af`, and does not return `af::Expression`. The C++ namespace itself introduces no MLIR dependency; `mlir::afir` is chosen because the new implementations of ATT, Codegen, and Schedule all run as AFIR passes, and this expression capability belongs to AFIR infrastructure.

AFIR implementation files are usually already in `namespace mlir::afir`, and call sites write `Expression` directly; only cross-namespace interfaces write the full `mlir::afir::Expression`. No top-level `afir` namespace is created separately, avoiding splitting from the existing Dialect C++ namespace.

The dependency direction is fixed as:

```text
SymEngine
    ↑                              ↑
AFIRSymbolicCore                  legacy aihac_symbolizer_af
(mlir::afir::Expression)          migration-phase cross-check oracle, no production linking
    ↑
AFIRDialect
ExprAttr verifier
    ↑
AFIRSymbolic
pass/materializer
```

Reverse dependencies are forbidden:

```text
AFIRSymbolicCore -> AFIRDialect/MLIR headers
AFIRSymbolicCore -> af::Expression
AFIRDialect      -> aihac_symbolizer_af
AFIRSymbolic     -> graph_metadef/expression
```

### 2. Input

- Canonical strings;
- `ExprAttr`;
- substitute/binding maps;
- constant inputs;
- optional explicit constraint sets.

### 3. Processing

The public interface exposes only one lightweight, immutable expression type:

```cpp
namespace mlir::afir {

struct Error {
    ErrorCode code;
    std::string message;
};

template <typename T>
class Result;

class Expression {
 public:
    static Result<Expression> Parse(std::string_view canonical);

    Result<Expression> Simplify() const;
    std::string Serialize() const;

 private:
    class Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace mlir::afir
```

`Impl` internally holds `SymEngine::RCP<const SymEngine::Basic>`, and the public header exposes no SymEngine types. Core's error and container interfaces use only the standard library/its own `Result`, without depending on LLVM/MLIR; the `ExprAttr` verifier and the `AFIRSymbolic` pass are respectively responsible for converting to MLIR diagnostics/`FailureOr`.

The Phase 1 user-visible API contains only `Parse`, `Simplify`, and `Serialize`. `FreeSymbols`, `Replace`, `Evaluate`, `Compare`, node traversal, and the parse cache stay in Core's non-installed detail header or inside the AFIRSymbolic pass, not exposed to ordinary callers; they are promoted to public methods one by one only when real external callers appear. An `Expression` object is just a lightweight handle sharing an immutable SymEngine tree; copying it does not copy the whole expression tree. `Simplify` is a member function, because simplification naturally acts on the current expression; changing it to `Expression::Simplify(expr)` would still create the same handle, without reducing object or SymEngine tree overhead, only lengthening the call.

`Serialize()` is a total operation for supported nodes that have passed `Parse`, no longer calling SymEngine algorithms that may produce semantic failures; failures of parsing, simplification, and detail operations are returned through `Result`. This keeps the concise usage of `expr.Simplify()` while making the exception boundary explicit.

#### Grammar Compatibility Strategy

`SymEngine::parse` cannot be called directly on the current strings:

| Semantics | legacy canonical grammar | SymEngine native parser |
|---|---|---|
| max/min | `Max`/`Min` | `max`/`min` |
| ceil/floor/abs | `Ceiling`/`Floor`/`Abs` | `ceiling`/`floor`/`abs` |
| rational | `Rational(a, b)` | No entry with the same name; usually expressed as division |
| relation | `ExpectEq/ExpectNe/ExpectLe/ExpectLt` | `Eq/Ne/Le/Lt` |
| boolean | `LogicAnd/LogicOr` | `And/Or` |

Therefore `AFIRSymbolicCore` provides its own compatibility scanner/parser whose grammar matches the current serialization format, but whose actions directly call `SymEngine::add/mul/div/max/...` to construct nodes. The printer is also in Core, ensuring stable parse → serialize.

To avoid maintaining two parser/printers long-term, the implementation ports the current grammar and printing rules into `AFIRSymbolicCore`, cross-checking against legacy `af::Expression` with the same corpus. During the migration window, two implementations may temporarily coexist, but no production linking is added; after the legacy ATT/Codegen paths retire, the legacy parser/printer is deleted, and long-term only one canonical grammar in `AFIRSymbolicCore` is maintained.

Ordinary usage:

```cpp
// Omitting the Result error propagation boilerplate.
auto expr = Expression::Parse(attr.getValue().getValue()).value();
auto simplified = expr.Simplify().value();
auto canonical = simplified.Serialize();
```

Similar wrappers such as `SymbolicExprSession`, `ExpressionContext`, `SymbolicService`, or `SimplifyWithContext` are not exposed. If a pass needs to de-duplicate parsing, it maintains a local cache inside its own implementation directly; users create and pass no session.

Behavior constraints:

- `Parse` completes both the compatibility parser/printer canonical validation;
- Only `Simplify` may call the explicitly controlled SymEngine simplification flow;
- `Simplify` handles only semantics already frozen into the expression, without reading the thread-local ShapeEnv;
- Core catches SymEngine exceptions of parser, simplify, and detail operations and converts them into its own `Error`/`Result`; `Serialize()` prints only validated supported nodes; the `ExprAttr` verifier or the AFIRSymbolic pass then converts them into MLIR diagnostics/`FailureOr`;
- Neither Core nor passes read the thread-local ShapeEnv;
- `Expression` holds no MLIR Operation pointers;
- `Expression` is an immutable value handle, with the actual tree managed by RAII.

### 4. Output

- MLIR/AFIR uses SymEngine through the independent `AFIRSymbolicCore` layer;
- `af::Expression` is allowed in the new MLIR path only in the legacy bridge translation unit; the migrated ATT/Codegen/Schedule passes no longer use it;
- parser/printer and simplify have a single new implementation boundary;
- SymEngine types do not spread into MLIR dialects/public headers.

## Functional Requirement 4: Caches and Pass Lifecycle

### 1. Introduction

SymEngine parse may be called repeatedly by the same pass, but the cache must not become hidden semantics crossing passes.

### 2. Input

- The Module/func the current pass is processing;
- uniqued ExprAttr.

### 3. Processing

If profiling proves it necessary, the pass implementation may internally maintain a local map valid only for the current `runOnOperation()`:

```text
ExprAttr -> mlir::afir::Expression
```

Constraints:

- The cache is a private member of the pass or a `runOnOperation()` stack object, without defining public session/context types;
- The lightweight `Expression` handles and SymEngine trees in it are released immediately when the pass ends;
- Not placed into global singletons, MLIRContext extensions, or static variables;
- No reuse across passes is promised;
- No reuse across `af-opt` invocations is promised;
- IR semantics come only from attributes; clearing the cache and re-parsing must produce the same result.

If later profiling proves parsing a bottleneck, a standard AnalysisManager analysis can be added; it is reused only when the analysis is preserved and the related IR is unmodified. This optimization is not a Phase 1 acceptance condition.

### 4. Output

- Within the same pass, parses can be de-duplicated by unique attribute, but callers still face only `Expression::Parse` and member functions;
- No cross-pass invalidation or multi-Module ownership problems;
- dump/reload, single-threaded, and multi-threaded execution semantics are consistent.

## Functional Requirement 5: On-Demand SSA Materialization

### 1. Introduction

`repeats` may currently be just future ATT/Codegen metadata. No SSA is created without consumers; `MaterializeSymbolicExpr` is called when consumers appear.

### 2. Input

- ExprAttr;
- insertion point;
- `SymbolBindingMap<ExprAttr, Value>`;
- The result type required by the consumer.

### 3. Processing

Materialization order:

1. If the complete expression is already bound to SSA, return that Value directly;
2. If the expression is a constant, create the standard constant;
3. If the expression is a leaf symbol, look up the leaf binding;
4. Otherwise process sub-expressions recursively;
5. For explicitly supported nodes with consistent semantics, create `index/arith/math` directly;
6. For nodes that need to stay symbolic for now, replace the bound sub-expressions with the reserved placeholders `__arg0`, `__arg1`, generate the operand-normalized ExprAttr, and create `afir.symbolic_eval`;
7. Return failure when binding is impossible or semantics cannot be guaranteed.

Example:

```mlir
// metadata phase: no SSA
#repeat = #afir.expr<"Ceiling((s0 / tile_size))">

// After the Host Tiling consumer appears: %dim comes from the input tensor.dim, %tile from a tilingdata field load
#eval_repeat = #afir.expr<"Ceiling((__arg0 / __arg1))">
%repeat = afir.symbolic_eval %dim, %tile
    {expr = #eval_repeat}
    : (index, index) -> index

// After lowering:
%repeat = index.ceildivu %dim, %tile
```

The `afir.symbolic_eval` verifier checks:

- The FreeSymbols of expr must be exactly `__arg0 ... __argN-1`, bound to the 0th through N-1th operands respectively;
- The operand/result types satisfy the current expression lowering profile;
- Placeholders have no duplicates and no missing entries;
- The expression is parseable;
- The placeholders used by the expression have explicit source bindings.

The original `#repeat` continues as the owning op's metadata; `afir.symbolic_eval` uses the operand-normalized ExprAttr, so its semantics are fully decided by operands, expr, and the result type, without needing to store a C++-side binding map in the op.

The op has no memory side effects, but is not declared `AlwaysSpeculatable` by default, avoiding moving expressions with potential division by zero and domain errors before safety guards. Positive divisors, domain, and overflow are checked by the independent `afir-verify-symbolic-safety` pass; when that pass fails, lowering must not continue. Runtime protection uses standard `cf.assert` or `scf.if`, and Phase 1 adds no `afir.assert`.

### 4. Output

- SSA Values with real use-def;
- Pure computation that can be folded, canonicalized, CSE'd, and DCE'd;
- standard/AFIR IR fully lowerable before entering final Codegen.

## Functional Requirement 6: Operation Semantics and Lowering

### 1. Introduction

SymEngine is a mathematical expression system, while MLIR/C++/index have finite bit widths, overflow, division, and domain semantics. Lowering must map explicitly per the owning field or the `symbolic_eval` result type.

### 2. Input

- `mlir::afir::Expression`;
- The owning field or target result type;
- Shape/tiling constraints;
- The target index bit width.

### 3. Processing

Phase 1 support matrix:

| SymEngine node | `index/i64` lowering | `f64` lowering | Constraints |
|---|---|---|---|
| Add/Sub/Mul | `index`/`arith` | `arith.addf/subf/mulf` | Integer overflow policy explicit |
| Div | Only an explicit integer division profile | `arith.divf` | divisor non-zero |
| Ceiling(a/b) | `index.ceildivu` or equivalent arith | `math.ceil` | a non-negative, b positive |
| Floor(a/b) | `index.floordivs`/explicit signedness | `math.floor` | signedness explicit |
| Mod | `index.remu`/`arith.rem*` | Not a first-phase target | divisor positive/non-zero |
| Max/Min | `index.maxu/minu` for non-negative integers, otherwise explicit signedness | `arith.maximumf/minimumf` | NaN semantics explicit |
| Abs | cmp/select or arith | `math.absf` | signed min boundary |
| Eq/Ne/Lt/Le/Gt/Ge | `arith.cmpi` | `arith.cmpf` | comparison profile explicit |
| LogicalAnd/Or/Not | `arith.andi/ori/xori` | Not applicable | operands are i1 |
| Pow/Log | Only proven-safe integer special cases | `math.powf/log/log2` | domain guard |
| Rational | Only constant folding or f64 | f64 constant/div | index does not allow implicit truncation |

Integer Profile:

- Shape, repeat, stride, tile, and workspace are interpreted as non-negative integers by default;
- Automatically truncating SymEngine Rational into index is not allowed;
- Silently turning the mathematical infinite-precision integer semantics into finite-width wrap is not allowed;
- Multiply-adds used for size/offset use checked arithmetic/guards when lowered or when generating code;
- When the divisor cannot be proven positive, a guard is generated first, and `ceildivu` is not emitted directly.

Pow/Log:

- performance f64 expressions may lower to math;
- ArgsReplacer's exact integer `align * 2^x` continues through the symbolic/legacy fallback in Phase 1;
- Dedicated lowering to shift/cttz is allowed only when power-of-two, range, and divisibility preconditions are all explicit;
- No unproven mechanical replacement is done.

### 4. Output

- `index/arith/math/scf` in the Host Tiling Module;
- Structured IR that EmitC/AscendC can continue to consume;
- Explicit diagnostics for unsupported nodes, rather than remaining string assembly.

## Functional Requirement 7: Usage Boundaries of SymEngine Simplification, Substitution, and Proof

### 1. Introduction

Continuing to use SymEngine does not mean every pass should unconditionally call the generic Simplify.

### 2. Input

- canonical ExprAttr;
- substitute map;
- constraints;
- The pass's explicit goal.

### 3. Processing

Rules:

1. parse/verifier does only canonical checks;
2. The complete constant evaluation of an expression executes only when all required inputs are constants; even with dynamic operands remaining, algebraic simplifications with explicit and safe semantics are allowed;
3. `Expression::Simplify()` is the only public simplification entry; callers can call it directly on a single expression, and `afir-simplify-symbolic` is only an optional pass batch-calling that member function; the verifier does not call `Simplify()`;
4. substitute uses only explicit bindings/relations in the IR;
5. FreeSymbols serve verifier, binding, and dependency analysis;
6. Phase 1's prove/`StaticCheck*` keeps the legacy three-state semantics and completes the corpus cross-check, without requiring MLIR ValueBounds/Presburger integration; the later enhancement phase adopts the hybrid proof of "ValueBounds/Presburger for linear facts, SymEngine for purely algebraic facts";
7. Returns Unknown when it cannot be proven;
8. ShapeEnv guards/asserts enter as explicit typed constraints, without reading TLS; runtime checks must be converted into standard `cf.assert` or `scf.if` control flow;
9. When complexity is exceeded or SymEngine fails, the original attribute is not changed, and the pass returns failure/conservative results.

The `StaticCheck*` correspondence:

```text
proved predicate      -> True
proved negation       -> False
neither proved        -> Unknown
```

### 4. Output

- Predictable simplification timing;
- The verifier is not turned into an expensive optimization pass;
- Conservative proof results consistent with ATT's three-state judgment.

## Functional Requirement 8: Compatible Migration and Fallback

### 1. Introduction

Existing AFIR tests, demos, and the bridge use StringAttr. `OptionalArrayRefParameter<"ExprAttr">` rejects legacy StringAttr at parse time, so legacy IR cannot be fixed by ordinary passes after the type is tightened.

### 2. Input

- legacy StringAttr;
- typed ExprAttr;
- The `AF_MLIR_CODEGEN=off/on/compare` routing.

### 3. Processing

This design chooses one-shot atomic migration for `repeats/strides/vectorized_strides`:

1. Add ExprAttr and the verifier;
2. Modify the bridge, AfirBuilder, and `af-afir-gen` to generate ExprAttr directly;
3. Modify all demos, lit, and gtest goldens to `#afir.expr<"...">`;
4. Tighten the three array parameters to `OptionalArrayRefParameter<"ExprAttr">` in the same change;
5. Run roundtrip and all bridge/MLIR tests.

If later it is found that externally long-term saved legacy AFIR text must be compatible, only another two-phase route can be adopted: Phase 1 keeps `ArrayRef<Attribute>` and runs the normalize pass, and Phase 2 tightens the TableGen types after all persisted IR is upgraded. Claiming that the typed array is already tightened while allowing StringAttr inside it simultaneously is not allowed.

Fallback granularity:

- Metadata not consumed: keeping the typed attribute is allowed;
- The current candidate's expression cannot be materialized: eliminate the candidate;
- All candidates fail: the MLIR pipeline fails;
- compare mode: record structured differences and return the legacy result;
- on mode: return an explicit error, without silently returning possibly wrong MLIR results;
- off mode: never enter the new path at all.

### 4. Output

- A migration path that can be merged in stages;
- An explicit compatibility window for legacy IR;
- Unsupported expressions do not generate wrong kernels/tiling.

## Non-functional Requirements

### Maintainability

- MLIR passes depend only on the public interfaces of `AFIRSymbolic` and `mlir::afir::Expression`, without containing `af::Expression`/ExpressionImpl;
- Attributes, Core, bindings, the materializer, and lowering are maintained in separate directories;
- The semantics of the canonicalize, simplify, and prove stages inside Core/passes are strictly distinguished, without adding same-named public wrapper classes or methods because of it;
- The mapping from owning field/result type to the numeric profile is defined centrally;
- String parsing and hand-written substitution are not repeated across passes;
- During the migration window, the legacy and Core parser/printers may coexist with corpus cross-checks; after the legacy path retires, only the Core implementation is maintained.

### Testability

- `AFIRSymbolic` can be unit tested without constructing a complete ScheduleResult;
- Attributes can do text roundtrip and bytecode roundtrip;
- The materializer accepts explicit binding maps and can be tested with small func fixtures;
- Legacy Expression and the typed attribute can be cross-checked with the same expression corpus;
- dump/reload needs neither ShapeEnv nor process caches.

### Portability

- No chip model is hard-coded;
- index bit width, UB, and cores come from target/config;
- The SymEngine version is managed by the existing third-party dependency management;
- `ENABLE_AUTOFUSE_MLIR=OFF` adds no MLIR targets;
- Unsupported math lowering on a platform returns Unsupported, without silently changing semantics.

### Reliability

- All SymEngine objects are managed by `Expression` PIMPL and pass-local containers through RAII;
- No cross-SO static singletons and exit-phase destruction;
- parser/simplifier exceptions are all converted into failure;
- Attributes store strings/values, not dangling pointers;
- Every materialization validates symbol binding completeness;
- Legacy Operation/Value caches are not reused after pass mutations;
- Concurrent passes each own private local caches, without sharing mutable maps.

### Feature Cross-Impacts

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python API | Not applicable | The SuperKernel Python package, options, and wheels are not modified; existing smoke/E2E runs at delivery to prevent regressions |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so`, the AOT ABI, and device-side interfaces are not modified |
| Autofuse graph optimization | Partially applicable | legacy optimize continues producing Expressions; the bridge freezes them into typed attributes, without changing the graph rewrite order |
| Autofuse Codegen/Backend | Applicable | Consumed expressions must be lowered before Codegen; the kernel/tiling ABI is kept |
| AscendC API / Runtime interaction | Partially applicable | No runtime APIs are added; consistency of workspace, block_dim, and size computation results must be validated |
| Python/C++ mixed binding | Partially applicable | The Python API is not changed; MLIR on/compare errors must propagate through the existing exception path |
| Build and packaging | Applicable | Adds `AFIRSymbolicCore -> symengine`; `AFIRDialect -> AFIRSymbolicCore`; `af-opt`/AFIR do not link `aihac_symbolizer_af`; static/shared library closures and offline builds are validated |
| Testing and coverage | Applicable | Adds attribute, Core, bridge, pass, ST/E2E, and legacy cross-checks |
| Performance and logging | Applicable | parse/simplify at compile time; pass-local caches and logs are limited, measuring compile time/RSS |
| Compatibility | Applicable | The external ABI is unchanged; the three internal AFIR expression arrays migrate atomically to ExprAttr |

## Performance

### Compilation Duration

Mainly new costs:

- Attribute parse/canonical validation;
- FreeSymbols;
- Explicit simplify/substitute;
- symbolic_eval materialization.

Control measures:

- The same pass can de-duplicate parses by uniqued attribute inside its implementation;
- The verifier does not execute expand;
- Materialize only when consumers appear;
- Expression complexity limits are checked before expensive operations;
- Passes count unique expressions, parse counts, simplify counts, and durations;
- No per-op expression logs are printed by default.

At acceptance, a baseline is established with a representative static/dynamic Shape corpus. The goal is that symbolic-layer overhead is approximately linear in the number of unique expression nodes, without quadratic growth caused by duplicate attributes; the total compilation duration regression threshold is solidified into the test configuration after baseline measurement.

### Execution Performance

- SymEngine does not enter the final runtime artifacts, adding no symbolic library dependency to kernel launches, host tiling execution, or runtime scheduling;
- Dynamic expressions are lowered at compile time into integer/float SSA, control flow, or EmitC equivalent to the legacy host tiling formulas; dynamic Shapes such as `s0/s1/s2` still participate in these computations as runtime inputs, and are not wrongly staticized;
- Static expressions are folded at compile time, with no symbolic_eval kept at runtime;
- Guards must not be wrongly deleted or moved after dangerous operations;
- compare mode is only for development/CI, and the default path does not double-execute.

### Memory and Artifact Size

- Attribute strings are uniqued by MLIRContext; identical repeats do not copy SymEngine trees;
- The parsed tree of `mlir::afir::Expression` lives only during the current pass or explicit local algorithms;
- No whole-Module-lifetime permanent SymEngine cache is built;
- Phase 1 adds the independent `AFIRSymbolicCore` compile-time library and reuses the existing SymEngine third-party package; prefer static linking into compilation tools, adding no runtime shared libraries;
- The link dependencies of `af-opt` and the MLIR compilation libraries increase, needing `ldd/readelf` to validate the development tool dependency closure, and confirming that the default run package still excludes `af-opt`, LLVM/MLIR, and new SymEngine artifacts;
- The generated kernel/host tiling artifacts must not contain strings and objects requiring SymEngine to parse, simplify, or evaluate at runtime; ordinary arithmetic and control flow driven by dynamic Shape parameters are allowed.

## API Design

### Added/Modified API Description

1. Typed Attribute:

```cpp
class ExprAttr;
```

Contains only `StringAttr value`. Create with `ExprAttr::getChecked` or an equivalent checked builder; bypassing the verifier into production IR is forbidden.

2. AFIR symbolic Core:

```cpp
namespace mlir::afir {
class Expression {
 public:
    static Result<Expression> Parse(std::string_view canonical);
    Result<Expression> Simplify() const;
    std::string Serialize() const;
};
}
```

`Expression` directly wraps the SymEngine immutable tree, depending on neither MLIR headers nor `af::Expression`. `Parse` is a static factory; `Simplify` and `Serialize` are member functions of the current object. `Expression::Simplify(expr)` is not provided as an interface.

3. Binding:

```cpp
struct SymbolicBinding {
    ExprAttr key;
    mlir::Value value;
};
using SymbolBindingMap = llvm::MapVector<ExprAttr, mlir::Value>;
```

Uses stable insertion order; conflicting bindings return errors.

4. Materializer (an AFIRSymbolic internal interface):

```cpp
FailureOr<Value> materializeSymbolicExpr(
    OpBuilder &builder, Location loc, ExprAttr expr,
    const SymbolBindingMap &bindings);
```

If the materializer needs to reuse parsed expressions, the owning pass completes it internally, without exposing cache/session parameters to callers.

5. New interface from canonical string to attribute:

```cpp
FailureOr<ExprAttr> makeExprAttr(MLIRContext *ctx,
                                StringRef canonicalExpression);
```

Neither this interface nor its header contains `af::Expression`. During migration, `ScheduleToAfir.cpp` still needs to read legacy objects because of the existing field types of `FusedScheduledResult`, but is only allowed to execute `Simplify().Serialize()` inside that translation unit and then call `makeExprAttr` immediately; adapter functions receiving `af::Expression` must not be declared in public headers or new targets. After the upstream ScheduleResult migration completes, this legacy dependency inside the translation unit is deleted directly.

6. Passes:

```text
afir-simplify-symbolic
afir-materialize-symbolic
afir-verify-symbolic-safety
afir-lower-symbolic
afir-verify-no-symbolic-eval
```

Pass timing dependencies:

```text
verify/binding collection
  -> simplify (optional, explicit)
  -> materialize (consumers already exist)
  -> canonicalize/CSE
  -> verify-symbolic-safety
  -> lower-symbolic
  -> verify-no-symbolic-eval
  -> EmitC/AscendC translation
```

`lower-symbolic` must be before the final backend translation, because the backend knows neither SymEngine nor symbolic_eval; this order needs comments and tests at pipeline construction.

### API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | ExprAttr grammar, numeric profiles, pass timing, and fallback need review |
| API description | Whether supplementary documentation is needed | Yes | Dialect documentation, pass documentation, and migration notes |
| API compatibility | Whether behavior is compatible | Yes | Cross-checks of legacy Expression numerics, strings, and the StaticCheck three states |
| API compatibility | Whether ABI/API is compatible | Yes | The public C++/Python/tiling ABI is not changed; internal MLIR schemas are added |
| API constraints | Whether violations are reported clearly | Yes | invalid syntax, unbound symbol, div0, unsupported node, complexity limit |
| API testing | Whether independent API cases are needed | Yes | Core, attr, materializer, and passes each have independent UTs |

## Software Design

### Key Data Structures

#### ExprAttr

Immutable, MLIRContext uniqued, holding only `StringAttr value`, with no third-party objects.

#### mlir::afir::Expression

The PIMPL internally holds only the SymEngine immutable tree, containing no `af::Expression`/ExpressionImpl. The parsed `Expression` lives only during the current pass or explicit local algorithms, and must not be placed into Operation attributes, Module global maps, or static objects.

#### SymbolBindingMap

Binds canonical sub-expressions to SSA Values. The key may be a leaf symbol or a complete dimension expression; the same key binds only one Value. The Value must dominate the materialization insertion point.

Before creating `afir.symbolic_eval`, the materializer replaces the actually used binding keys with reserved placeholders and arranges the operands by placeholder order. `SymbolBindingMap` itself does not enter the IR and is not kept across passes.

#### SymbolicConstraintSet

This is an internal data structure of the AFIRSymbolic pass, not part of the `Expression` public API.

The pass may internally collect explicit constraints:

- ShapeEnv guards/asserts (already frozen as typed metadata, with standard `cf.assert`/`scf.if` at runtime);
- SSA ValueBounds/Presburger provable facts;
- divisor positive;
- nonnegative Shape;
- known equalities/substitutions.

Phase 1 introduces no hybrid solver of ValueBounds/Presburger with SymEngine, keeping only the legacy prove/`StaticCheck*` `True/False/Unknown` semantics and completing the corpus cross-check; `afir-verify-symbolic-safety` consumes only explicit constraints, without reading TLS. Hybrid proof is a later enhancement, whose query scope should remain limited and not evolve into a general solver.

### Key Technologies/Algorithms

#### Canonical identity

The stable identity of an expression is:

```text
#afir.expr canonical StringAttr value
```

The SymEngine hash is not used as a persistent ID. Hashes may serve only as acceleration in current-process containers, and conflicts must be resolved with full equality.

#### Binding resolution

The binding lookup order:

1. Complete expression exact match;
2. leaf symbol match;
3. Recursively materialize children;
4. unresolved symbol failure.

This way, when `%dim` represents `(100 + s0)`, `%dim` can be reused directly, without wrongly inverting to get `s0`.

#### Complexity control

Named constant limits are checked before parser/simplify:

- serialized bytes;
- AST depth;
- node count;
- free symbol count;
- substitute entry count.

Concrete defaults are determined per ATT corpus P99 sizes before implementation and written into centralized constants; magic numbers must not be scattered. Exceeding returns ResourceExhausted/Failure, without truncating expressions.

`expand + simplify` may be triggered only by explicit `Expression::Simplify()` calls; the batch pass only batch-calls that member function, and the verifier does not call it. If the SymEngine API cannot provide an interruptible budget, Phase 1 reduces risk through input complexity limits and no automatic expand; oversized expressions keep the legacy fallback.

#### Thread model

- Each pass/thread independently holds local `Expression` handles and an optional cache;
- Immutable ExprAttr can be read across threads;
- `mlir::afir::Expression` wraps only the immutable SymEngine tree, and pass-local maps are not shared across threads;
- The ShapeEnv TLS is neither set nor depended on;
- Calling `af::Expression` in MLIR core/passes is forbidden; the ShapeEnv TLS exists only before the legacy bridge freeze.

### Flow Design

#### Main Flow

```text
legacy Expression
  -> legacy bridge freezes ShapeEnv and serializes
  -> ExprAttr + bindings + guards
  -> AFIR dump/pass pipeline
  -> ATT/Codegen consumer requests value
  -> materializeSymbolicExpr
  -> symbolic_eval or native SSA
  -> canonicalize/CSE
  -> lower-symbolic
  -> verify no remaining symbolic_eval
  -> Host Tiling/EmitC/AscendC
```

#### Exception Flow

```text
invalid/corrupt expression
  -> verifier failure

unbound dynamic symbol
  -> materialization failure with symbol and owner

unsupported exact integer Pow/Log
  -> candidate unsupported
  -> compare returns legacy; on returns failure

divisor not proven positive
  -> emit explicit guard if policy permits
  -> otherwise failure

complexity limit exceeded/SymEngine exception
  -> no partial rewrite
  -> fail current pass/candidate
```

#### Rollback/Cleanup Flow

- Passes use rewriter transactions/construct-then-replace, leaving no half-materialized IR on failure;
- The `Expression` PIMPL and pass-local containers release SymEngine trees automatically through RAII;
- The Module continues to be managed by `OwningOpRef`;
- Dump files are produced only under explicit switches and in ignored directories;
- `ENABLE_AUTOFUSE_MLIR=OFF` is the complete build rollback path;
- compare mode keeps the legacy result as the behavioral rollback path.

#### Implementation Milestones

| Milestone | Scope | Completion gate |
|---|---|---|
| M0: Behavioral baseline | Collect the expression corpus from ATT/bridge, recording serialize/simplify/freeSymbols/substitute/prove results | The corpus is repeatable, covering dynamic Shapes, perf, workspace, Pow/Log, and guards |
| M1: Symbolic infrastructure | AFIRSymbolicCore, ExprAttr, verifier, roundtrip, atomic switch of the three arrays | The MLIR target does not link `aihac_symbolizer_af`; the typed attr passes the legacy corpus cross-check |
| M2: Bridge freeze | ShapeEnv replacements/sources/guards and the input dim and tilingdata field mappings written into IR, with the bridge outputting typed attrs | Bindings, constraints, and results remain consistent after clearing TLS and dump/reload |
| M3: Integer materialization | Bindings, symbolic_eval, Add/Mul/ceildiv/mod/max/min/boolean lowering, and safety checks | Representative repeats/stride/workspace/tilingdata cases have no remaining symbolic_eval, with consistent numerics and the safety pass passing |
| M4: ATT extension | perf f64, Ternary, more substitute/prove, and Host Tiling consumer integration | The ATT dynamic Shape and static Shape tiling field cross-checks pass |
| M5: Wrap-up | Remove production StringAttr generation and useless compatibility branches | on/compare, E2E, package, and performance gates pass, with an inventory of the legacy fallback scope |

Each milestone is independently rollback-able; rewriting the ATT solver while M1/M2 have not passed the cross-check is not allowed.

### Changes to Submodules

| Directory | Change |
|---|---|
| `mlir/symbolic/Core` | Adds the `AFIRSymbolicCore` target and `mlir::afir::Expression`, directly depending on SymEngine, carrying the AFIR-side and long-term unique compatibility parser/printer, without MLIR headers |
| `mlir/dialect/AFIR/Core` | Adds the minimal ExprAttr and `afir.symbolic_eval`; repeat/stride arrays tightened to `ExprAttr`; `AFIRDialect` depends on `AFIRSymbolicCore` for the verifier |
| `mlir/symbolic/` | Adds the AFIRSymbolic pass support, bindings, materializer, and lowering internal implementations, depending on `AFIRDialect` and `AFIRSymbolicCore`; no public session/context/service types are added |
| `mlir/bridge/ScheduleToAfir` | Freezes ShapeEnv, outputs typed attrs, symbol sources, and guards/asserts |
| `mlir/bridge/AfirBuilder` | Constructs canonical strings into ExprAttr; atomically migrates the generation inputs of in-repo demos |
| `mlir/conversion/` | Adds the lowering of symbolic_eval to index/arith/math/scf |
| `mlir/tools/af-opt` | Registers symbolic passes and links AFIRSymbolic |
| `mlir/test` | Adds attr/Core/materializer/pass/roundtrip/legacy cross-checks |
| `graph_metadef/graph/expression` | Unchanged in Phase 1, serving as the corpus cross-check oracle; must not become a dependency of new MLIR targets, and the duplicated parser/printer is deleted after the legacy path retires |
| `CMakeLists.txt`/`mlir/CMakeLists.txt` | Establishes the one-way dependencies `AFIRSymbolicCore -> symengine`, `AFIRDialect -> AFIRSymbolicCore`, and `AFIRSymbolic -> AFIRDialect + AFIRSymbolicCore`, keeping the switch and offline dependencies |
| `att/` | Not refactored in Phase 1; serves only as the cross-check oracle, with Host Tiling gradually consuming typed attrs later |

### Error Handling

#### System Errors

- Exceptions of SymEngine parser/simplify/detail operations: caught and converted into MLIR errors, with exceptions not allowed through pass boundaries; `Serialize()` handles only validated supported nodes;
- MLIR attribute/Operation creation failures: return failure, with the original IR not replaced;
- Dump file failures: affect only explicit dumps, without swallowing the main pipeline status;
- Shared library loading/missing symbols: fail explicitly at build or tool startup, not deferred to kernel runtime.

#### API Errors

Diagnostics contain at least:

- The expression canonical string or a bounded summary;
- The owning op/function;
- The owning field/result type;
- The unresolved symbol or unsupported node;
- The failed stage (parse/simplify/bind/materialize/lower/prove);
- plan/stage/template coordinates (when available).

Recording massive full expressions into default INFO logs is forbidden; long expressions are truncated by a unified length in errors, keeping the hash/position for locating.

## Security Check

| Red line | Design measures |
|---|---|
| Sensitive information/public network addresses | Expressions allow only mathematical symbols; documents and tests add no real accounts, addresses, or tokens |
| External inputs as indexes/lengths | attr size, FreeSymbols, arg/dim, operand counts, and stage/template are validated before use |
| Integer overflow/reversal/division by 0 | size/workspace/stride use checked arithmetic; div/mod/ceildiv require non-zero/positive divisors |
| Resource lifecycles | Expression PIMPL, pass-local containers, and OwningOpRef use RAII; no cross-pass Value/Operation pointers are stored |
| Memory allocation | The complexity limit is checked before parser/simplify; exceeding fails, without allocating unvalidated large objects |
| Undefined behavior | No dependence on pointer cast identity, evaluation order, signed overflow, or unclear division semantics |
| ABI/API | The public Expression/FusedScheduledResult/CodegenResult/tiling layout is not changed |
| Graph rewrite equivalence | Numerics are cross-checked before and after materialize/lower; failures leave no partial replacements |
| Pass timing | lower-symbolic must be earlier than backend translation, explicitly |
| Graph rewrite determinism | canonical string, explicit eval placeholder/operand order, and MapVector; unordered/pointer orders are not used |
| High-frequency logs | No per-expression INFO by default; statistics aggregate into debug/remark |
| Runtime/AscendC lifecycles | No runtime APIs are added; generated code continues to follow the size, workspace, and synchronization constraints |
| Non-open interfaces | Non-open runtime is not called; SymEngine is only a compile-time third-party dependency |
| Cross-SO static destruction | Global SymEngine caches/singletons are forbidden; Expression and pass-local caches have explicit lifecycles |

## Compatibility Check

- `ENABLE_AUTOFUSE_MLIR=OFF`: the current legacy build and execution are fully kept;
- legacy `af::Expression` API/ABI: the class layout and the semantics of published methods are not changed; only the legacy bridge/legacy ATT may continue depending on it;
- AFIR text: the three expression arrays use the in-repo atomic switch; legacy text needing long-term compatibility must be converted by an independent upgrade step before the TableGen tightening, not relying on passes after tightening;
- SymEngine upgrades: must not automatically change the ExprAttr canonical grammar, requiring explicit upgrades after corpus cross-checks; if old and new grammars need to coexist, add a Module/Dialect-level format version and a compatibility parser first;
- Python/C++: entry signatures and return structures are not changed;
- tiling/kernel ABI: fields, alignment, symbols, and installation paths are not changed;
- Packaging: the new MLIR compilation tools link SymEngine through AFIRSymbolicCore, not through `aihac_symbolizer_af`; the default run package continues excluding `af-opt` and MLIR tools, and if a development tool package is added later, its dependency closure is validated separately;
- Offline builds: the existing third-party cache continues to be used, with no new runtime downloads;
- Legacy models: as long as legacy AFIR expression array text is not persisted, entries and public model formats stay compatible; parsing legacy `.mlir` text directly after the typed array is tightened is not promised, with in-repo files upgraded atomically in the same change; if external legacy `.mlir` must stay compatible long-term, adopt the two-phase route of Section 8 first.

## Test Design

### Test Boundary

Inputs:

- Constants, single symbols, repeated symbols;
- Add/Sub/Mul/Div/Mod/Ceiling/Floor/Max/Min/Abs;
- Rational, double, Pow, Log;
- bool relations and logical ops;
- Static Shapes and dynamic `s0/s1/s2`;
- Complete dimension expression bindings like `(100 + s0)`;
- ShapeEnv replacements, guards, asserts;
- invalid syntax, non-canonical strings, unbound symbols;
- div0, negative values, overflow boundaries;
- complexity limit;
- Multiple threads processing multiple Modules in parallel.

Outputs:

- Attribute roundtrip fully identical;
- FreeSymbols stably sorted;
- legacy `af::Expression` and `mlir::afir::Expression` simplify/substitute/evaluate consistent;
- Materialized SSA numerics consistent;
- Results consistent after dump/reload, needing neither caches nor ShapeEnv;
- The final pipeline has no `afir.symbolic_eval`;
- package/runtime artifacts contain no extra SymEngine runtime calls.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Attribute | `#afir.expr<"...">` parse/print/bytecode, invalid/non-canonical | MLIR parser + FileCheck/gTest | UT |
| Core grammar | legacy uppercase/special functions vs the SymEngine lowercase parser differences | compatibility parser golden | UT |
| Service | simplify/replace/freeSymbols/constant/prove | Cross-checking the new core against legacy `af::Expression` results without link dependency | UT |
| Dependency | AFIR/af-opt containing no `af::Expression`/`aihac_symbolizer_af` | include/link dependency check | UT/ST |
| ShapeEnv | replacement/guard/source freeze | Bridge before/after comparison with TLS cleared | UT |
| Binding | leaf/exact-expression/input-dim/tilingdata/unbound/conflict/dominance | Small func fixture, validating reconstruction after dump/reload | UT |
| Materialize | constants, dynamic Shapes, ceildiv, max/min, boolean | Run the interpretation/check SSA | UT |
| Safety | divisor/domain/overflow, guard dominance, Unknown fallback | safety pass + control-flow FileCheck | UT/ST |
| Lowering | symbolic_eval fully eliminated | `af-opt` + FileCheck | UT |
| Exception | invalid, div0, overflow, complexity, unsupported | Check failure and diagnostics | UT |
| Roundtrip | dump → af-opt in a new process → reload | Compare canonical IR and results | ST |
| Determinism | Repeated runs and different thread orders | Compare IR/hash/generated code | UT/ST |
| ATT cross-check | repeats/stride/workspace/perf corpus | legacy vs MLIR numeric/three-state comparison | ST |
| Codegen | Host Tiling/EmitC/AscendC | Compile and compare tiling fields | ST/E2E |
| Performance | unique expr, parse, simplify, duration, RSS | benchmark/statistics remark | Benchmark |
| Compatibility | Atomic switch of the three arrays, MLIR off/on/compare | Pipeline routing validation | UT/ST |
| Build packaging | Incremental, offline, run package dependency closure | build/package/ldd/readelf | ST |

### Test Commands

Execute after implementation, with all builds limited to `-j 8`:

```bash
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
sh build.sh --pkg -j 8
```

The MLIR-specific lit tests should include:

```bash
cmake --build build --target check-autofuse-mlir -j 8
```

The concrete build directory follows the current environment configuration.

## Acceptance Criteria

- [x] AFIR has added the minimal `ExprAttr(StringAttr value)`, printed as `#afir.expr<"...">`, storing no SymEngine/Expression pointers in the attribute;
- [x] `ExprAttr` stores neither `kind` nor `symbols`; type semantics are carried by the owning field/result type, and FreeSymbols are computed on demand by Support detail APIs;
- [x] Currently a single grammar is used, with no format stored in each Attr; if multi-version coexistence is needed later, a Module/Dialect-level format version is added then;
- [x] The `AscTensorGroupsAttr.repeats/strides/vectorized_strides` accessors have changed to `ArrayRef<ExprAttr>`;
- [x] `AscTensorGroupsArrayAttr::constBuilderCall` and explicit builder calls synchronously use `ArrayRef<ExprAttr>`;
- [x] The bridge, AfirBuilder, demos, and tests have stopped writing `StringAttr` into the three expression arrays;
- [x] Invalid/non-canonical `ExprAttr` fails explicitly at parse/verifier stages;
- [ ] ShapeEnv TLS is cleared after the bridge, and parse/simplify/materialize results stay unchanged after dump/reload;
- [ ] Input Shape symbols, axis/size expressions, and tilingdata fields such as `tile_size` all have stable source mappings; consumed expressions contain no unresolved free symbols;
- [ ] The IR schema of bindings, compile-time constraints, and runtime `cf.assert`/`scf.if` control flow is defined, reconstructable after dump/reload, without depending on C++ maps or TLS;
- [x] `afir.shape_guards`, `afir.shape_asserts`, and `afir.var_relations` have been written as AFIR semantic attributes; scheduling/diagnostic/plan metadata now belongs to `afir.*`, and backend attributes belong to `ascendc.*`;
- [x] A complete expression can be bound directly as a `SymbolBindingMap` key, and the materializer does not wrongly degrade it to a single leaf symbol;
- [x] Metadata such as repeats does not automatically generate SSA; only actually calling `materializeSymbolicExpr` creates used `afir.symbolic_eval` on demand;
- [x] The planned `AFIRSymbolicCore` is renamed to `AFIRSymbolicSupport` at implementation; the core type is `mlir::afir::Expression`, and public headers contain no MLIR headers;
- [x] The actual dependency direction is `AFIRSymbolicSupport → AFIRDialect → AFIRTransforms`, with no link cycles;
- [x] `AFIRDialect`, `AFIRTransforms`, and `af-opt` contain no `graph/symbolizer/symbolic.h` and do not directly link `aihac_symbolizer_af`;
- [x] The new public headers and the three AFIR targets do not use `af::Expression`; the legacy expression-to-string adaptation is restricted to `ScheduleToAfir.cpp`;
- [x] The legacy canonical grammar constructs SymEngine nodes through the compatibility parser, without handing raw strings directly to `SymEngine::parse`;
- [x] The planned `AFIRSymbolic` has converged into `AFIRTransforms`; passes use SymEngine through `AFIRSymbolicSupport`, and the `ExprAttr` verifier calls only parse/canonical capabilities;
- [x] The current implementation has no process-level, global static, or cross-pass correctness caches;
- [x] The Phase 1 public expression API has only `Expression::Parse`, `expr.Simplify()`, and `expr.Serialize()`; no session/context/service is exposed;
- [x] FreeSymbols, Substitute, Evaluate, Prove, and node traversal stay in `SymbolicExpressionDetail.h`, not promoted to public APIs;
- [x] The `__arg0 ... __argN-1` placeholder namespace is isolated from user symbols, with collision failure tests;
- [x] `afir-verify-symbolic-safety` is a mandatory precondition of `afir-lower-symbolic`; when divisor/domain/overflow cannot be proven, the pass fails and dangerous arithmetic is not emitted;
- [ ] No `afir.symbolic_eval` exists before the official backend translation; `afir-verify-no-symbolic-eval` is implemented but not yet integrated into the unfinished official backend pipeline;
- [x] Index division, mod, ceildiv, overflow, and positivity preconditions have proof attributes or conservative failure paths; runtime guards still belong to the later complete ShapeEnv scheme;
- [x] Pow/Log exact integers do no unproven lowering;
- [ ] The serialize, simplify, substitute, constant-eval, and three-state cross-checks of the legacy and MLIR expression corpora pass;
- [ ] The same IR gives deterministic results in in-process, dump/reload, and multi-threaded tests;
- [x] `ENABLE_AUTOFUSE_MLIR=OFF`, the public ABI, tiling data, kernel entry, and Python returns are unchanged; the current MLIR bridge provides only the environment-variable-controlled debug dump;
- [ ] MLIR UTs, Autofuse framework UTs, E2E, and package validation pass;
- [ ] Compilation duration/RSS is approximately linear in the unique expression scale, with no quadratic growth caused by repeated repeats;
- [ ] The compiler-side Host Tiling generation pass may use SymEngine; the generated host tiling code can complete equivalent computation with dynamic Shapes as input, but the host/kernel/runtime artifacts do not link or call SymEngine.

# Final Conclusion

This design continues using SymEngine, but only at compile time:

```text
IR persistence: ExprAttr(StringAttr)
AFIR symbolic Core: mlir::afir::Expression -> SymEngine
MLIR pass support: AFIRSymbolic (not depending on af::Expression)
Dynamic value identity: SSA + SymbolBindingMap
First real use: afir.symbolic_eval
Final executable expression: index/arith/math/scf/EmitC/AscendC
```

`repeats` without consumers stores only the typed attribute. SSA is materialized when ATT or Codegen uses it. Passes do not pass
SymEngine objects between each other, and do not depend on function-level or process-level caches.

The Host Tiling Module may use `mlir::afir::Expression` in the compiler pipeline for simplification, substitution, and proofs, but must lower into
ordinary SSA, control flow, or EmitC before entering final artifacts. Dynamic Shapes enter at runtime as ordinary computation inputs, so the final artifacts do not link SymEngine
and can still compute dynamic expressions.

This keeps the simplify, Replace, FreeSymbols, Pow/Log, and fraction capabilities ATT needs, while letting MLIR IR be independently
dumped/reloaded, validated, processed in parallel, and progressively lowered, no longer depending on legacy implicit state.
