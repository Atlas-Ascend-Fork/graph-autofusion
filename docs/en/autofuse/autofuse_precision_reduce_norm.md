# Precision Difference Analysis for Automatic Fusion Segments Containing reduce/norm

> Related Document: [Automatic Fusion Precision Consistency Explanation](./autofuse_precision_consistency.md)

## 1. Background

In general, there is no difference in computation logic between automatic fusion (AutoFuse, referred to as AF below) and single operators, so there is no precision error, and precision verification can be performed by means of strict binary comparison.

Two exceptions require attention:

- **AF actively promotes precision**: When an operator involves floating-point types and AF actively promotes precision, differences from the single operator may still exist. In this case, the precision of AF is better than that of the single operator.
- **Reduction operations are involved**: When a segment contains reduction operations such as reduce/norm, unavoidable slight differences remain in the results even if AF has no precision promotion difference compared with the single operator. In this case, if binary comparison is used for precision verification, the result is bound to be failed.

---

## 2. Error Principle

Floating-point numbers are an inexact numerical representation. Affected by factors such as mantissa truncation and large values absorbing small values, floating-point addition does not satisfy associativity:

```text
A + B + C is not always exactly equal to A + (B + C)
```

For reduction operations, slight differences are unavoidable in both of the following cases:

| Scenario | Source of slight differences |
| --- | --- |
| The reduction axis (R axis) is large, and AF needs to compute the R axis in multiple tiles | It is impossible to guarantee that the tiling is exactly the same as that of other execution paths (such as single operators) |
| The R axis is small and can be fully loaded | The invoked `AscendC` API cannot guarantee that it is exactly the same as the internal implementation of the single operator |

**Conclusion: As long as the computation process is not exactly the same, slight differences theoretically must exist.**

---

## 3. Analysis Prerequisites

The analysis method in this document applies only to cases that satisfy all of the following four conditions. If any condition is not satisfied, a real precision problem exists and should be handled as a real precision problem.

| No. | Condition | Description |
| --- | --- | --- |
| 1 | Analysis object | Whole-network models, network segments, or test cases with AF enabled |
| 2 | Hardware generation | Atlas A2 series products, Atlas A3 series products, and Ascend 950PR&950DT series products are involved |
| 3 | Operator type | `reduce_sum`, `reduce_mean`, and `reduce_prod`. Most norm operators are also lowered into combinations of `reduce_sum`/`reduce_mean` |
| 4 | Data type | bf16, fp16, and fp32 |

---

## 4. Precision Difference Analysis Method

### 4.1 Analysis Flow

1. Judge the error magnitude: whether the error is large enough to be directly determined as a real precision problem.
2. Three-way comparison: confirm whether AF or the single operator has higher precision.
3. Confirm the analysis prerequisites: whether all four conditions in Section 3 are satisfied.
4. Locate the error source: distinguish random precision errors from fixed precision errors, and confirm them by using the corresponding verification method.

### 4.2 Judging the Error Magnitude

If the error is visibly very large (usually a relative error greater than 100%), a real precision problem must exist, and there is no need to spend time on subsequent confirmation.

### 4.3 Three-Way Comparison to Confirm Which Has Higher Precision

When a segment or network containing reduce/norm fails precision comparison, the first thing to confirm is which one has higher precision. The three-way comparison is usually used:

1. Take the execution result of a precision-promoted computation as the golden (usually the CPU execution result).
2. Compare the precision errors of AF and other execution paths relative to the golden in turn.
3. Whichever is closer to the golden has higher precision.

### 4.4 Locating the Error Source

Taking the precision error of AF compared with the single operator as an example, slight differences in the precision of reduction operations fall into two categories:

| Error type | Cause | Nature | Verification method |
| --- | --- | --- | --- |
| Random precision error | Randomness of input data | Normal error, not a problem | Verification method A |
| Fixed precision error | Precision error elimination means actively applied by the single operator (mean scaling, binary accumulation) | Capability difference from the single operator, to be filled in later | Verification methods B and C |

#### Random Precision Error

**Cause**: It is brought by the randomness of input data. Different input data have different levels of friendliness to the tiling approaches of AF and the single operator.

**Verification method A**: Use the three-way comparison and change the input data to run multiple times. If sometimes AF has higher precision and sometimes the single operator has higher precision, it is a random precision error, not a problem.

#### Fixed Precision Error

**Cause**: It is brought by the precision error elimination means actively applied by the single operator. Currently known means include mean scaling and binary accumulation.

**(1) Mean scaling**

- **Mechanism**: For some norm operators, the single operator assumes that the input data are uniformly distributed, and therefore first enlarges the data involved in the `x - mean` computation and shrinks it after the computation. That is, it assumes that each data element becomes a very small value after subtracting their mean.
- **Verification method B**: Change the input data to a normal distribution and compare again.

**(2) Binary accumulation**

- **Applicable generation**: The binary accumulation difference only involves Ascend 950PR&950DT series products, not Atlas A3 series products.
- **Verification method C**: When the results measured by verification methods A and B are always slightly worse than those of the single operator (the error of a single-reduce segment is at the 0.001% level), it can basically be confirmed that the difference is caused by binary accumulation.
- **Follow-up plan**: On Ascend 950PR&950DT series products, the multi-round accumulation of Sum / Mean / Prod in Autofuse now uses binary accumulation (carry merge); see [Reduce Operator](./design/features/reduce.md). Because its summation tree is not identical to that of the single operator, the difference changes from "always slightly worse than the single operator" to a small difference in a random direction, which can be handled as a random precision error.

---

## 5. Precision Issues in Whole-Network Scenarios

### 5.1 Difficulties

- The network may contain operations that amplify errors (such as hf32 of matmul), and the final "precision error" magnitude may even be higher than 1%.
- The input data of the target segment cannot be controlled freely, so the above verification methods are difficult to use for confirming precision errors existing in the network.

### 5.2 Handling Suggestions

1. **Preferably find a reproducing segment**, and then analyze it by using the method in Section 4.
2. **When reproduction is difficult, refer to empirical values**: In terms of error type and error result, this type of error is reflected only when the R axis is at the K level (on the order of thousands).
3. **Change the approach and evaluate the sensitivity of the network to the error**: Confirm whether the network is really sensitive to errors of this level.
   - If the network is sensitive even to errors at the level of normal "random precision errors", that is quite abnormal. The network may have fallen into an overfitting state and lost the flexibility for subsequent evolution.
   - The basis is: even the single operator itself cannot guarantee binary-consistent precision results between different generations such as Atlas A3 series products and Ascend 950PR&950DT series products.
