/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dialect/AFIR/Transforms/Symbolic/SymbolicTransformDetail.h"

#include <limits>
#include <string>

#include "dialect/AFIR/Support/SymbolicExpression.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::afir {
namespace {

using detail::ExpressionNode;
using detail::getPlaceholderIndex;
using detail::isInverse;
using detail::kMaxSymbolicPowExponent;
using detail::NodeKind;
using detail::parseBoolean;
using detail::parseInteger;

bool multiplyInto(int64_t lhs, int64_t rhs, int64_t &result) {
  return !__builtin_mul_overflow(lhs, rhs, &result);
}

// 二元节点的操作数个数：SC 规则 G.CNS.02 不允许判据里直接写字面常量。
constexpr size_t kBinaryArity = 2;
// 奇偶判断的模数：负号个数为奇数才是整体为负。
constexpr size_t kSignParity = 2;

// 负的整数系数：SymEngine 把 `a - b` 规范成 `Add(a, Mul(-1, b))`，`a - 5` 规范成
// `Add(a, -5)`，负号只以"负整数常量"的形式出现在树里。
bool isNegativeInteger(const ExpressionNode &node) {
  if (node.kind != NodeKind::Integer) {
    return false;
  }
  FailureOr<int64_t> value = parseInteger(node);
  return succeeded(value) && *value < 0;
}

bool negativeIntegerMagnitude(const ExpressionNode &node, int64_t &magnitude) {
  FailureOr<int64_t> value = parseInteger(node);
  if (failed(value) || *value >= 0 || *value == std::numeric_limits<int64_t>::min()) {
    return false;
  }
  magnitude = -*value;
  return true;
}

// 表达式里是否出现减法。规范化之后减法没有独立节点，只表现为负整数常量或负的
// Rational 分子。
bool isNonNegativeByConstruction(const ExpressionNode &node);
bool isCeilDivIdiom(const ExpressionNode &product);
bool productIsWhollyNegative(const ExpressionNode &product);
bool rationalNumeratorIsNegative(const ExpressionNode &node);

// 全枚举（无兜底分支）：NodeKind 新增成员时编译报错，避免新形态静默漏判减法。
bool containsNegativeConstant(const ExpressionNode &node) {
  switch (node.kind) {
    case NodeKind::Integer:
      return isNegativeInteger(node);
    case NodeKind::Rational:
      if (node.arguments.size() != kBinaryArity) {
        return false;
      }
      return rationalNumeratorIsNegative(node);
    case NodeKind::Pow:
      // `x / y` 规范化成 `Mul(x, Pow(y, -1))`：指数 -1 是除法，不是减法。
      return !node.arguments.empty() && containsNegativeConstant(node.arguments.front());
    // 叶子或已显式处理的 kind：无子节点可藏负常量。
    case NodeKind::Real:
    case NodeKind::Boolean:
    case NodeKind::Symbol:
      return false;
    // 其余 kind：负号只可能藏在子孙的 Integer/Rational 里，递归检查。
    case NodeKind::Add:
    case NodeKind::Mul:
    case NodeKind::Max:
    case NodeKind::Min:
    case NodeKind::Mod:
    case NodeKind::Log:
    case NodeKind::Ceiling:
    case NodeKind::Floor:
    case NodeKind::Abs:
    case NodeKind::Equal:
    case NodeKind::NotEqual:
    case NodeKind::LessEqual:
    case NodeKind::LessThan:
    case NodeKind::LogicAnd:
    case NodeKind::LogicOr:
      return llvm::any_of(node.arguments, containsNegativeConstant);
  }
  llvm_unreachable("unhandled NodeKind in containsNegativeConstant");
}

// Rational 字面量的分子是否为负；形态不完整时判否（由通用守卫兜底）。
bool rationalNumeratorIsNegative(const ExpressionNode &node) {
  if (node.arguments.size() != kBinaryArity) {
    return false;
  }
  FailureOr<int64_t> numerator = parseInteger(node.arguments[0]);
  return succeeded(numerator) && *numerator < 0;
}

// 乘积的符号：恰好奇数个"负常数因子"（负 Integer，或分子为负的 Rational），
// 其余因子构造性非负 → 整个乘积恒为负。与 `collectMultiplyFactors` 折叠符号的口径一致
// （那边同样把负 Integer 与负 Rational 都折进 `factors.negative`），两种规范化形态
// （`-1 * x` 与 `Rational(-1,2) * x`）走同一判据。
bool productIsWhollyNegative(const ExpressionNode &product) {
  size_t negativeCount = 0;
  for (const ExpressionNode &factor : product.arguments) {
    if (isNegativeInteger(factor) || (factor.kind == NodeKind::Rational && rationalNumeratorIsNegative(factor))) {
      ++negativeCount;
      continue;
    }
    if (!isNonNegativeByConstruction(factor)) {
      return false;
    }
  }
  return negativeCount % kSignParity == 1;
}

// 整体为负的表达式：`Floor/Ceiling(x)` 剥掉取整后是负常数或负乘积，或裸的负常数/负乘积。
// 负号在最外层、没有 Add 项兜底，值恒为负。生产侧不会造这种尺寸表达式（ATT 的构造全部以
// 正数为目标），它一旦出现且还带着非负声明，就是声明与事实自相矛盾——门禁拒掉并报出来，
// 而不是下降成静默的回绕值。
bool isWhollyNegativeScaling(const ExpressionNode &node) {
  const ExpressionNode *root = &node;
  if ((node.kind == NodeKind::Floor || node.kind == NodeKind::Ceiling) && node.arguments.size() == 1) {
    root = &node.arguments.front();
  }
  if (isNegativeInteger(*root)) {
    return true;
  }
  if (root->kind == NodeKind::Rational && rationalNumeratorIsNegative(*root)) {
    return true;
  }
  if (root->kind == NodeKind::Mul) {
    return productIsWhollyNegative(*root);
  }
  // `Add` 形态：`-(a + 1)` 规范成 `Add(-1, Mul(-1, a))`，各项都整体为负时整体为负。
  // 只要有一项不是（如 `a - b` 里的 `a`），就说明负号可能被抵消，保守判否。
  if (root->kind == NodeKind::Add) {
    return !root->arguments.empty() && llvm::all_of(root->arguments, isWhollyNegativeScaling);
  }
  return false;
}

bool sameExpressionNode(const ExpressionNode &lhs, const ExpressionNode &rhs) {
  if (lhs.kind != rhs.kind || lhs.value != rhs.value || lhs.arguments.size() != rhs.arguments.size()) {
    return false;
  }
  for (size_t index = 0; index < lhs.arguments.size(); ++index) {
    if (!sameExpressionNode(lhs.arguments[index], rhs.arguments[index])) {
      return false;
    }
  }
  return true;
}

// ATT 的 ceil 惯用法：`(x + d - 1) / d` 向上取整。分子是 `Add(..., -1, d, ...)`，
// 其余项非负、且其中一项就是分母——这等价于 `ceil(x / d) >= 0`，不该被当成"可能为负的减法"。
// 分子项是否是分母的非负整数倍（`2 * d`、`d * 2`；SymEngine 也可能保留 `Mul(2, d)`）。
// `Floor(((2 * a) + -1) / a)` 是 ATT 对"偶数长度"的 ceil 惯用法变体：等价 `ceil(2a/a) = 2`。
bool isDenominatorMultiple(const ExpressionNode &term, const ExpressionNode &denominator) {
  if (term.kind != NodeKind::Mul || term.arguments.size() < kBinaryArity) {
    return false;
  }
  bool sawDenominator = false;
  int64_t coefficient = 1;
  for (const ExpressionNode &factor : term.arguments) {
    if (sameExpressionNode(factor, denominator)) {
      if (sawDenominator) {
        return false;
      }
      sawDenominator = true;
      continue;
    }
    if (factor.kind == NodeKind::Integer) {
      FailureOr<int64_t> value = parseInteger(factor);
      if (failed(value) || *value < 1) {
        return false;
      }
      coefficient *= *value;
      continue;
    }
    return false;
  }
  return sawDenominator && coefficient >= 1;
}

bool isCeilDivNumerator(const ExpressionNode &sum, const ExpressionNode &denominator) {
  if (sum.kind != NodeKind::Add) {
    return false;
  }
  bool sawMinusOne = false;
  bool sawDenominator = false;
  for (const ExpressionNode &term : sum.arguments) {
    if (term.kind == NodeKind::Integer) {
      FailureOr<int64_t> value = parseInteger(term);
      // 只接受恰好一个 -1；第二个 -1 或更小的常量都不是向上取整惯用法。
      if (failed(value) || *value < -1 || (*value == -1 && sawMinusOne)) {
        return false;
      }
      sawMinusOne = *value == -1 || sawMinusOne;
      continue;
    }
    if (sameExpressionNode(term, denominator) || isDenominatorMultiple(term, denominator)) {
      sawDenominator = true;
      continue;
    }
    if (!isNonNegativeByConstruction(term)) {
      return false;
    }
  }
  return sawMinusOne && sawDenominator;
}

// 取整节点（Floor/Ceiling）参数的非负性。参数是 `Mul` 时先试 ATT 的向上取整惯用法
// `Floor((x + d - 1) / d)`（等价 `ceil(x / d) >= 0`），不成立再回退到通用判定。
bool isRoundingNonNegative(const ExpressionNode &argument) {
  if (argument.kind == NodeKind::Mul && isCeilDivIdiom(argument)) {
    return true;
  }
  return isNonNegativeByConstruction(argument);
}

// `Mul(x, Pow(d, -1), ...)` 是否是 `((x + d - 1) / d)` 的规范化形态：
// 恰好一个倒数因子（分母）、恰好一个符号因子（分子）、其余是正 Rational。
bool isCeilDivIdiom(const ExpressionNode &product) {
  const ExpressionNode *denominator = nullptr;
  const ExpressionNode *numerator = nullptr;
  for (const ExpressionNode &factor : product.arguments) {
    if (isInverse(factor)) {
      if (denominator != nullptr) {
        return false;
      }
      denominator = &factor.arguments[0];
    } else if (factor.kind == NodeKind::Rational) {
      continue;
    } else if (numerator == nullptr) {
      numerator = &factor;
    } else {
      return false;
    }
  }
  return denominator != nullptr && numerator != nullptr && isCeilDivNumerator(*numerator, *denominator);
}

// `Rational(p, q)` 字面量非负：p >= 0 且 q > 0。
bool isNonNegativeRational(const ExpressionNode &node) {
  if (node.arguments.size() != kBinaryArity) {
    return false;
  }
  FailureOr<int64_t> numerator = parseInteger(node.arguments[0]);
  FailureOr<int64_t> denominator = parseInteger(node.arguments[1]);
  return succeeded(numerator) && succeeded(denominator) && *numerator >= 0 && *denominator > 0;
}

// 幂的非负性：`Pow(y, -1)` 是除法（看分母）；非负指数看底数；负指数不可下降、判否。
bool isNonNegativePow(const ExpressionNode &node) {
  if (node.arguments.size() != kBinaryArity) {
    return false;
  }
  // `x / y` 规范化成 `Mul(x, Pow(y, -1))`：倒数是除法不是取负，非负性只取决于分母。
  if (isInverse(node)) {
    return isNonNegativeByConstruction(node.arguments[0]);
  }
  FailureOr<int64_t> exponent = parseInteger(node.arguments[1]);
  return succeeded(exponent) && *exponent >= 0 && isNonNegativeByConstruction(node.arguments[0]);
}

// 构造性非负判定：只看"按定义一定非负"的形态，不做区间/关系推理。
// 减法结果不在这个集合里——它可能为负，而无符号算子会把负值当成超大正数。
bool isNonNegativeByConstruction(const ExpressionNode &node) {
  switch (node.kind) {
    case NodeKind::Integer: {
      FailureOr<int64_t> value = parseInteger(node);
      return succeeded(value) && *value >= 0;
    }
    case NodeKind::Rational:
      return isNonNegativeRational(node);
    case NodeKind::Symbol:
      return true;
    case NodeKind::Real:
    case NodeKind::Log:
      return false;
    case NodeKind::Floor:
    case NodeKind::Ceiling:
      if (node.arguments.size() != 1) {
        return false;
      }
      return isRoundingNonNegative(node.arguments.front());
    case NodeKind::Pow:
      return isNonNegativePow(node);
    // 全枚举（无 default）：NodeKind 新增成员时这里编译报错，避免新形态静默判"非负"。
    // 这些 kind 的非负性由子节点共同决定（负号只藏在 Integer/Rational 因子里）。
    case NodeKind::Add:
    case NodeKind::Mul:
    case NodeKind::Max:
    case NodeKind::Min:
    case NodeKind::Mod:
    case NodeKind::Abs:
    case NodeKind::Boolean:
    case NodeKind::Equal:
    case NodeKind::NotEqual:
    case NodeKind::LessEqual:
    case NodeKind::LessThan:
    case NodeKind::LogicAnd:
    case NodeKind::LogicOr:
      if (node.arguments.empty()) {
        return false;
      }
      return llvm::all_of(node.arguments, isNonNegativeByConstruction);
  }
  llvm_unreachable("unhandled NodeKind in isNonNegativeByConstruction");
}

FailureOr<Value> lowerBoolean(PatternRewriter &rewriter, Location location, const ExpressionNode &node) {
  FailureOr<bool> value = parseBoolean(node);
  if (failed(value)) {
    return failure();
  }
  return rewriter.create<arith::ConstantOp>(location, rewriter.getBoolAttr(*value)).getResult();
}

class IndexExpressionLowerer {
 public:
  IndexExpressionLowerer(PatternRewriter &rewriter, SymbolicEvalOp op)
      : rewriter_(rewriter), op_(op), location_(op.getLoc()) {}

  const std::string &failureReason() const {
    return failureReason_;
  }

  FailureOr<Value> lower(const ExpressionNode &node) {
    switch (node.kind) {
      case NodeKind::Integer:
        return lowerInteger(node);
      case NodeKind::Symbol:
        return lowerSymbol(node);
      case NodeKind::Add:
        return lowerAdd(node);
      case NodeKind::Mul:
        return lowerMultiply(node, false);
      case NodeKind::Pow:
        return lowerPow(node);
      case NodeKind::Max:
        return lowerOrdered<index::MaxUOp>(node, "unsigned maximum operand");
      case NodeKind::Min:
        return lowerOrdered<index::MinUOp>(node, "unsigned minimum operand");
      case NodeKind::Mod:
        return lowerRemainder(node);
      case NodeKind::Ceiling:
        return lowerRound(node, true);
      case NodeKind::Floor:
        return lowerRound(node, false);
      case NodeKind::Abs:
        return lowerAbsolute(node);
      case NodeKind::Equal:
      case NodeKind::NotEqual:
      case NodeKind::LessEqual:
      case NodeKind::LessThan:
        return lowerComparison(node);
      case NodeKind::LogicAnd:
      case NodeKind::LogicOr:
        return lowerLogic(node);
      case NodeKind::Boolean:
        return lowerBoolean(rewriter_, location_, node);
      default:
        return failure();
    }
  }

 private:
  FailureOr<Value> lowerInteger(const ExpressionNode &node) {
    FailureOr<int64_t> value = parseInteger(node);
    if (failed(value) || *value < 0) {
      return failure();
    }
    return rewriter_.create<arith::ConstantIndexOp>(location_, *value).getResult();
  }

  FailureOr<Value> lowerSymbol(const ExpressionNode &node) {
    FailureOr<unsigned> index = getPlaceholderIndex(node);
    if (failed(index) || *index >= op_.getInputs().size()) {
      return failure();
    }
    return op_.getInputs()[*index];
  }

  template <typename OpTy>
  FailureOr<Value> lowerBinary(const ExpressionNode &node) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<Value> lhs = lower(node.arguments[0]);
    FailureOr<Value> rhs = lower(node.arguments[1]);
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    return rewriter_.create<OpTy>(location_, *lhs, *rhs).getResult();
  }

  template <typename OpTy>
  FailureOr<Value> lowerNary(const ExpressionNode &node) {
    if (node.arguments.empty()) {
      return failure();
    }
    FailureOr<Value> result = lower(node.arguments.front());
    for (const ExpressionNode &argument : llvm::drop_begin(node.arguments)) {
      FailureOr<Value> rhs = lower(argument);
      if (failed(result) || failed(rhs)) {
        return failure();
      }
      result = rewriter_.create<OpTy>(location_, *result, *rhs).getResult();
    }
    return result;
  }

  template <typename OpTy>
  FailureOr<Value> lowerOrdered(const ExpressionNode &node, llvm::StringRef what) {
    if (!requireNonNegative(node, what)) {
      return failure();
    }
    return lowerNary<OpTy>(node);
  }

  FailureOr<Value> lowerRemainder(const ExpressionNode &node) {
    if (node.arguments.size() != kBinaryArity || !requireNonNegative(node, "unsigned remainder operand")) {
      return failure();
    }
    return lowerBinary<index::RemUOp>(node);
  }

  FailureOr<Value> lowerProduct(ArrayRef<const ExpressionNode *> arguments) {
    if (arguments.empty()) {
      return Value();
    }
    FailureOr<Value> result = lower(*arguments.front());
    if (failed(result)) {
      return failure();
    }
    for (const ExpressionNode *argument : llvm::drop_begin(arguments)) {
      FailureOr<Value> rhs = lower(*argument);
      if (failed(rhs)) {
        return failure();
      }
      result = rewriter_.create<index::MulOp>(location_, *result, *rhs).getResult();
    }
    return result;
  }

  LogicalResult foldRationalFactor(const ExpressionNode &argument, int64_t &constantNumerator,
                                   int64_t &constantDenominator, bool &negative) {
    if (argument.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<int64_t> numerator = parseInteger(argument.arguments[0]);
    FailureOr<int64_t> denominator = parseInteger(argument.arguments[1]);
    if (failed(numerator) || failed(denominator) || *denominator <= 0 ||
        *numerator == std::numeric_limits<int64_t>::min()) {
      return failure();
    }
    int64_t magnitude = *numerator < 0 ? -*numerator : *numerator;
    negative = (*numerator < 0) != negative;
    if (!multiplyInto(constantNumerator, magnitude, constantNumerator) ||
        !multiplyInto(constantDenominator, *denominator, constantDenominator)) {
      return failure();
    }
    return success();
  }

  struct MultiplyFactors {
    SmallVector<const ExpressionNode *> numerators;
    SmallVector<const ExpressionNode *> denominators;
    int64_t constantNumerator = 1;
    int64_t constantDenominator = 1;
    bool negative = false;
  };

  // 把乘法的常数因子（含负号）和符号因子分开：`Rational(-1, 2)` 折成
  // constantNumerator=1/constantDenominator=2 加 negative，`-3` 折成 3 加 negative。
  bool collectMultiplyFactors(const ExpressionNode &node, MultiplyFactors &factors) {
    for (const ExpressionNode &argument : node.arguments) {
      if (argument.kind == NodeKind::Rational) {
        if (failed(foldRationalFactor(argument, factors.constantNumerator, factors.constantDenominator,
                                      factors.negative))) {
          return false;
        }
      } else if (isInverse(argument)) {
        factors.denominators.push_back(&argument.arguments[0]);
      } else if (isNegativeInteger(argument)) {
        int64_t magnitude = 0;
        if (!negativeIntegerMagnitude(argument, magnitude) ||
            !multiplyInto(factors.constantNumerator, magnitude, factors.constantNumerator)) {
          noteFailure("negative integer coefficient overflows the index range");
          return false;
        }
        factors.negative = !factors.negative;
      } else {
        factors.numerators.push_back(&argument);
      }
    }
    return true;
  }

  // 符号因子乘积再乘上常数。`materializeUnit` 为假且没有符号因子、常数为 1 时返回空值，
  // 表示"没有这一项"（分母 1 不需要生成 divu）；分子必须物化，因此传 true。
  FailureOr<Value> lowerFactorProduct(ArrayRef<const ExpressionNode *> factors, int64_t constant,
                                      bool materializeUnit) {
    FailureOr<Value> product = lowerProduct(factors);
    if (failed(product)) {
      return failure();
    }
    Value value = *product;
    if (value && constant == 1) {
      return value;
    }
    if (!value && constant == 1 && !materializeUnit) {
      return Value();
    }
    Value constantValue = rewriter_.create<arith::ConstantIndexOp>(location_, constant).getResult();
    if (!value) {
      return constantValue;
    }
    return rewriter_.create<index::MulOp>(location_, value, constantValue).getResult();
  }

  FailureOr<Value> lowerMultiply(const ExpressionNode &node, bool ceilDivision) {
    MultiplyFactors factors;
    if (!collectMultiplyFactors(node, factors)) {
      return failure();
    }
    if (factors.numerators.empty() && factors.constantNumerator == 1 && factors.constantDenominator == 1) {
      return failure();
    }
    // 除法是无符号语义：操作数可能为负时不能生成 divu/ceildivu。纯环乘法（无分母）不生成
    // 除法，负的乘积由上层兜底——父节点是无符号算子时其守卫会拦，顶层由门禁标记声明非负。
    const bool hasDenominator = !factors.denominators.empty() || factors.constantDenominator != 1;
    if (hasDenominator) {
      // 分子除"构造性非负"外，还接受 ATT 的 ceil 惯用法 `(x + d - 1) / d`：它的数学值
      // 是 `ceil(x / d) >= 0`，但树里带一个 `-1`，构造性判据看不出来。
      for (const ExpressionNode *numerator : factors.numerators) {
        const bool ceilIdiom =
            factors.denominators.size() == 1 && isCeilDivNumerator(*numerator, *factors.denominators.front());
        if (!isNonNegativeByConstruction(*numerator) && !ceilIdiom) {
          noteFailure(
              "division numerator may be negative; unsigned index arithmetic requires a "
              "non-negative operand, so subtraction is only allowed inside +, - and *");
          return failure();
        }
      }
      if (!requireNonNegative(factors.denominators, "division denominator")) {
        return failure();
      }
    }
    FailureOr<Value> numerator = lowerFactorProduct(factors.numerators, factors.constantNumerator, true);
    if (failed(numerator)) {
      return failure();
    }
    FailureOr<Value> denominator = lowerFactorProduct(factors.denominators, factors.constantDenominator, false);
    if (failed(denominator)) {
      return failure();
    }
    // floor(-y) = -ceil(y)、ceil(-y) = -floor(y)：负系数翻转取整方向，负号在除法之后引入。
    const bool flipRounding = factors.negative;
    const bool useCeiling = flipRounding ? !ceilDivision : ceilDivision;
    Value magnitude = *numerator;
    if (*denominator) {
      magnitude = useCeiling ? rewriter_.create<index::CeilDivUOp>(location_, magnitude, *denominator).getResult()
                             : rewriter_.create<index::DivUOp>(location_, magnitude, *denominator).getResult();
    }
    if (!factors.negative) {
      return magnitude;
    }
    return rewriter_.create<index::SubOp>(location_, zeroIndex(), magnitude).getResult();
  }

  void noteFailure(llvm::StringRef reason) {
    if (failureReason_.empty()) {
      failureReason_ = reason.str();
    }
  }

  Value zeroIndex() {
    return rewriter_.create<arith::ConstantIndexOp>(location_, 0).getResult();
  }

  // 无符号算子（div/rem/min/max/cmp）的操作数必须构造性非负：减法结果可能为负，
  // 会被无符号语义读成超大正数，静默算出错误地址。
  bool requireNonNegative(ArrayRef<const ExpressionNode *> nodes, llvm::StringRef what) {
    for (const ExpressionNode *node : nodes) {
      if (isNonNegativeByConstruction(*node)) {
        continue;
      }
      noteFailure((what + " may be negative; unsigned index arithmetic requires a "
                          "non-negative operand, so subtraction is only allowed inside +, - and *")
                      .str());
      return false;
    }
    return true;
  }

  bool requireNonNegative(const ExpressionNode &node, llvm::StringRef what) {
    const ExpressionNode *nodes[] = {&node};
    return requireNonNegative(ArrayRef<const ExpressionNode *>(nodes), what);
  }

  // `Add` 的参数里可能直接挂着负整数常量（`a - 5` 规范化成 `Add(a, -5)`），
  // 这类项按"0 - 5"下降，其余参数照常下降。
  FailureOr<Value> lowerAddend(const ExpressionNode &node) {
    if (node.kind != NodeKind::Integer) {
      return lower(node);
    }
    FailureOr<int64_t> value = parseInteger(node);
    if (failed(value)) {
      return failure();
    }
    if (*value >= 0) {
      return rewriter_.create<arith::ConstantIndexOp>(location_, *value).getResult();
    }
    int64_t magnitude = 0;
    if (!negativeIntegerMagnitude(node, magnitude)) {
      return failure();
    }
    Value absolute = rewriter_.create<arith::ConstantIndexOp>(location_, magnitude).getResult();
    return rewriter_.create<index::SubOp>(location_, zeroIndex(), absolute).getResult();
  }

  FailureOr<Value> lowerAdd(const ExpressionNode &node) {
    if (node.arguments.empty()) {
      return failure();
    }
    FailureOr<Value> result = lowerAddend(node.arguments.front());
    if (failed(result)) {
      return failure();
    }
    for (const ExpressionNode &argument : llvm::drop_begin(node.arguments)) {
      FailureOr<Value> rhs = lowerAddend(argument);
      if (failed(rhs)) {
        return failure();
      }
      result = rewriter_.create<index::AddOp>(location_, *result, *rhs).getResult();
    }
    return result;
  }

  FailureOr<Value> lowerPow(const ExpressionNode &node) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<int64_t> exponent = parseInteger(node.arguments[1]);
    if (failed(exponent) || *exponent < 0 || *exponent > kMaxSymbolicPowExponent) {
      return failure();
    }
    FailureOr<Value> base = lower(node.arguments[0]);
    if (failed(base)) {
      return failure();
    }
    if (*exponent == 0) {
      return rewriter_.create<arith::ConstantIndexOp>(location_, 1).getResult();
    }
    Value result = *base;
    for (int64_t index = 1; index < *exponent; ++index) {
      result = rewriter_.create<index::MulOp>(location_, result, *base).getResult();
    }
    return result;
  }

  FailureOr<Value> lowerRound(const ExpressionNode &node, bool ceiling) {
    if (node.arguments.size() != 1) {
      return failure();
    }
    const ExpressionNode &argument = node.arguments.front();
    if (argument.kind == NodeKind::Mul) {
      return lowerMultiply(argument, ceiling);
    }
    return lower(argument);
  }

  // index 标量只有无符号语义：负值会回绕成超大正数，没有可用的绝对值。
  // 操作数构造性非负时 Abs 才是恒等，否则必须拒绝（例如 Abs(a - b)）。
  FailureOr<Value> lowerAbsolute(const ExpressionNode &node) {
    if (node.arguments.size() != 1 || !requireNonNegative(node, "absolute value operand")) {
      return failure();
    }
    return lower(node.arguments.front());
  }

  // 比较类节点统一入口：相等/不等按位精确、放行负值；有序比较要求操作数非负。
  FailureOr<Value> lowerComparison(const ExpressionNode &node) {
    switch (node.kind) {
      case NodeKind::Equal:
        return lowerCompare(node, index::IndexCmpPredicate::EQ);
      case NodeKind::NotEqual:
        return lowerCompare(node, index::IndexCmpPredicate::NE);
      case NodeKind::LessEqual:
        return lowerOrderedCompare(node, index::IndexCmpPredicate::ULE);
      default:
        return lowerOrderedCompare(node, index::IndexCmpPredicate::ULT);
    }
  }

  FailureOr<Value> lowerLogic(const ExpressionNode &node) {
    return node.kind == NodeKind::LogicAnd ? lowerNary<arith::AndIOp>(node) : lowerNary<arith::OrIOp>(node);
  }

  // 相等/不等是比较位模式，负值也精确；只有有序比较依赖无符号序，需要非负守卫。
  FailureOr<Value> lowerOrderedCompare(const ExpressionNode &node, index::IndexCmpPredicate predicate) {
    if (!requireNonNegative(node, "unsigned comparison operand")) {
      return failure();
    }
    return lowerCompare(node, predicate);
  }

  FailureOr<Value> lowerCompare(const ExpressionNode &node, index::IndexCmpPredicate predicate) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<Value> lhs = lower(node.arguments[0]);
    FailureOr<Value> rhs = lower(node.arguments[1]);
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    return rewriter_.create<index::CmpOp>(location_, predicate, *lhs, *rhs).getResult();
  }

  PatternRewriter &rewriter_;
  SymbolicEvalOp op_;
  Location location_;
  std::string failureReason_;
};

class F64ExpressionLowerer {
 public:
  F64ExpressionLowerer(PatternRewriter &rewriter, SymbolicEvalOp op)
      : rewriter_(rewriter), op_(op), location_(op.getLoc()) {}

  FailureOr<Value> lower(const ExpressionNode &node) {
    switch (node.kind) {
      case NodeKind::Integer:
      case NodeKind::Real:
        return lowerNumber(node);
      case NodeKind::Rational:
        return lowerRational(node);
      case NodeKind::Symbol:
        return lowerSymbol(node);
      case NodeKind::Add:
        return lowerNary<arith::AddFOp>(node);
      case NodeKind::Mul:
        return lowerMultiply(node);
      case NodeKind::Pow:
        return lowerBinary<math::PowFOp>(node);
      case NodeKind::Max:
        return lowerNary<arith::MaximumFOp>(node);
      case NodeKind::Min:
        return lowerNary<arith::MinimumFOp>(node);
      case NodeKind::Log:
        return lowerUnary<math::LogOp>(node);
      case NodeKind::Ceiling:
        return lowerUnary<math::CeilOp>(node);
      case NodeKind::Floor:
        return lowerUnary<math::FloorOp>(node);
      case NodeKind::Abs:
        return lowerUnary<math::AbsFOp>(node);
      case NodeKind::Equal:
        return lowerCompare(node, arith::CmpFPredicate::OEQ);
      case NodeKind::NotEqual:
        return lowerCompare(node, arith::CmpFPredicate::UNE);
      case NodeKind::LessEqual:
        return lowerCompare(node, arith::CmpFPredicate::OLE);
      case NodeKind::LessThan:
        return lowerCompare(node, arith::CmpFPredicate::OLT);
      case NodeKind::LogicAnd:
        return lowerNary<arith::AndIOp>(node);
      case NodeKind::LogicOr:
        return lowerNary<arith::OrIOp>(node);
      case NodeKind::Boolean:
        return lowerBoolean(rewriter_, location_, node);
      default:
        return failure();
    }
  }

 private:
  FailureOr<Value> lowerNumber(const ExpressionNode &node) {
    try {
      const double value =
          node.kind == NodeKind::Integer ? static_cast<double>(std::stoll(node.value)) : std::stod(node.value);
      return rewriter_.create<arith::ConstantOp>(location_, rewriter_.getF64FloatAttr(value)).getResult();
    } catch (...) {
      return failure();
    }
  }

  FailureOr<Value> lowerRational(const ExpressionNode &node) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<int64_t> numerator = parseInteger(node.arguments[0]);
    FailureOr<int64_t> denominator = parseInteger(node.arguments[1]);
    if (failed(numerator) || failed(denominator) || *denominator == 0) {
      return failure();
    }
    const double value = static_cast<double>(*numerator) / static_cast<double>(*denominator);
    return rewriter_.create<arith::ConstantOp>(location_, rewriter_.getF64FloatAttr(value)).getResult();
  }

  FailureOr<Value> lowerSymbol(const ExpressionNode &node) {
    FailureOr<unsigned> index = getPlaceholderIndex(node);
    if (failed(index) || *index >= op_.getInputs().size()) {
      return failure();
    }
    return op_.getInputs()[*index];
  }

  template <typename OpTy>
  FailureOr<Value> lowerUnary(const ExpressionNode &node) {
    if (node.arguments.size() != 1) {
      return failure();
    }
    FailureOr<Value> value = lower(node.arguments.front());
    return succeeded(value) ? FailureOr<Value>(rewriter_.create<OpTy>(location_, *value).getResult())
                            : FailureOr<Value>(failure());
  }

  template <typename OpTy>
  FailureOr<Value> lowerBinary(const ExpressionNode &node) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<Value> lhs = lower(node.arguments[0]);
    FailureOr<Value> rhs = lower(node.arguments[1]);
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    return rewriter_.create<OpTy>(location_, *lhs, *rhs).getResult();
  }

  template <typename OpTy>
  FailureOr<Value> lowerNary(const ExpressionNode &node) {
    if (node.arguments.empty()) {
      return failure();
    }
    FailureOr<Value> result = lower(node.arguments.front());
    for (const ExpressionNode &argument : llvm::drop_begin(node.arguments)) {
      FailureOr<Value> rhs = lower(argument);
      if (failed(result) || failed(rhs)) {
        return failure();
      }
      result = rewriter_.create<OpTy>(location_, *result, *rhs).getResult();
    }
    return result;
  }

  FailureOr<Value> lowerMultiply(const ExpressionNode &node) {
    SmallVector<const ExpressionNode *> numerators;
    SmallVector<const ExpressionNode *> denominators;
    for (const ExpressionNode &argument : node.arguments) {
      (isInverse(argument) ? denominators : numerators)
          .push_back(isInverse(argument) ? &argument.arguments[0] : &argument);
    }
    if (numerators.empty()) {
      return failure();
    }
    FailureOr<Value> numerator = lower(*numerators.front());
    for (const ExpressionNode *argument : llvm::drop_begin(numerators)) {
      FailureOr<Value> rhs = lower(*argument);
      if (failed(numerator) || failed(rhs)) {
        return failure();
      }
      numerator = rewriter_.create<arith::MulFOp>(location_, *numerator, *rhs).getResult();
    }
    for (const ExpressionNode *argument : denominators) {
      FailureOr<Value> denominator = lower(*argument);
      if (failed(numerator) || failed(denominator)) {
        return failure();
      }
      numerator = rewriter_.create<arith::DivFOp>(location_, *numerator, *denominator).getResult();
    }
    return numerator;
  }

  FailureOr<Value> lowerCompare(const ExpressionNode &node, arith::CmpFPredicate predicate) {
    if (node.arguments.size() != kBinaryArity) {
      return failure();
    }
    FailureOr<Value> lhs = lower(node.arguments[0]);
    FailureOr<Value> rhs = lower(node.arguments[1]);
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    return rewriter_.create<arith::CmpFOp>(location_, predicate, *lhs, *rhs).getResult();
  }

  PatternRewriter &rewriter_;
  SymbolicEvalOp op_;
  Location location_;
};

struct LowerSymbolicEvalPattern : public OpRewritePattern<SymbolicEvalOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SymbolicEvalOp op, PatternRewriter &rewriter) const override {
    const bool indexProfile = llvm::all_of(op.getInputs(), [](Value value) { return value.getType().isIndex(); }) &&
                              (op.getResult().getType().isIndex() || op.getResult().getType().isInteger(1));
    const bool f64Profile = llvm::all_of(op.getInputs(), [](Value value) { return value.getType().isF64(); }) &&
                            (op.getResult().getType().isF64() || op.getResult().getType().isInteger(1));
    if (!indexProfile && !f64Profile) {
      return rewriter.notifyMatchFailure(op, "operation does not use a supported homogeneous lowering profile");
    }
    Result<Expression> expression = Expression::Parse(op.getExpr().getValue().getValue());
    if (!expression) {
      return rewriter.notifyMatchFailure(op, expression.error().message);
    }
    Result<ExpressionNode> tree = detail::ExpressionAccess::GetTree(expression.value());
    if (!tree) {
      return rewriter.notifyMatchFailure(op, tree.error().message);
    }
    // 减法只在“该值被声明为非负”时才下降：负值一旦流进 size/offset 或任何无符号算子，
    // 就会被当成超大正数。“结果非负”是 producer 的语义事实（轴长、偏移都是非负量），
    // 编译期证不出来，只能由 afir.axis_binding 声明。
    // 非负声明有两条来源：轴派生值（axis_binding）与 producer 显式声明的尺寸/步长
    // （afir.non_negative，如 ATT 的 ceil 惯用法 `((a + b) - 1) / b` 在资源尺寸上的形态）。
    const bool declaredNonNegative = op->hasAttr(kAxisBindingAttrName) || op->hasAttr(kNonNegativeAttrName);
    if (indexProfile && containsNegativeConstant(tree.value()) && !declaredNonNegative) {
      return op.emitOpError(
          "contains a negative factor or subtraction but carries no non-negative declaration; "
          "negative values are only lowered for values declared as an axis size/index "
          "(afir.axis_binding) or an explicit non-negative size (afir.non_negative)");
    }
    // 门禁自检：声明与表达式自相矛盾时报出来。整体为负的缩放（如
    // `Ceiling(Rational(-1, 2) * a)`）对 a > 0 恒为负，任何非负声明都盖不住它。
    if (indexProfile && declaredNonNegative && isWhollyNegativeScaling(tree.value())) {
      return op.emitOpError(
          "is declared non-negative but the whole expression scales to a negative value; "
          "a negative scaling factor is only meaningful inside +, - and *");
    }
    IndexExpressionLowerer lowerer(rewriter, op);
    FailureOr<Value> lowered =
        indexProfile ? lowerer.lower(tree.value()) : F64ExpressionLowerer(rewriter, op).lower(tree.value());
    if (failed(lowered)) {
      if (!lowerer.failureReason().empty()) {
        return op.emitOpError(lowerer.failureReason());
      }
      return rewriter.notifyMatchFailure(op, "expression is unsupported by the index lowering profile");
    }
    rewriter.replaceOp(op, *lowered);
    return success();
  }
};

}  // namespace

void detail::populateSymbolicLoweringPatterns(RewritePatternSet &patterns) {
  patterns.add<LowerSymbolicEvalPattern>(patterns.getContext());
}

}  // namespace mlir::afir
