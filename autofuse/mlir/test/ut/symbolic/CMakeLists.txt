add_afir_gtest(AFIRSymbolicSupportTest
  SOURCES ExpressionTest.cpp
  LIBS AFIRSymbolicSupport
  COMMENT "Running AFIR symbolic support unit tests"
)

add_afir_gtest(AFIRSymbolicTest
  SOURCES AFIRSymbolicTest.cpp
  LIBS AFIRTransforms AFIRAnalysis MLIRFuncDialect
  COMMENT "Running AFIR symbolic materializer unit tests"
)

add_afir_gtest(AFIRSymbolicLoweringTest
  SOURCES SymbolicLoweringTest.cpp
  LIBS AFIRTransforms MLIRFuncDialect MLIRParser
  COMMENT "Running AFIR symbolic lowering unit tests"
)
