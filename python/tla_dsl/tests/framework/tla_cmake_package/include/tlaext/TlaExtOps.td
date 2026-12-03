//===----------------------------------------------------------------------===//
// Example downstream dialect: an add op built on TLA's data structures.
//
// The operands and result reuse TLA's VectorSSA type, so lowering to tla.add is
// a direct one-to-one replacement. This file is the TableGen input for
// tla_tablegen_dialect_ops(); it is not part of the upstream TLA dialect.
//===----------------------------------------------------------------------===//

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"
include "Dialect/Tla/IR/TlaBase.td"
include "Dialect/Tla/IR/TlaEnums.td"
include "Dialect/Tla/IR/TlaTypes.td"

def TlaExtDialect : Dialect {
  let name = "tlaext";
  let summary = "Example downstream dialect built against the TLA CMake package.";
  let cppNamespace = "::tlaext";
}

class TlaExt_Op<string mnemonic, list<Trait> traits = []>
    : Op<TlaExtDialect, mnemonic, traits>;

def TlaExtAddOp : TlaExt_Op<"add", [Pure]> {
  let summary = "Element-wise add on TLA VectorSSA values.";
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,`
    qualified(type($rhs)) `->` qualified(type($result))
  }];
}
