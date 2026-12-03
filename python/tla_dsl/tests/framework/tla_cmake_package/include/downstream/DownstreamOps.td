//===----------------------------------------------------------------------===//
// Minimal downstream dialect used by the CMake package example.
//
// This file is the TableGen input for tla_tablegen_dialect_ops(); it is not
// part of the upstream TLA dialect.
//===----------------------------------------------------------------------===//

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def DownstreamDialect : Dialect {
  let name = "downstream";
  let summary = "Example dialect built against the exported TLA CMake package.";
  let cppNamespace = "::downstream";
}

class Downstream_Op<string mnemonic, list<Trait> traits = []>
    : Op<DownstreamDialect, mnemonic, traits>;

def Downstream_AddOp : Downstream_Op<"add"> {
  let summary = "Elementwise add used to exercise downstream op generation.";
  let arguments = (ins F32:$lhs, F32:$rhs);
  let results = (outs F32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict";
}
