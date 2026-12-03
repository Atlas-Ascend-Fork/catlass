// Input for tlaext-compile: an add kernel written with the downstream
// tlaext.add op.
//
//   tlaext-compile examples/add.tlaext.mlir
//
// The operands and result use TLA's VectorSSA type, so lowering to tla.add is a
// direct replacement; examples/add.tla.mlir is the expected output.
module {
  func.func @add_kernel(%lhs: !tla.vector<64xf32>, %rhs: !tla.vector<64xf32>) -> !tla.vector<64xf32> {
    %0 = tlaext.add %lhs, %rhs : !tla.vector<64xf32>, !tla.vector<64xf32> -> !tla.vector<64xf32>
    return %0 : !tla.vector<64xf32>
  }
}
