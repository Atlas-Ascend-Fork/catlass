module {
  func.func @add_kernel(%arg0: !tla.vector<64xf32>, %arg1: !tla.vector<64xf32>) -> !tla.vector<64xf32> {
    %0 = tla.add %arg0, %arg1 : !tla.vector<64xf32>, !tla.vector<64xf32> -> !tla.vector<64xf32>
    return %0 : !tla.vector<64xf32>
  }
}
