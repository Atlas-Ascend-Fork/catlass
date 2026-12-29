// RUN: not %tla_compile %s -o %t 2>&1 | %filecheck %s
// CHECK: addr_mode=areg requires affine coordinates

!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<?>, !tla.ptr<f32, ub, 256>>
!buf = memref<64xf32, #hivm.address_space<ub>>
module {
  func.func @mixed(%src: !buf) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    "tla.vec.func"() ({
      %result = scf.while (%current = %c0) : (index) -> index {
        %test = arith.cmpi slt, %current, %c32 : index
        scf.condition(%test) %current : index
      } do {
      ^bb0(%i: index):
        %offset = arith.addi %i, %c0 : index
        %tile = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %offset] : !buf -> !tile
        %data = tla.load %tile {addr_mode = #tla.addr_mode<areg>} : !tile -> !tla.vector<64xf32>
        tla.store %tile, %data : !tile, !tla.vector<64xf32>
        %next = arith.addi %i, %c8 : index
        scf.yield %next : index
      }
    }) : () -> ()
    return
  }
}
