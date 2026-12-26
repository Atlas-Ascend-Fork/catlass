// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s
// RUN: sed 's/addr_mode<areg>/addr_mode<normal>/' %s | %tla_compile - --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s --check-prefix=NORMAL

!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<?>, !tla.ptr<f32, ub, 256>>
!buf = memref<64xf32, #hivm.address_space<ub>>
module {
  func.func @dynamic(%src: !buf, %count: i32, %pitch: index) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    "tla.vec.func"() ({
      scf.for %iv = %zero to %count step %one : i32 {
        %row = arith.index_cast %iv : i32 to index
        %offset = arith.muli %row, %pitch : index
        %tile = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %offset] : !buf -> !tile
        %data = tla.load %tile {addr_mode = #tla.addr_mode<areg>} : !tile -> !tla.vector<64xf32>
        tla.store %tile, %data : !tile, !tla.vector<64xf32>
      }
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: scf.while
// CHECK: arith.cmpi slt
// CHECK: arith.minui
// CHECK: scf.for
// CHECK-SAME: i32
// CHECK: llvm.getelementptr
// CHECK-SAME: i8
// CHECK: ave.hir.vload
// CHECK: ave.hir.masked_store
// NORMAL-LABEL: func.func private @vector_region_
// NORMAL-NOT: scf.while
// NORMAL: scf.for
// NORMAL-NOT: llvm.getelementptr
// NORMAL: ave.hir.vload
