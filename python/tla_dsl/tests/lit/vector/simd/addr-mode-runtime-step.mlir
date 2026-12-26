// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s
// RUN: sed 's/select %descending, %reflected/select %local, %reflected/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=INVALID
// RUN: sed 's/%row, %gap/%row, %row/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=INVALID

!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<?>, !tla.ptr<f32, ub, 256>>
!buf = memref<64xf32, #hivm.address_space<ub>>
module {
  func.func @dynamic(%src: !buf, %start: i32, %stop: i32, %step: i32, %gap: index) {
    %zero = arith.constant 0 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    "tla.vec.func"() ({
      %descending = arith.cmpi slt, %step, %zero : i32
      %neg = arith.subi %zero, %step : i32
      %lb = arith.select %descending, %stop, %start : i32
      %ub = arith.select %descending, %start, %stop : i32
      %inc = arith.select %descending, %neg, %step : i32
      %sum = arith.addi %start, %stop : i32
      scf.for %iv = %lb to %ub step %inc : i32 {
        %local = arith.cmpi slt, %iv, %zero : i32
        %reflected = arith.subi %sum, %iv : i32
        %original = arith.select %descending, %reflected, %iv : i32
        %row = arith.index_cast %original : i32 to index
        %offset = arith.muli %row, %gap : index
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
// CHECK: scf.for
// CHECK: arith.select
// CHECK: llvm.getelementptr
// CHECK-SAME: i8
// CHECK: ave.hir.vload
// INVALID: addr_mode=areg requires affine coordinates and strides independent of all loop indices
