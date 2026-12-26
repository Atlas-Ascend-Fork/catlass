// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s
// RUN: sed 's/addi %delta, %base/addi %base, %delta/' %s | %tla_compile - --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<?>, !tla.ptr<f32, ub, 256>>
!ptr = !tla.ptr<f32, ub, 256>
module {
  func.func @commute() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %src = tla.alloc_ptr{size_bytes = 512} -> !ptr
    %base = tla.ptrtoint %src : !ptr -> i64
    "tla.vec.func"() ({
      scf.for %i = %c0 to %c32 step %c8 {
        %bytes = arith.index_cast %i : index to i64
        %scale = arith.constant 4 : i64
        %delta = arith.muli %bytes, %scale : i64
        %sum = arith.addi %delta, %base : i64
        %ptr = tla.inttoptr %sum : i64 -> !ptr
        %tile = tla.tensor_desc %ptr shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : !ptr -> !tile
        %data = tla.load %tile {addr_mode = #tla.addr_mode<areg>} : !tile -> !tla.vector<64xf32>
        tla.store %tile, %data : !tile, !tla.vector<64xf32>
      }
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK-SAME: ([[BASE:%[a-z0-9]+]]: i64)
// CHECK: [[PTR:%[a-z0-9]+]] = llvm.inttoptr [[BASE]]
// CHECK: llvm.getelementptr [[PTR]][
// CHECK-SAME: i8
// CHECK: ave.hir.vload
