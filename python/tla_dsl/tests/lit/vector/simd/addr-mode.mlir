// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s
// RUN: sed 's/%a = %c0/%a = %c1/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=FIRST
// RUN: sed 's/step %c8/step %c1/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=STEP
// RUN: sed 's/arith.addi %a, %b/arith.muli %a, %a/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=PRODUCT
// RUN: sed 's/arith.addi %a, %b/arith.remsi %a, %c8/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=PRODUCT
// RUN: sed 's/%abcd, %c0/%abcd, %e/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=FIVE
// RUN: sed 's/%abcd, %c0/%a, %c0/' %s | %tla_compile - --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s
// RUN: sed 's/arith.addi %a, %b/arith.muli %a, %b/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=PRODUCT
// RUN: sed 's/arith.addi %a, %b/arith.muli %a, %c64/; s/arith.addi %ab, %cd/arith.muli %ab, %cd/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=PRODUCT
// E2B_B16 reads eight 2-byte elements per load. Check both alignment constraints.
// RUN: sed 's/64/128/g; s/f32/f16/g; s/%a = %c0/%a = %c8/; s/{addr_mode/{load_dist = #tla.load_dist<e2b_b16>, addr_mode/' %s > %t.e2b.mlir
// RUN: %tla_compile %t.e2b.mlir -o %t
// RUN: sed 's/constant 8 :/constant 4 :/' %t.e2b.mlir | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=E2B-FIRST
// RUN: sed 's/constant 8 :/constant 4 :/; s/%a = %c8/%a = %c0/' %t.e2b.mlir | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=E2B-STEP
// E2B-FIRST: addr_mode=areg first address must be aligned to 16 bytes
// E2B-STEP: addr_mode=areg iteration increment must be aligned to 16 bytes

// Only indices used by the offset count. Exercise one, four and five active dimensions.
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
      scf.for %a = %c0 to %c32 step %c8 {
        scf.for %b = %c0 to %c32 step %c8 {
          scf.for %c = %c0 to %c32 step %c8 {
            scf.for %d = %c0 to %c32 step %c8 {
              scf.for %e = %c0 to %c32 step %c8 {
                %ab = arith.addi %a, %b : index
                %cd = arith.addi %c, %d : index
                %abcd = arith.addi %ab, %cd : index
                %offset = arith.addi %abcd, %c0 : index
                %tile = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %offset] : !buf -> !tile
                %data = tla.load %tile {addr_mode = #tla.addr_mode<areg>} : !tile -> !tla.vector<64xf32>
                tla.store %tile, %data : !tile, !tla.vector<64xf32>
              }
            }
          }
        }
      }
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: llvm.getelementptr
// CHECK-SAME: i8
// CHECK: ave.hir.vload
// CHECK-NOT: llvm.getelementptr
// CHECK: ave.hir.masked_store
// FIRST: addr_mode=areg first address must be aligned to 32 bytes
// STEP: addr_mode=areg iteration increment must be aligned to 32 bytes
// PRODUCT: addr_mode=areg requires affine coordinates
// FIVE: addr_mode=areg supports at most 4 active loop dimensions
