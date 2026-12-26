// RUN: not %tla_compile %s -o %t 2>&1 | %filecheck %s --check-prefix=MIX
// RUN: sed 's/%next post_update_stride %c256 :/%next post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} :/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=BRANCH
// RUN: sed 's/%next post_update_stride/%input_window post_update_stride/' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=FORK

!tile = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<256>, RowMajor>, !tla.coord<0>, !tla.ptr<i16, ub, 2>>
!reg = !tla.vector<128xi16>
!ptr = !tla.ptr<i16, ub, 2>

module {
  func.func @dual_unaligned(%trips: index, %cond: i1, %stride: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %input = tla.alloc_ptr{size_bytes = 1536} -> !ptr
    %output = tla.alloc_ptr{size_bytes = 1536} -> !ptr
    %input_window = tla.tensor_desc %input shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : !ptr -> !tile
    %dst = tla.tensor_desc %output shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : !ptr -> !tile
    "tla.vec.func"() ({
      %even, %odd, %sp, %lu = tla.load_unalign_update %input_window post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} : !tile post_update_stride index -> !reg second !reg, !ptr, !tla.ureg
      %next = tla.make_tensor_like %sp like %input_window layoutTag(<RowMajor>) : !ptr, !tile -> !tile
      scf.if %cond {
        %even2, %odd2, %sp2, %lu2 = tla.load_unalign_update %next post_update_stride %c256 : !tile post_update_stride index -> !reg second !reg, !ptr, !tla.ureg
      }
    }) {mode = "simd"} : () -> ()
    return
  }
}

// MIX: addr_mode=areg requires a unique UPDATE stream: mixed NORMAL and AREG
// BRANCH: addr_mode=areg requires a unique UPDATE stream: conditional window
// FORK: addr_mode=areg requires a unique UPDATE stream: multiple consumers
