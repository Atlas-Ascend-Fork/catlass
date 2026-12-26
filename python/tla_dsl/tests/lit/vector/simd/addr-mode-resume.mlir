// RUN: %tla_compile %s -o %t
// RUN: sed 's/to %%trips/to %c2/' %s | %tla_compile - -o %t
// RUN: sed '/%windows#0/s/ {addr_mode = #tla.addr_mode<areg>}//' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s
// RUN: sed '/%windows#1/s/ {addr_mode = #tla.addr_mode<areg>}//' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s
// RUN: sed '/%in post_update_stride/s/ {addr_mode = #tla.addr_mode<areg>}//' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s
// CHECK: addr_mode=areg requires a unique UPDATE stream: mixed NORMAL and AREG

!tile = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<256>, RowMajor>, !tla.coord<0>, !tla.ptr<i16, ub, 2>>
!reg = !tla.vector<128xi16>
!ptr = !tla.ptr<i16, ub, 2>

module {
  func.func @resume(%trips: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c256 = arith.constant 256 : index
    %input = tla.alloc_ptr{size_bytes = 1536} -> !ptr
    %output = tla.alloc_ptr{size_bytes = 1536} -> !ptr
    %src = tla.tensor_desc %input shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : !ptr -> !tile
    %dst = tla.tensor_desc %output shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : !ptr -> !tile
    "tla.vec.func"() ({
      %windows:2 = scf.for %i = %c0 to %trips step %c1 iter_args(%in = %src, %out = %dst) -> (!tile, !tile) {
        %even, %odd, %sp, %lu = tla.load_unalign_update %in post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} : !tile post_update_stride index -> !reg second !reg, !ptr, !tla.ureg
        %dp, %su = tla.store_unalign_update %out, %odd, %even post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} : !tile, !reg, !reg post_update_stride index -> !ptr, !tla.ureg
        %next_in = tla.make_tensor_like %sp like %src layoutTag(<RowMajor>) : !ptr, !tile -> !tile
        %next_out = tla.make_tensor_like %dp like %dst layoutTag(<RowMajor>) : !ptr, !tile -> !tile
        scf.yield %next_in, %next_out : !tile, !tile
      }
      %even, %odd, %sp, %lu = tla.load_unalign_update %windows#0 post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} : !tile post_update_stride index -> !reg second !reg, !ptr, !tla.ureg
      %dp, %su = tla.store_unalign_update %windows#1, %odd, %even post_update_stride %c256 {addr_mode = #tla.addr_mode<areg>} : !tile, !reg, !reg post_update_stride index -> !ptr, !tla.ureg
      %final = tla.make_tensor_like %dp like %dst layoutTag(<RowMajor>) : !ptr, !tile -> !tile
    }) {mode = "simd"} : () -> ()
    return
  }
}
