// RUN: not %tla_compile %s -o %t 2>&1 | %filecheck %s --check-prefix=NZ
// RUN: sed 's/zN>/zNUnAlign>/g' %s | not %tla_compile - -o %t 2>&1 | %filecheck %s --check-prefix=UNALIGN

!tile = !tla.tensor<!tla.layout<!tla.shape<(16,1),(8,1)>, !tla.stride<(8,128),(1,128)>, !tla.shape<8,8>, zN>, !tla.coord<1,0>, !tla.ptr<f32, ub, 256>>
module {
  func.func @blocked(%src: !tile) {
    "tla.vec.func"() ({
      %data = tla.load %src {addr_mode = #tla.addr_mode<areg>} : !tile -> !tla.vector<64xf32>
    }) : () -> ()
    return
  }
}

// NZ: addr_mode=areg requires a linear UB layout, got zN
// UNALIGN: addr_mode=areg requires a linear UB layout, got zNUnAlign
