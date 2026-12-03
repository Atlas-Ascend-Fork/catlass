//===----------------------------------------------------------------------===//
// Downstream dialect example.
//
// Including TLA's Passes.h and building a TLA pass factory here proves that the
// exported headers and the TLA::Passes target are usable from a standalone
// project. The generated Ops.cpp.inc provides the definitions for the dialect
// ops declared in DownstreamOps.td.
//===----------------------------------------------------------------------===//

#include "Passes.h"
#include "downstream/DownstreamOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "downstream/Ops.cpp.inc"

namespace downstream {

// Constructing one upstream TLA pass from the exported factory headers keeps
// the link against TLA::Passes meaningful (it would otherwise be dropped).
std::unique_ptr<::mlir::Pass> makeTlaLowerFuncPass()
{
    return ::tla::createTlaLowerFuncPass();
}

} // namespace downstream
