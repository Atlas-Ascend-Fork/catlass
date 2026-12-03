//===----------------------------------------------------------------------===//
// Example downstream lowering passes.
//===----------------------------------------------------------------------===//

#ifndef EX_TLA_PASSES_H
#define EX_TLA_PASSES_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace tlaext {

/// Replace every tlaext.add with the equivalent tla.add.
std::unique_ptr<::mlir::Pass> createTlaExtToTlaPass();

} // namespace tlaext

#endif // EX_TLA_PASSES_H
