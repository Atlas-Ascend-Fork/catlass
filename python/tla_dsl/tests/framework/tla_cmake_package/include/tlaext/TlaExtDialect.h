//===----------------------------------------------------------------------===//
// Example downstream dialect declaration.
//===----------------------------------------------------------------------===//

#ifndef EX_TLA_DIALECT_H
#define EX_TLA_DIALECT_H

#include "mlir/IR/Dialect.h"

namespace tlaext {

class TlaExtDialect : public ::mlir::Dialect {
public:
    explicit TlaExtDialect(::mlir::MLIRContext* context);
    static ::llvm::StringRef getDialectNamespace() { return "tlaext"; }
    void initialize();
};

} // namespace tlaext

MLIR_DECLARE_EXPLICIT_TYPE_ID(tlaext::TlaExtDialect)

#endif // EX_TLA_DIALECT_H
