//===----------------------------------------------------------------------===//
// Example downstream dialect registration.
//===----------------------------------------------------------------------===//

#include "tlaext/TlaExtDialect.h"

#include "tlaext/TlaExtOps.h"

namespace tlaext {

TlaExtDialect::TlaExtDialect(::mlir::MLIRContext* context)
    : Dialect(getDialectNamespace(), context, ::mlir::TypeID::get<TlaExtDialect>())
{
    initialize();
}

void TlaExtDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "tlaext/Ops.cpp.inc"
        >();
}

} // namespace tlaext

MLIR_DEFINE_EXPLICIT_TYPE_ID(tlaext::TlaExtDialect)
