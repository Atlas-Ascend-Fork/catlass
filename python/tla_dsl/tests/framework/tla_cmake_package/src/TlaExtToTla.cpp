//===----------------------------------------------------------------------===//
// Lower the example dialect to TLA.
//
// tlaext.add has the same operands and result as tla.add because both use TLA's
// VectorSSA type, so the rewrite is a direct replacement.
//===----------------------------------------------------------------------===//

#include "tlaext/Passes.h"

#include "Dialect/Tla/IR/TlaOps.h"
#include "tlaext/TlaExtOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/SmallVector.h"

namespace tlaext {

namespace {

struct TlaExtToTlaPass
    : public ::mlir::PassWrapper<TlaExtToTlaPass, ::mlir::OperationPass<::mlir::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaExtToTlaPass)

    ::llvm::StringRef getArgument() const final { return "tlaext-to-tla"; }
    ::llvm::StringRef getDescription() const final
    {
        return "Lower tlaext.add to tla.add.";
    }

    void runOnOperation() override
    {
        ::mlir::ModuleOp module = getOperation();
        ::mlir::IRRewriter rewriter(&getContext());

        ::llvm::SmallVector<TlaExtAddOp> adds;
        module.walk([&](TlaExtAddOp op) { adds.push_back(op); });

        for (TlaExtAddOp add : adds) {
            rewriter.setInsertionPoint(add);
            auto tlaAdd = rewriter.create<::tla::AddOp>(
                add.getLoc(), add.getResult().getType(), add.getLhs(), add.getRhs(),
                ::mlir::Value());
            rewriter.replaceOp(add, tlaAdd.getResult());
        }
    }
};

} // namespace

std::unique_ptr<::mlir::Pass> createTlaExtToTlaPass()
{
    return std::make_unique<TlaExtToTlaPass>();
}

} // namespace tlaext
