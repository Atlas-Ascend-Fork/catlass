//===----------------------------------------------------------------------===//
// Minimal downstream compiler driver.
//
// Parses an MLIR module containing tlaext.add, lowers it to tla.add with the
// downstream pass, and prints the result:
//
//   tlaext-compile examples/add.tlaext.mlir
//
// Everything below the frontend is MLIR/TLA: the dialect types come from the
// installed CatlassTla package and the TLA op is the real tla.add class.
//===----------------------------------------------------------------------===//

#include "tlaext/TlaExtDialect.h"
#include "tlaext/Passes.h"

#include "Dialect/Tla/IR/TlaDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

int main(int argc, char** argv)
{
    static llvm::cl::opt<std::string> inputFile(
        llvm::cl::Positional, llvm::cl::desc("<input .mlir>"), llvm::cl::Required);
    llvm::cl::ParseCommandLineOptions(argc, argv, "Lower tlaext.add to tla.add.\n");

    MLIRContext context;
    context.loadDialect<tlaext::TlaExtDialect, tla::TlaDialect, func::FuncDialect>();

    OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(inputFile, &context);
    if (!module) {
        llvm::errs() << "failed to parse " << inputFile << "\n";
        return 1;
    }

    PassManager pm(&context);
    pm.addPass(tlaext::createTlaExtToTlaPass());
    if (failed(pm.run(*module))) {
        llvm::errs() << "tlaext-to-tla failed\n";
        return 1;
    }

    module->print(llvm::outs());
    return 0;
}
