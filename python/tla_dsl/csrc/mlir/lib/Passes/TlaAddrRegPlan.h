/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "PassesCommon.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace tla {
namespace {

// Coefficients are used for legality only. Unsigned arithmetic retains the
// low bits needed for power-of-two alignment without signed C++ overflow.
// Emission reuses the original typed SSA, including each extension boundary.
struct AddrRegDesc {
    using Term = std::optional<uint64_t>;
    Term first = 0;
    DenseMap<Value, Term> strides;

    static Term product(Term a, Term b)
    {
        if (a == 0 || b == 0)
            return 0;
        if (!a || !b)
            return std::nullopt;
        return *a * *b;
    }

    void scale(Term factor)
    {
        first = product(first, factor);
        if (factor == 0)
            strides.clear();
        for (auto& entry : strides)
            entry.second = product(entry.second, factor);
    }

    void add(const AddrRegDesc& rhs)
    {
        auto sum = [](Term a, Term b) -> Term {
            if (!a || !b)
                return std::nullopt;
            return *a + *b;
        };
        first = sum(first, rhs.first);
        for (auto [iv, coeff] : rhs.strides) {
            Term current = strides.try_emplace(iv, 0).first->second;
            Term combined = sum(current, coeff);
            if (combined == 0)
                strides.erase(iv);
            else
                strides[iv] = combined;
        }
    }

    LogicalResult multiply(AddrRegDesc rhs)
    {
        if (rhs.strides.empty()) {
            scale(rhs.first);
            return success();
        }
        if (!strides.empty())
            return failure();
        rhs.scale(first);
        *this = std::move(rhs);
        return success();
    }
};

static unsigned addrRegAlignment(Operation* op)
{
    if (auto load = dyn_cast<LoadOp>(op)) {
        if (load.getUnalignedUbAccess().value_or(false))
            return 1;
        if (auto dist = load.getLoadDist()) {
            switch (dist->getLoadDist()) {
                case ::LoadDist::brc_b8:
                    return 1;
                case ::LoadDist::brc_b16:
                    return 2;
                case ::LoadDist::brc_b32:
                    return 4;
                case ::LoadDist::e2b_b16:
                case ::LoadDist::us:
                    return 16;
                default:
                    break;
            }
        }
    }
    if (auto store = dyn_cast<StoreOp>(op)) {
        if (store.getUnalignedUbAccess().value_or(false))
            return 1;
        if (auto dist = store.getStoreDist()) {
            switch (dist->getStoreDist()) {
                case ::StoreDist::first_element_b8:
                    return 1;
                case ::StoreDist::first_element_b16:
                    return 2;
                case ::StoreDist::first_element_b32:
                    return 4;
                case ::StoreDist::mask_pack:
                    return 16;
                default:
                    break;
            }
        }
    }
    return isa<LoadUnalignUpdateOp, StoreUnalignUpdateOp>(op) ? 1 : 32;
}

struct AddrRegPlan {
    DenseMap<Operation*, TensorDescOp> windows;
    DenseSet<Value> streamArgs;
    DenseMap<Value, std::pair<Value, Value>> mappedOffsets;
    DenseMap<Value, AddrRegDesc> terms;
    SmallVector<Value> offsets;
    // Track address provenance separately from integer coefficients. In
    // particular a captured scratch address is just an i64 helper argument.
    DenseSet<Value> addresses;

    void bindAddress(Value source, Value mapped)
    {
        if (mapped && addresses.contains(source))
            addresses.insert(mapped);
    }

    // Walk the emitted dependency DAG after rebuilding the loops. Move only
    // pure offset arithmetic across for boundaries. A branch stops the walk.
    // The existing CSE pass shares equivalent terms at dominating definitions.
    static void hoist(Value value, DenseSet<Value>& seen)
    {
        Operation* op = value.getDefiningOp();
        if (!op || !seen.insert(value).second ||
            !isa<
                arith::ConstantOp, arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp,
                arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ShLIOp>(op))
            return;
        for (Value operand : op->getOperands())
            hoist(operand, seen);
        while (auto loop = dyn_cast<scf::ForOp>(op->getParentOp())) {
            if (!llvm::all_of(op->getOperands(), [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
                break;
            op->moveBefore(loop);
        }
    }

    void hoistOffsets()
    {
        DenseSet<Value> seen;
        for (Value value : offsets)
            hoist(value, seen);
    }

    FailureOr<AddrRegDesc> analyze(Value value)
    {
        if (auto it = terms.find(value); it != terms.end())
            return it->second;
        auto result = extract(value);
        if (succeeded(result))
            terms.try_emplace(value, *result);
        return result;
    }

    FailureOr<AddrRegDesc> extract(Value value)
    {
        AddrRegDesc result;
        if (auto c = getConstantIntValue(value)) {
            result.first = *c;
            return result;
        }
        if (auto arg = dyn_cast<BlockArgument>(value)) {
            if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())) {
                if (arg != loop.getInductionVar())
                    return failure();
                result.first = getConstantIntValue(loop.getLowerBound());
                result.strides[arg] = 1;
            } else {
                Block* block = arg.getOwner();
                if (!isa<func::FuncOp, VecFuncOp>(block->getParentOp()) || !block->isEntryBlock())
                    return failure();
                if (isa<MemRefType, PtrType, LLVM::LLVMPointerType>(arg.getType()))
                    addresses.insert(value);
                else
                    result.first = std::nullopt;
            }
            return result;
        }
        Operation* def = value.getDefiningOp();
        if (isa<IntToPtrOp, PtrToIntOp, mlir::memref::ExtractAlignedPointerAsIndexOp, arith::ExtSIOp, arith::ExtUIOp,
                arith::IndexCastOp, arith::IndexCastUIOp>(def)) {
            auto source = analyze(def->getOperand(0));
            if (isa<IntToPtrOp, PtrToIntOp>(def) || addresses.contains(def->getOperand(0)))
                addresses.insert(value);
            return source;
        }
        if (isa<LLVM::PtrToIntOp>(def) && def->getOperand(0).getDefiningOp<LLVM::AddressOfOp>()) {
            addresses.insert(value);
            return result;
        }
        if (auto select = dyn_cast<arith::SelectOp>(def)) {
            // A signed runtime range counts upward and restores the original
            // index with select(step < 0, start + stop - iv, iv).
            Value iv = select.getFalseValue();
            auto loop = scf::getForInductionVarOwner(iv);
            auto reflected = select.getTrueValue().getDefiningOp<arith::SubIOp>();
            auto direction = select.getCondition().getDefiningOp<arith::CmpIOp>();
            if (!loop || !reflected || reflected.getRhs() != iv || !direction ||
                direction.getPredicate() != arith::CmpIPredicate::slt || getConstantIntValue(direction.getRhs()) != 0)
                return failure();
            auto step = loop.getStep().getDefiningOp<arith::SelectOp>();
            if (!step || step.getCondition() != select.getCondition() || step.getFalseValue() != direction.getLhs())
                return failure();
            auto stride = analyze(direction.getLhs());
            auto offset = analyze(reflected.getLhs());
            if (failed(stride) || !stride->strides.empty() || failed(offset) || offset->strides.contains(iv))
                return failure();

            // The sign is invariant. Retain every possible loop dependency,
            // with dynamic coefficients, and emit the original typed select.
            result.first = std::nullopt;
            result.strides[iv] = std::nullopt;
            for (Value index : llvm::make_first_range(offset->strides))
                result.strides[index] = std::nullopt;
            return result;
        }
        if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ShLIOp>(def)) {
            auto lhs = analyze(def->getOperand(0));
            auto rhs = analyze(def->getOperand(1));
            if (failed(lhs) || failed(rhs))
                return failure();
            if (addresses.contains(def->getOperand(0)) || addresses.contains(def->getOperand(1)))
                addresses.insert(value);
            if (isa<arith::MulIOp>(def)) {
                if (failed(lhs->multiply(*rhs)))
                    return failure();
            } else if (isa<arith::ShLIOp>(def)) {
                if (!rhs->strides.empty() || !rhs->first || *rhs->first >= 64)
                    return failure();
                lhs->scale(uint64_t{1} << *rhs->first);
            } else {
                if (isa<arith::SubIOp>(def))
                    rhs->scale(-1);
                lhs->add(*rhs);
            }
            return *lhs;
        }
        return failure();
    }

    // A continued stream already has a hardware next_ptr. For a guarded
    // loop the empty branch must return the initializer of the same slot.
    static bool isUpdateCursor(Value base)
    {
        Value empty;
        if (auto guard = base.getDefiningOp<scf::IfOp>()) {
            unsigned slot = cast<OpResult>(base).getResultNumber();
            base = guard.thenYield().getOperand(slot);
            empty = guard.elseYield().getOperand(slot);
        }
        if (auto loop = base.getDefiningOp<scf::ForOp>()) {
            unsigned slot = cast<OpResult>(base).getResultNumber();
            if (empty && loop.getInitArgs()[slot] != empty)
                return false;
            base = loop.getBody()->getTerminator()->getOperand(slot);
        } else if (empty) {
            return false;
        }
        if (auto ptr = base.getDefiningOp<PtrToIntOp>())
            base = ptr->getOperand(0);
        return isa_and_nonnull<LoadUnalignUpdateOp, StoreUnalignUpdateOp>(base.getDefiningOp());
    }

    LogicalResult check(Operation* op, Value window)
    {
        auto desc = window.getDefiningOp<TensorDescOp>();
        if (!desc)
            return op->emitError("addr_mode=areg requires a tensor descriptor");
        auto type = cast<TlaTensorType>(window.getType());
        auto layout = type.getLayout().getLayoutTag();
        if (!isLinearLayout(layout))
            return op->emitError("addr_mode=areg requires a linear UB layout, got ") << stringifyLayoutTag(layout);
        Value base = desc.getBase();
        if (auto ptr = base.getDefiningOp<IntToPtrOp>())
            base = ptr.getAddr();
        const bool stream = isa<LoadUnalignUpdateOp, StoreUnalignUpdateOp>(op);
        scf::ForOp carrier;
        if (stream) {
            if (auto cast = base.getDefiningOp<PtrToIntOp>())
                base = cast->getOperand(0);
            if (auto arg = dyn_cast<BlockArgument>(base)) {
                carrier = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
                if (carrier && arg.getArgNumber()) {
                    streamArgs.insert(arg);
                    base = carrier.getInitArgs()[arg.getArgNumber() - 1];
                }
            }
            if (isUpdateCursor(base))
                return success();
        }
        auto initial = [&](Value val) {
            if (auto arg = dyn_cast<BlockArgument>(val);
                carrier && arg && arg.getOwner() == carrier.getBody() && arg.getArgNumber())
                return carrier.getInitArgs()[arg.getArgNumber() - 1];
            return val;
        };
        auto address = analyze(base);
        if (failed(address))
            return op->emitError("addr_mode=areg requires an affine base address, got ") << base;
        AddrRegDesc elements;
        for (auto [coord, stride] :
             {std::make_pair(desc.getCoord0(), desc.getStride0()),
              std::make_pair(desc.getCoord1(), desc.getStride1())}) {
            auto index = analyze(initial(coord));
            auto pitch = analyze(initial(stride));
            if (failed(index) || failed(pitch) || failed(index->multiply(*pitch)))
                return op->emitError(
                    "addr_mode=areg requires affine coordinates and strides independent of all loop indices");
            elements.add(*index);
        }
        elements.scale(elementStorageBytes(type.getPtr().getPointee()));
        address->add(elements);
        if (address->strides.size() > 4)
            return op->emitError("addr_mode=areg supports at most 4 active loop dimensions");
        unsigned alignment = addrRegAlignment(op);
        if (address->first && *address->first % alignment)
            return op->emitError("addr_mode=areg first address must be aligned to ") << alignment << " bytes";
        for (auto [iv, coeff] : address->strides) {
            auto loop = cast<scf::ForOp>(cast<BlockArgument>(iv).getOwner()->getParentOp());
            auto step = getConstantIntValue(loop.getStep());
            auto lb = getConstantIntValue(loop.getLowerBound());
            auto ub = getConstantIntValue(loop.getUpperBound());
            if (!step || !coeff)
                continue;
            if (lb && ub) {
                unsigned width = iv.getType().isIndex() ? 64 : iv.getType().getIntOrFloatBitWidth();
                APInt start(width, *lb), end(width, *ub), increment(width, *step);
                bool empty = loop.getUnsignedCmp() ? end.ule(start) : end.sle(start);
                if (empty || (end - start).ule(increment))
                    continue;
            }
            if ((*coeff * *step) % alignment)
                return op->emitError("addr_mode=areg iteration increment must be aligned to ") << alignment << " bytes";
        }
        if (!carrier)
            windows[op] = desc;
        if (auto load = dyn_cast<LoadUnalignUpdateOp>(op)) {
            Value state = load.getUregIn();
            if (auto arg = dyn_cast<BlockArgument>(state); carrier && arg && arg.getOwner() == carrier.getBody())
                state = initial(arg);
            if (auto pre = state.getDefiningOp<LoadUnalignPreOp>()) {
                auto preDesc = pre.getSource().getDefiningOp<TensorDescOp>();
                if (!preDesc)
                    return pre.emitError("addr_mode=areg requires a tensor descriptor for the pre-load window");
                windows[pre] = preDesc;
            }
        }
        return success();
    }

    LogicalResult build(VecFuncOp region)
    {
        auto result = region.walk([&](Operation* op) {
            auto attr = op->getAttrOfType<AddrModeAttr>("addr_mode");
            if (!attr || attr.getAddrMode() != ::AddrMode::areg)
                return WalkResult::advance();
            Value window =
                llvm::TypeSwitch<Operation*, Value>(op)
                    .Case<LoadOp, LoadX2Op, LoadUnalignUpdateOp>([](auto load) { return load.getSource(); })
                    .Case<StoreOp, StoreX2Op, StoreUnalignUpdateOp>([](auto store) { return store.getDest(); })
                    .Default([](Operation*) { return Value(); });
            if (!window) {
                op->emitError("unsupported addr_mode=areg operation");
                return WalkResult::interrupt();
            }
            return failed(check(op, window)) ? WalkResult::interrupt() : WalkResult::advance();
        });
        return failure(result.wasInterrupted());
    }
};

} // namespace
} // namespace tla
