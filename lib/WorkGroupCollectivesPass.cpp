// Copyright (C) The MooGL Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string>

#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include "clspv/AddressSpace.h"

#include "WorkGroupCollectivesPass.h"

using namespace llvm;

namespace {

// enough for 1024 work-items in sub-groups of 16
constexpr unsigned kMaxSubGroups = 64;

std::string mangle(StringRef name, StringRef params) {
  return "_Z" + std::to_string(name.size()) + name.str() + params.str();
}

struct Builder {
  Module &M;
  Function *F;
  IRBuilder<> B;
  Type *Int32Ty;
  Type *Int64Ty;

  Builder(Module &M, Function *F)
      : M(M), F(F), B(M.getContext()), Int32Ty(B.getInt32Ty()),
        Int64Ty(B.getInt64Ty()) {}

  Value *call(StringRef name, Type *Ret, ArrayRef<Value *> Args) {
    SmallVector<Type *, 4> Tys;
    for (Value *A : Args)
      Tys.push_back(A->getType());
    auto Callee = M.getOrInsertFunction(name, FunctionType::get(Ret, Tys, false));
    cast<Function>(Callee.getCallee())->setCallingConv(CallingConv::SPIR_FUNC);
    CallInst *C = B.CreateCall(Callee, Args);
    C->setCallingConv(CallingConv::SPIR_FUNC);
    C->addFnAttr(Attribute::Convergent);
    return C;
  }

  void barrier() {
    call("_Z7barrierj", B.getVoidTy(), {B.getInt32(1)}); // CLK_LOCAL_MEM_FENCE
  }

  Value *workItem(StringRef mangled, Type *Ret) { return call(mangled, Ret, {}); }
};

} // namespace

PreservedAnalyses clspv::WorkGroupCollectivesPass::run(Module &M,
                                                       ModuleAnalysisManager &) {
  PreservedAnalyses PA;
  auto &Ctx = M.getContext();

  SmallVector<Function *, 8> todo;
  for (Function &F : M)
    if (F.isDeclaration() && F.getName().starts_with("_Z") &&
        F.getName().contains("work_group_"))
      todo.push_back(&F);

  for (Function *F : todo) {
    // _Z<len><name><params>
    StringRef mangled = F->getName().drop_front(2);
    unsigned len = 0;
    if (mangled.consumeInteger(10, len) || mangled.size() < len)
      continue;
    StringRef name = mangled.take_front(len);
    StringRef params = mangled.drop_front(len);
    if (!name.consume_front("work_group_"))
      continue;

    Type *T = F->getReturnType();
    bool is_float = T->isFloatingPointTy();
    if (!T->isIntegerTy() && !is_float)
      continue;
    // the value's type code, without the size_t local ids of a broadcast
    StringRef code = params.drop_back(F->arg_size() - 1);
    bool is_signed = code == "i" || code == "l";

    enum { Reduce, Inclusive, Exclusive, Broadcast } kind;
    StringRef op;
    if (name == "broadcast") {
      kind = Broadcast;
    } else if (name == "any" || name == "all") {
      kind = Reduce;
      op = name;
    } else if (name.consume_front("reduce_")) {
      kind = Reduce;
      op = name;
    } else if (name.consume_front("scan_inclusive_")) {
      kind = Inclusive;
      op = name;
    } else if (name.consume_front("scan_exclusive_")) {
      kind = Exclusive;
      op = name;
    } else {
      continue;
    }
    if (kind != Broadcast && op != "add" && op != "min" && op != "max" &&
        op != "any" && op != "all")
      continue;

    // one __local array per value type
    std::string scratch_name = ("__clspv_work_group_scratch_" + code).str();
    auto *ArrTy = ArrayType::get(T, kMaxSubGroups);
    auto *Scratch = M.getGlobalVariable(scratch_name, true);
    if (!Scratch)
      Scratch = new GlobalVariable(
          M, ArrTy, false, GlobalValue::InternalLinkage, UndefValue::get(ArrTy),
          scratch_name, nullptr, GlobalValue::NotThreadLocal,
          clspv::AddressSpace::Local);

    Builder W(M, F);
    IRBuilder<> &B = W.B;
    F->setLinkage(GlobalValue::InternalLinkage);
    F->setCallingConv(CallingConv::SPIR_FUNC);
    auto *Entry = BasicBlock::Create(Ctx, "entry", F);
    B.SetInsertPoint(Entry);
    Value *X = F->getArg(0);
    auto slot = [&](Value *i) {
      return B.CreateInBoundsGEP(ArrTy, Scratch, {B.getInt32(0), i});
    };

    if (kind == Broadcast) {
      // the chosen work-item's value goes through slot 0
      Value *target = F->getArg(1);
      if (F->arg_size() > 2) {
        Value *ls0 = W.call("_Z14get_local_sizej", W.Int64Ty, {B.getInt32(0)});
        Value *t = F->getArg(2);
        if (F->arg_size() > 3) {
          Value *ls1 =
              W.call("_Z14get_local_sizej", W.Int64Ty, {B.getInt32(1)});
          t = B.CreateAdd(t, B.CreateMul(ls1, F->getArg(3)));
        }
        target = B.CreateAdd(target, B.CreateMul(ls0, t));
      }
      W.barrier();
      Value *me = W.workItem("_Z19get_local_linear_idv", W.Int64Ty);
      auto *Store = BasicBlock::Create(Ctx, "store", F);
      auto *Join = BasicBlock::Create(Ctx, "join", F);
      B.CreateCondBr(B.CreateICmpEQ(me, target), Store, Join);
      B.SetInsertPoint(Store);
      B.CreateStore(X, slot(B.getInt32(0)));
      B.CreateBr(Join);
      B.SetInsertPoint(Join);
      W.barrier();
      B.CreateRet(B.CreateLoad(T, slot(B.getInt32(0))));
      continue;
    }

    // combine two values with the operation
    auto combine = [&](Value *a, Value *b) -> Value * {
      if (op == "add")
        return is_float ? B.CreateFAdd(a, b) : B.CreateAdd(a, b);
      if (op == "any")
        return B.CreateOr(a, b);
      if (op == "all")
        return B.CreateAnd(a, b);
      Value *lt = is_float     ? B.CreateFCmpOLT(a, b)
                  : is_signed  ? B.CreateICmpSLT(a, b)
                               : B.CreateICmpULT(a, b);
      return op == "min" ? B.CreateSelect(lt, a, b) : B.CreateSelect(lt, b, a);
    };
    Value *identity;
    if (op == "add" || op == "any")
      identity = Constant::getNullValue(T);
    else if (op == "all")
      identity = ConstantInt::get(T, 1);
    else if (is_float)
      identity = ConstantFP::getInfinity(T, op == "max");
    else if (op == "min")
      identity = ConstantInt::get(T, is_signed ? APInt::getSignedMaxValue(
                                                     T->getIntegerBitWidth())
                                               : APInt::getMaxValue(
                                                     T->getIntegerBitWidth()));
    else
      identity = ConstantInt::get(T, is_signed ? APInt::getSignedMinValue(
                                                     T->getIntegerBitWidth())
                                               : APInt::getMinValue(
                                                     T->getIntegerBitWidth()));

    // within the sub-group first
    Value *s;
    if (op == "any" || op == "all")
      s = W.call(mangle(("sub_group_" + op).str(), "i"), T, {X});
    else {
      const char *sg = kind == Reduce      ? "sub_group_reduce_"
                       : kind == Inclusive ? "sub_group_scan_inclusive_"
                                           : "sub_group_scan_exclusive_";
      s = W.call(mangle((sg + op).str(), code), T, {X});
    }
    // what the sub-group adds up to, from one of its work-items
    Value *total = kind == Exclusive ? combine(s, X) : s;
    Value *lane = W.workItem("_Z22get_sub_group_local_idv", W.Int32Ty);
    Value *sgid = W.workItem("_Z16get_sub_group_idv", W.Int32Ty);
    Value *writer = kind == Reduce
                        ? B.getInt32(0)
                        : B.CreateSub(W.workItem("_Z18get_sub_group_sizev",
                                                 W.Int32Ty),
                                      B.getInt32(1));
    W.barrier();
    auto *Store = BasicBlock::Create(Ctx, "store", F);
    auto *Join = BasicBlock::Create(Ctx, "join", F);
    B.CreateCondBr(B.CreateICmpEQ(lane, writer), Store, Join);
    B.SetInsertPoint(Store);
    B.CreateStore(total, slot(sgid));
    B.CreateBr(Join);
    B.SetInsertPoint(Join);
    W.barrier();

    // then across sub-groups: all of them for a reduction, the earlier ones
    // for a scan
    Value *count = kind == Reduce
                       ? W.workItem("_Z18get_num_sub_groupsv", W.Int32Ty)
                       : sgid;
    auto *Head = BasicBlock::Create(Ctx, "head", F);
    auto *Body = BasicBlock::Create(Ctx, "body", F);
    auto *Exit = BasicBlock::Create(Ctx, "exit", F);
    B.CreateBr(Head);
    B.SetInsertPoint(Head);
    PHINode *i = B.CreatePHI(W.Int32Ty, 2);
    PHINode *acc = B.CreatePHI(T, 2);
    i->addIncoming(B.getInt32(0), Join);
    acc->addIncoming(identity, Join);
    B.CreateCondBr(B.CreateICmpULT(i, count), Body, Exit);
    B.SetInsertPoint(Body);
    Value *next = combine(acc, B.CreateLoad(T, slot(i)));
    i->addIncoming(B.CreateAdd(i, B.getInt32(1)), Body);
    acc->addIncoming(next, Body);
    B.CreateBr(Head);
    B.SetInsertPoint(Exit);
    B.CreateRet(kind == Reduce ? acc : combine(acc, s));
  }
  return PA;
}
