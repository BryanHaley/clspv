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

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

#include "SelectDynamicAllocaIndexPass.h"

using namespace llvm;

namespace {
const uint64_t MaxElements = 32;

// The run-time index of a GEP into the array, or null.
Value *DynamicIndex(GetElementPtrInst *GEP, ArrayType *AT) {
  Type *Src = GEP->getSourceElementType();
  if (Src == AT && GEP->getNumIndices() == 2) {
    auto *First = dyn_cast<ConstantInt>(GEP->getOperand(1));
    if (First && First->isZero() && !isa<Constant>(GEP->getOperand(2)))
      return GEP->getOperand(2);
  }
  if (Src == AT->getElementType() && GEP->getNumIndices() == 1 &&
      !isa<Constant>(GEP->getOperand(1)))
    return GEP->getOperand(1);
  return nullptr;
}
} // namespace

PreservedAnalyses
clspv::SelectDynamicAllocaIndexPass::run(Module &M, ModuleAnalysisManager &) {
  PreservedAnalyses PA;

  SmallVector<std::pair<AllocaInst *, ArrayType *>, 8> Allocas;
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto *A = dyn_cast<AllocaInst>(&I)) {
          auto *AT = dyn_cast<ArrayType>(A->getAllocatedType());
          if (AT && AT->getElementType()->isPointerTy() &&
              AT->getNumElements() <= MaxElements)
            Allocas.push_back({A, AT});
        }

  for (auto [A, AT] : Allocas) {
    SmallVector<GetElementPtrInst *, 8> GEPs;
    for (auto *U : A->users()) {
      auto *GEP = dyn_cast<GetElementPtrInst>(U);
      if (!GEP || !DynamicIndex(GEP, AT))
        continue;
      bool OnlyLoads = all_of(GEP->users(), [AT](User *L) {
        return isa<LoadInst>(L) && L->getType() == AT->getElementType();
      });
      if (OnlyLoads)
        GEPs.push_back(GEP);
    }

    for (auto *GEP : GEPs) {
      Value *Idx = DynamicIndex(GEP, AT);
      SmallVector<LoadInst *, 4> Loads;
      for (auto *U : GEP->users())
        Loads.push_back(cast<LoadInst>(U));
      for (auto *L : Loads) {
        IRBuilder<> B(L);
        Value *Zero = ConstantInt::get(Idx->getType(), 0);
        auto Element = [&](uint64_t i) {
          Value *At = B.CreateGEP(
              AT, A, {Zero, ConstantInt::get(Idx->getType(), i)});
          return B.CreateLoad(AT->getElementType(), At);
        };
        Value *V = Element(0);
        for (uint64_t i = 1; i < AT->getNumElements(); i++)
          V = B.CreateSelect(
              B.CreateICmpEQ(Idx, ConstantInt::get(Idx->getType(), i)),
              Element(i), V);
        L->replaceAllUsesWith(V);
        L->eraseFromParent();
      }
      GEP->eraseFromParent();
    }
  }

  return PA;
}
