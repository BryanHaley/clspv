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

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Support/raw_ostream.h"

#include "clspv/AddressSpace.h"
#include "clspv/Option.h"
#include "clspv/PushConstant.h"

#include "ClusterProgramScopeVars.h"
#include "NormalizeGlobalVariable.h"
#include "PushConstant.h"

using namespace llvm;

bool clspv::IsProgramScopeVariable(const GlobalVariable &GV) {
  return GV.getType()->getAddressSpace() == AddressSpace::Global &&
         !IsCompilerGeneratedConstVar(GV) &&
         !GV.getName().starts_with("clspv") &&
         !GV.getName().starts_with("llvm.");
}

namespace {

} // namespace

// With physical storage buffers a pointer held in memory is a 64-bit address:
// load and store it as one
bool clspv::PointersInMemoryAsIntegers(Module &M) {
  bool changed = false;
  auto *Int64Ty = Type::getInt64Ty(M.getContext());
  auto inMemory = [](Value *Ptr) {
    unsigned AS = Ptr->getType()->getPointerAddressSpace();
    return AS == clspv::AddressSpace::Global ||
           AS == clspv::AddressSpace::Constant ||
           AS == clspv::AddressSpace::Local;
  };
  auto isAddress = [](Type *Ty) {
    if (!Ty->isPointerTy())
      return false;
    unsigned AS = Ty->getPointerAddressSpace();
    return AS == clspv::AddressSpace::Global ||
           AS == clspv::AddressSpace::Constant;
  };
  for (Function &F : M) {
    SmallVector<Instruction *, 8> todo;
    for (Instruction &I : instructions(F)) {
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        if (isAddress(LI->getType()) && inMemory(LI->getPointerOperand()))
          todo.push_back(LI);
      } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
        if (isAddress(SI->getValueOperand()->getType()) &&
            inMemory(SI->getPointerOperand()))
          todo.push_back(SI);
      }
    }
    // and compares them as addresses
    for (Instruction &I : instructions(F))
      if (auto *Cmp = dyn_cast<ICmpInst>(&I))
        if (isAddress(Cmp->getOperand(0)->getType()))
          todo.push_back(Cmp);
    for (Instruction *I : todo) {
      IRBuilder<> B(I);
      if (auto *Cmp = dyn_cast<ICmpInst>(I)) {
        Value *L = B.CreatePtrToInt(Cmp->getOperand(0), Int64Ty);
        Value *R = B.CreatePtrToInt(Cmp->getOperand(1), Int64Ty);
        Cmp->replaceAllUsesWith(B.CreateICmp(Cmp->getPredicate(), L, R));
        Cmp->eraseFromParent();
        changed = true;
        continue;
      }
      if (auto *LI = dyn_cast<LoadInst>(I)) {
        auto *NewLoad = B.CreateAlignedLoad(Int64Ty, LI->getPointerOperand(),
                                            LI->getAlign(), LI->isVolatile());
        LI->replaceAllUsesWith(B.CreateIntToPtr(NewLoad, LI->getType()));
      } else {
        auto *SI = cast<StoreInst>(I);
        B.CreateAlignedStore(B.CreatePtrToInt(SI->getValueOperand(), Int64Ty),
                             SI->getPointerOperand(), SI->getAlign(),
                             SI->isVolatile());
      }
      I->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

PreservedAnalyses
clspv::PhysicalPointersInMemoryPass::run(Module &M, ModuleAnalysisManager &) {
  if (Option::PhysicalStorageBuffers())
    PointersInMemoryAsIntegers(M);
  return PreservedAnalyses::none();
}

namespace {

// OpenCL's NULL is a cast of the generic null, which is zero in every address
// space; LLVM keeps the cast as targets may differ, and the SPIR-V writer has
// no generic pointers
void FoldNullAddrSpaceCasts(Module &M) {
  for (Function &F : M) {
    SmallVector<Instruction *, 4> dead;
    for (Instruction &I : instructions(F)) {
      if (auto *ASC = dyn_cast<AddrSpaceCastInst>(&I)) {
        if (isa<ConstantPointerNull>(ASC->getPointerOperand())) {
          ASC->replaceAllUsesWith(
              ConstantPointerNull::get(cast<PointerType>(ASC->getType())));
          dead.push_back(ASC);
          continue;
        }
      }
      for (Use &U : I.operands())
        if (auto *CE = dyn_cast<ConstantExpr>(U.get()))
          if (CE->getOpcode() == Instruction::AddrSpaceCast &&
              isa<ConstantPointerNull>(CE->getOperand(0)))
            U.set(ConstantPointerNull::get(cast<PointerType>(CE->getType())));
    }
    for (Instruction *I : dead)
      I->eraseFromParent();
  }
}

} // namespace

namespace {

struct Layout {
  const DataLayout &DL;
  DenseMap<const GlobalVariable *, uint64_t> offsets;
  std::vector<uint8_t> bytes;
  // (object offset, pointer offset)
  SmallVector<std::pair<uint64_t, uint64_t>, 4> relocations;

  // Writes C at byte offset |at|; zero needs nothing, as the bytes start
  // zeroed. Returns false for what can't be written.
  bool write(const Constant *C, uint64_t at) {
    if (isa<UndefValue>(C) || C->isNullValue())
      return true;
    // vectors element by element, splats included
    if (auto *VT = dyn_cast<FixedVectorType>(C->getType())) {
      uint64_t stride = DL.getTypeAllocSize(VT->getElementType());
      for (unsigned i = 0; i < VT->getNumElements(); i++)
        if (!write(C->getAggregateElement(i), at + i * stride))
          return false;
      return true;
    }
    if (auto *CI = dyn_cast<ConstantInt>(C))
      return writeInt(CI->getValue(), at);
    if (auto *CF = dyn_cast<ConstantFP>(C))
      return writeInt(CF->getValueAPF().bitcastToAPInt(), at);
    if (auto *CDS = dyn_cast<ConstantDataSequential>(C)) {
      uint64_t stride = DL.getTypeAllocSize(CDS->getElementType());
      for (unsigned i = 0; i < CDS->getNumElements(); i++)
        if (!write(CDS->getElementAsConstant(i), at + i * stride))
          return false;
      return true;
    }
    if (auto *CS = dyn_cast<ConstantStruct>(C)) {
      auto *SL = DL.getStructLayout(CS->getType());
      for (unsigned i = 0; i < CS->getNumOperands(); i++)
        if (!write(CS->getOperand(i), at + SL->getElementOffset(i)))
          return false;
      return true;
    }
    if (isa<ConstantArray>(C)) {
      uint64_t stride = DL.getTypeAllocSize(C->getType()->getArrayElementType());
      for (unsigned i = 0; i < C->getNumOperands(); i++)
        if (!write(cast<Constant>(C->getOperand(i)), at + i * stride))
          return false;
      return true;
    }
    if (auto *CE = dyn_cast<ConstantExpr>(C)) {
      if (CE->getOpcode() == Instruction::AddrSpaceCast)
        return write(CE->getOperand(0), at);
    }
    if (C->getType()->isPointerTy()) {
      // the address of another program-scope variable, filled in at run time
      APInt off(64, 0);
      const Value *Base = C->stripAndAccumulateConstantOffsets(DL, off, true);
      auto *GV = dyn_cast<GlobalVariable>(Base);
      if (!GV || !offsets.count(GV))
        return false;
      relocations.push_back({offsets[GV] + off.getZExtValue(), at});
      return true;
    }
    return false;
  }

  bool writeInt(const APInt &V, uint64_t at) {
    for (unsigned b = 0; b < V.getBitWidth() / 8; b++)
      bytes[at + b] = (uint8_t)V.extractBitsAsZExtValue(8, b * 8);
    return true;
  }
};

// SVM pointers are host addresses everywhere a kernel can see them; only a
// memory access needs the device address, which is the arena's device base
// plus the same offset. So pointers made from integers (kernel arguments,
// pointers loaded from memory) move into the device range, and pointers made
// into integers (stored, compared, subtracted) move back.
void TranslateSVMPointers(Module &M) {
  auto *Int64Ty = Type::getInt64Ty(M.getContext());
  auto isAddress = [](Type *Ty) {
    if (!Ty->isPointerTy())
      return false;
    unsigned AS = Ty->getPointerAddressSpace();
    return AS == clspv::AddressSpace::Global ||
           AS == clspv::AddressSpace::Constant;
  };
  for (Function &F : M) {
    SmallVector<Instruction *, 8> todo;
    for (Instruction &I : instructions(F))
      if ((isa<IntToPtrInst>(I) && isAddress(I.getType())) ||
          (isa<PtrToIntInst>(I) && isAddress(I.getOperand(0)->getType())))
        todo.push_back(&I);
    for (Instruction *I : todo) {
      bool to_device = isa<IntToPtrInst>(I);
      IRBuilder<> B(I);
      auto *PCPtr = clspv::GetPushConstantPointer(I->getParent(),
                                                  clspv::PushConstant::SVMArena);
      Value *Arena = B.CreateLoad(FixedVectorType::get(Int64Ty, 4), PCPtr);
      Value *Host = B.CreateExtractElement(Arena, B.getInt32(0));
      Value *Dev = B.CreateExtractElement(Arena, B.getInt32(1));
      Value *Size = B.CreateExtractElement(Arena, B.getInt32(2));
      Value *From = to_device ? Host : Dev;
      Value *Delta = to_device ? B.CreateSub(Dev, Host) : B.CreateSub(Host, Dev);
      if (to_device) {
        Value *X = B.CreateZExtOrTrunc(I->getOperand(0), Int64Ty);
        Value *In = B.CreateICmpULT(B.CreateSub(X, From), Size);
        Value *Moved = B.CreateSelect(In, B.CreateAdd(X, Delta), X);
        I->setOperand(0, B.CreateZExtOrTrunc(Moved, I->getOperand(0)->getType()));
      } else {
        SmallVector<Use *, 4> uses;
        for (Use &U : I->uses())
          uses.push_back(&U);
        B.SetInsertPoint(I->getNextNode());
        Value *X = B.CreateZExtOrTrunc(I, Int64Ty);
        Value *In = B.CreateICmpULT(B.CreateSub(X, From), Size);
        Value *Moved = B.CreateSelect(In, B.CreateAdd(X, Delta), X);
        Value *Back = B.CreateZExtOrTrunc(Moved, I->getType());
        for (Use *U : uses)
          U->set(Back);
      }
    }
  }
}

} // namespace

PreservedAnalyses clspv::ClusterProgramScopeVars::run(Module &M,
                                                      ModuleAnalysisManager &) {
  PreservedAnalyses PA;
  FoldNullAddrSpaceCasts(M);
  if (Option::PhysicalStorageBuffers())
    PointersInMemoryAsIntegers(M);
  if (!ShouldDeclareProgramScopeVariablesPointerPushConstant(M)) {
    if (Option::SVMArena())
      TranslateSVMPointers(M);
    return PA;
  }

  const DataLayout &DL = M.getDataLayout();
  Layout L{DL, {}, {}, {}};
  SmallVector<GlobalVariable *, 8> vars;
  uint64_t size = 0;
  for (GlobalVariable &GV : M.globals()) {
    if (!IsProgramScopeVariable(GV))
      continue;
    uint64_t align = std::max<uint64_t>(DL.getPreferredAlign(&GV).value(), 1);
    size = alignTo(size, align);
    L.offsets[&GV] = size;
    size += DL.getTypeAllocSize(GV.getValueType());
    vars.push_back(&GV);
  }
  L.bytes.assign(size, 0);
  for (GlobalVariable *GV : vars) {
    if (GV->hasInitializer() && !L.write(GV->getInitializer(), L.offsets[GV])) {
      errs() << "error: unsupported initializer for program-scope variable "
             << GV->getName() << ": " << *GV->getInitializer() << "\n";
      llvm_unreachable("unsupported program-scope variable initializer");
    }
  }

  // every use becomes the buffer's address plus the variable's offset
  SmallVector<Constant *, 8> consts(vars.begin(), vars.end());
  convertUsersOfConstantsToInstructions(consts);
  auto *Int8Ty = Type::getInt8Ty(M.getContext());
  auto *PtrTy = PointerType::get(M.getContext(), AddressSpace::Global);
  for (GlobalVariable *GV : vars) {
    SmallVector<Use *, 8> uses;
    for (Use &U : GV->uses())
      if (isa<Instruction>(U.getUser()))
        uses.push_back(&U);
    for (Use *U : uses) {
      auto *I = cast<Instruction>(U->getUser());
      BasicBlock::iterator at = I->getIterator();
      if (auto *Phi = dyn_cast<PHINode>(I))
        at = Phi->getIncomingBlock(*U)->getTerminator()->getIterator();
      auto *BB = at->getParent();
      auto *PCPtr =
          GetPushConstantPointer(BB, PushConstant::ProgramScopeVariablesPointer);
      IRBuilder<> B(BB, at);
      Value *Base = B.CreateIntToPtr(
          B.CreateLoad(B.getInt64Ty(), PCPtr), PtrTy);
      U->set(B.CreateInBoundsGEP(Int8Ty, Base, B.getInt64(L.offsets[GV])));
    }
  }
  for (GlobalVariable *GV : vars)
    GV->setInitializer(nullptr);
  for (GlobalVariable *GV : vars) {
    GV->removeDeadConstantUsers();
    GV->eraseFromParent();
  }

  // for SPIRVProducerPass to reflect: the size, then the bytes up to the last
  // non-zero one, as a SPIR-V string can't hold a large array
  size_t used = L.bytes.size();
  while (used && !L.bytes[used - 1])
    used--;
  std::string hex;
  raw_string_ostream os(hex);
  for (size_t b = 0; b < used; b++)
    os << format_hex_no_prefix(L.bytes[b], 2);
  auto &C = M.getContext();
  auto *Int32Ty = Type::getInt32Ty(C);
  auto *MD = M.getOrInsertNamedMetadata(ProgramScopeVariablesMetadataName());
  MD->addOperand(MDNode::get(
      C, {MDString::get(C, os.str()),
          ConstantAsMetadata::get(ConstantInt::get(Int32Ty, size))}));
  for (auto [obj, ptr] : L.relocations)
    MD->addOperand(MDNode::get(
        C, {ConstantAsMetadata::get(ConstantInt::get(Int32Ty, obj)),
            ConstantAsMetadata::get(ConstantInt::get(Int32Ty, ptr))}));
  if (Option::SVMArena())
    TranslateSVMPointers(M);
  return PA;
}

PreservedAnalyses
clspv::PhysicalPointersLatePass::run(Module &M, ModuleAnalysisManager &) {
  // instcombine folds a pointer made from a loaded integer back into a
  // pointer load, so once more before SPIR-V; moving SVM pointers again
  // changes nothing already moved
  if (Option::PhysicalStorageBuffers()) {
    FoldNullAddrSpaceCasts(M);
    PointersInMemoryAsIntegers(M);
    if (Option::SVMArena())
      TranslateSVMPointers(M);
  }
  return PreservedAnalyses::none();
}
