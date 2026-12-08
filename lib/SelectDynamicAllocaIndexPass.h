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

#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#ifndef _CLSPV_LIB_SELECT_DYNAMIC_ALLOCA_INDEX_PASS_H
#define _CLSPV_LIB_SELECT_DYNAMIC_ALLOCA_INDEX_PASS_H

namespace clspv {
// Turns a load at a run-time index of a small private array of pointers into
// a chain of selects over loads at constant indices, so SROA can remove the
// array. SPIR-V has no type for an array of pointers.
struct SelectDynamicAllocaIndexPass
    : llvm::OptionalPassInfoMixin<SelectDynamicAllocaIndexPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};
} // namespace clspv

#endif // _CLSPV_LIB_SELECT_DYNAMIC_ALLOCA_INDEX_PASS_H
