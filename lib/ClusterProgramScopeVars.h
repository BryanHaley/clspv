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

#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#ifndef _CLSPV_LIB_CLUSTER_PROGRAM_SCOPE_VARS_H
#define _CLSPV_LIB_CLUSTER_PROGRAM_SCOPE_VARS_H

namespace clspv {

// Program-scope __global variables of the program, which live in one buffer
// that the runtime keeps for the program's lifetime.
bool IsProgramScopeVariable(const llvm::GlobalVariable &GV);

// The name of the metadata that carries the buffer's initial bytes as hex (up
// to the last non-zero one) and its size, then a pair of (object offset,
// pointer offset) for each pointer in it.
inline const char *ProgramScopeVariablesMetadataName() {
  return "clspv.program_scope_variables";
}

// With physical storage buffers, puts the program-scope variables in one
// buffer whose address is a push constant.
struct ClusterProgramScopeVars
    : llvm::OptionalPassInfoMixin<ClusterProgramScopeVars> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

// With physical storage buffers, pointers loaded, stored and compared are
// 64-bit integers, as other passes would split a pointer in memory.
bool PointersInMemoryAsIntegers(llvm::Module &M);
struct PhysicalPointersInMemoryPass
    : llvm::OptionalPassInfoMixin<PhysicalPointersInMemoryPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};
// The same, and moving SVM pointers, just before SPIR-V is written.
struct PhysicalPointersLatePass
    : llvm::OptionalPassInfoMixin<PhysicalPointersLatePass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

} // namespace clspv

#endif // _CLSPV_LIB_CLUSTER_PROGRAM_SCOPE_VARS_H
