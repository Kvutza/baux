#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace llvm;

static void writeJsonStr(raw_ostream &os, StringRef s) {
  os << '"';
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      os << "\\\"";
      break;
    case '\\':
      os << "\\\\";
      break;
    case '\b':
      os << "\\b";
      break;
    case '\f':
      os << "\\f";
      break;
    case '\n':
      os << "\\n";
      break;
    case '\r':
      os << "\\r";
      break;
    case '\t':
      os << "\\t";
      break;
    default:
      if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        os << buf;
      } else {
        os << static_cast<char>(c);
      }
    }
  }
  os << '"';
}

static std::string typeStr(Type *t) {
  std::string buf;
  raw_string_ostream rso(buf);
  t->print(rso);
  return buf;
}

static bool parseMmTy(StringRef tok, StringRef &out) {
  if (tok == "f32") {
    out = "f32";
    return true;
  }
  if (tok == "f16") {
    out = "f16";
    return true;
  }
  if (tok == "b16") {
    out = "bf16";
    return true;
  }
  return false;
}

static bool parseMmSpace(StringRef tok, StringRef &out) {
  if (tok == "tg") {
    out = "tgroup";
    return true;
  }
  if (tok == "dv") {
    out = "device";
    return true;
  }
  return false;
}

/// Emits a typed Layer-2 effect/precision JSON summary for known AIR and
/// Metal 4 TensorOps intrinsics. Returns false (fail-closed) when unknown.
static bool emitIntrinsicEffect(raw_ostream &os, StringRef name) {
  if (name == "air.wg.barrier") {
    os << "{\"kind\":\"barrier\"}";
    return true;
  }
  if (name == "air.simd_shuffle_down.f32" ||
      name == "air.simd_shuffle_down.f16" ||
      name == "air.simd_shuffle_down.i32" ||
      name == "air.simd_shuffle_down.u.i32" ||
      name == "air.simd_shuffle_down.s.i32" ||
      name == "air.simd_shuffle_xor.f32" || name == "air.simd_max.f32" ||
      name == "air.simd_sum.f32") {
    os << "{\"kind\":\"simd\",\"op\":";
    writeJsonStr(os, name);
    os << "}";
    return true;
  }
  if (name == "air.fma.f32" || name == "air.fma.f16" ||
      name == "air.rsqrt.f32" || name == "air.exp2.f32" ||
      name == "air.log2.f32" || name == "air.fmax.f32" ||
      name == "air.fmin.f32" || name == "air.fabs.f32" ||
      name == "air.sqrt.f32" || name == "air.convert.f.f32.u.i32") {
    os << "{\"kind\":\"fp\",\"op\":";
    writeJsonStr(os, name);
    os << ",\"fast\":false}";
    return true;
  }
  if (name.starts_with("air.atomic.")) {
    os << "{\"kind\":\"atomic\",\"op\":";
    writeJsonStr(os, name);
    os << "}";
    return true;
  }
  if (name == "air.fast_exp2.f32" || name == "air.fast_log2.f32" ||
      name == "air.fast_fmax.f32" || name == "air.fast_fmin.f32" ||
      name == "air.fast_fabs.f32" || name == "air.fast_rsqrt.f32" ||
      name == "air.fast_sqrt.f32") {
    os << "{\"kind\":\"fp\",\"op\":";
    writeJsonStr(os, name);
    os << ",\"fast\":true}";
    return true;
  }
  if (name.starts_with("air.simdgroup_matrix_8x8_")) {
    os << "{\"kind\":\"simd\",\"op\":";
    writeJsonStr(os, name);
    os << "}";
    return true;
  }
  if (name == "air.max.u.i32" || name == "air.min.u.i32" ||
      name == "air.get_simdgroup_size.i32" ||
      name == "air.get_descriptor_size_tensor") {
    os << "{\"kind\":\"pure\",\"op\":";
    writeJsonStr(os, name);
    os << "}";
    return true;
  }
  if (name == "air.init_strided_private_tensor.i32.local") {
    os << "{\"kind\":\"tensor_meta\",\"space\":\"tgroup\"}";
    return true;
  }
  if (name == "air.init_strided_private_tensor.i32.global") {
    os << "{\"kind\":\"tensor_meta\",\"space\":\"device\"}";
    return true;
  }
  if (name == "air.get_extent_private_tensor.i32" ||
      name == "air.slice_private_tensor_private_tensor.s.i32") {
    os << "{\"kind\":\"tensor_meta\",\"space\":\"inherit\"}";
    return true;
  }
  if (name == "__tensorops_impl_matmul2d_op_cooperative_tensor_init" ||
      name == "__tensorops_impl_matmul2d_op_cooperative_tensor_data_size" ||
      name ==
          "__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer") {
    os << "{\"kind\":\"coop_meta\"}";
    return true;
  }
  if (name.starts_with(
          "__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_")) {
    StringRef raw = name.drop_front(strlen(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_"));
    StringRef dt;
    if (!parseMmTy(raw, dt))
      return false;
    os << "{\"kind\":\"coop_store\",\"space\":\"tgroup\",\"dtype\":";
    writeJsonStr(os, dt);
    os << "}";
    return true;
  }
  if (name.starts_with("__tensorops_impl_matmul2d_op_run_cooperative_") &&
      name.ends_with("_v2")) {
    StringRef mid = name.drop_front(
                            strlen("__tensorops_impl_matmul2d_op_run_cooperative_"))
                        .drop_back(3);
    SmallVector<StringRef, 6> parts;
    mid.split(parts, '_');
    StringRef ls, lt, rs, rt, at;
    if (parts.size() != 5 || !parseMmSpace(parts[0], ls) ||
        !parseMmTy(parts[1], lt) || !parseMmSpace(parts[2], rs) ||
        !parseMmTy(parts[3], rt) || !parseMmTy(parts[4], at)) {
      return false;
    }
    os << "{\"kind\":\"matmul2d\",\"lhs_space\":";
    writeJsonStr(os, ls);
    os << ",\"lhs_ty\":";
    writeJsonStr(os, lt);
    os << ",\"rhs_space\":";
    writeJsonStr(os, rs);
    os << ",\"rhs_ty\":";
    writeJsonStr(os, rt);
    os << ",\"acc_ty\":";
    writeJsonStr(os, at);
    os << "}";
    return true;
  }
  if (name.starts_with("llvm.lifetime.")) {
    os << "{\"kind\":\"lifetime\"}";
    return true;
  }
  if (name.starts_with("llvm.memcpy.")) {
    os << "{\"kind\":\"memcpy\"}";
    return true;
  }
  return false;
}

static void collectTgGlobals(const Value *v,
                             std::set<const GlobalVariable *> &out,
                             std::set<const Value *> &seen) {
  if (!v || !seen.insert(v).second)
    return;
  if (auto *gv = dyn_cast<GlobalVariable>(v)) {
    if (gv->getAddressSpace() == 3)
      out.insert(gv);
    return;
  }
  if (auto *op = dyn_cast<Operator>(v)) {
    for (const Use &u : op->operands()) {
      collectTgGlobals(u.get(), out, seen);
    }
  }
}

static void emitValueRef(raw_ostream &os, const Value *v,
                         const std::map<const Value *, int> &ids,
                         const DataLayout &dl) {
  auto it = ids.find(v);
  if (it != ids.end()) {
    os << "{\"kind\":\"ssa\",\"id\":" << it->second << "}";
    return;
  }
  if (auto *ci = dyn_cast<ConstantInt>(v)) {
    os << "{\"kind\":\"int\",\"bits\":" << ci->getBitWidth()
       << ",\"value\":" << ci->getSExtValue() << "}";
    return;
  }
  if (auto *cf = dyn_cast<ConstantFP>(v)) {
    SmallString<32> s;
    cf->getValueAPF().toString(s);
    os << "{\"kind\":\"fp\",\"fp_val\":";
    writeJsonStr(os, s);
    os << "}";
    return;
  }
  if (auto *gv = dyn_cast<GlobalVariable>(v)) {
    os << "{\"kind\":\"global\",\"addrspace\":" << gv->getAddressSpace()
       << ",\"name\":";
    writeJsonStr(os, gv->getName());
    os << "}";
    return;
  }
  if (auto *ce = dyn_cast<ConstantExpr>(v);
      ce && ce->getType()->isPointerTy()) {
    unsigned bits = dl.getPointerSizeInBits(ce->getType()->getPointerAddressSpace());
    APInt off(bits, 0);
    const Value *base = ce->stripAndAccumulateConstantOffsets(dl, off, true);
    if (auto *gv = dyn_cast<GlobalVariable>(base)) {
      os << "{\"kind\":\"const_ptr\",\"addrspace\":" << gv->getAddressSpace()
         << ",\"name\":";
      writeJsonStr(os, gv->getName());
      os << ",\"offset\":" << off.getSExtValue() << "}";
      return;
    }
  }
  if (auto *bb = dyn_cast<BasicBlock>(v)) {
    os << "{\"kind\":\"bb\",\"name\":";
    writeJsonStr(os, bb->getName());
    os << "}";
    return;
  }
  os << "{\"kind\":\"other\",\"type\":";
  writeJsonStr(os, typeStr(v->getType()));
  os << "}";
}

static void emitFmf(raw_ostream &os, const Instruction &inst) {
  auto *fpmo = dyn_cast<FPMathOperator>(&inst);
  if (!fpmo || !fpmo->getFastMathFlags().any()) {
    os << "[]";
    return;
  }
  FastMathFlags f = fpmo->getFastMathFlags();
  std::vector<const char *> flags;
  if (f.allowReassoc())
    flags.push_back("reassoc");
  if (f.noNaNs())
    flags.push_back("nnan");
  if (f.noInfs())
    flags.push_back("ninf");
  if (f.noSignedZeros())
    flags.push_back("nsz");
  if (f.allowReciprocal())
    flags.push_back("arcp");
  if (f.allowContract())
    flags.push_back("contract");
  if (f.approxFunc())
    flags.push_back("afn");
  os << '[';
  for (size_t i = 0; i < flags.size(); ++i) {
    if (i)
      os << ',';
    writeJsonStr(os, flags[i]);
  }
  os << ']';
}

static void emitFunction(raw_ostream &os, Function &fn, const DataLayout &dl,
                         const std::map<unsigned, std::string> &airKinds) {
  std::map<const Value *, int> ids;
  int nextId = 0;
  for (Argument &arg : fn.args())
    ids[&arg] = nextId++;
  std::map<const BasicBlock *, int> bbIds;
  int nextBb = 0;
  for (BasicBlock &bb : fn) {
    bbIds[&bb] = nextBb++;
    for (Instruction &inst : bb) {
      if (!inst.getType()->isVoidTy())
        ids[&inst] = nextId++;
    }
  }

  std::set<const GlobalVariable *> tgSet;
  std::set<const Value *> seen;
  for (BasicBlock &bb : fn) {
    for (Instruction &inst : bb) {
      for (const Use &u : inst.operands()) {
        collectTgGlobals(u.get(), tgSet, seen);
      }
    }
  }

  DominatorTree dt(fn);
  LoopInfo li(dt);
  std::set<std::string> unknownIntr;
  int maxDepth = 0;
  uint64_t barriers = 0;
  uint64_t devLoads = 0, devStores = 0;
  uint64_t tgLoads = 0, tgStores = 0;
  uint64_t matmulOps = 0, fastFpOps = 0;
  std::map<int, uint64_t> barByDepth;
  for (BasicBlock &bb : fn) {
    Loop *lp = li.getLoopFor(&bb);
    int d = lp ? static_cast<int>(lp->getLoopDepth()) : 0;
    if (d > maxDepth)
      maxDepth = d;
    for (Instruction &inst : bb) {
      if (auto *ld = dyn_cast<LoadInst>(&inst)) {
        if (ld->getPointerAddressSpace() == 1)
          ++devLoads;
        else if (ld->getPointerAddressSpace() == 3)
          ++tgLoads;
      } else if (auto *st = dyn_cast<StoreInst>(&inst)) {
        if (st->getPointerAddressSpace() == 1)
          ++devStores;
        else if (st->getPointerAddressSpace() == 3)
          ++tgStores;
      } else if (auto *ci = dyn_cast<CallInst>(&inst)) {
        if (Function *callee = ci->getCalledFunction()) {
          StringRef cn = callee->getName();
          if (cn == "air.wg.barrier") {
            ++barriers;
            ++barByDepth[d];
          } else if (cn.starts_with(
                         "__tensorops_impl_matmul2d_op_run_cooperative_")) {
            ++matmulOps;
          } else if (cn == "air.fast_exp2.f32" || cn == "air.fast_log2.f32" ||
                     cn == "air.fast_fmax.f32") {
            ++fastFpOps;
          }
        }
      }
    }
  }

  os << "{\"name\":";
  writeJsonStr(os, fn.getName());

  os << ",\"params\":[";
  bool first = true;
  for (Argument &arg : fn.args()) {
    if (!first)
      os << ',';
    first = false;
    bool noAlias =
        arg.hasAttribute("air-buffer-no-alias") || arg.hasNoAliasAttr();
    os << "{\"id\":" << ids[&arg] << ",\"type\":";
    writeJsonStr(os, typeStr(arg.getType()));
    os << ",\"addrspace\":"
       << (arg.getType()->isPointerTy() ? arg.getType()->getPointerAddressSpace()
                                        : 0)
       << ",\"air_kind\":";
    if (auto it = airKinds.find(arg.getArgNo()); it != airKinds.end())
      writeJsonStr(os, it->second);
    else
      writeJsonStr(os, "unknown");
    os << ",\"noalias\":" << (noAlias ? "true" : "false")
       << ",\"readonly\":" << (arg.onlyReadsMemory() ? "true" : "false")
       << ",\"writeonly\":"
       << (arg.hasAttribute(Attribute::WriteOnly) ? "true" : "false") << "}";
  }
  os << "]";

  uint64_t tgTotal = 0;
  os << ",\"tg_allocs\":[";
  first = true;
  for (const GlobalVariable *gv : tgSet) {
    if (!first)
      os << ',';
    first = false;
    uint64_t bytes = dl.getTypeAllocSize(gv->getValueType());
    tgTotal += bytes;
    os << "{\"name\":";
    writeJsonStr(os, gv->getName());
    os << ",\"type\":";
    writeJsonStr(os, typeStr(gv->getValueType()));
    os << ",\"bytes\":" << bytes
       << ",\"align\":" << gv->getAlign().valueOrOne().value() << "}";
  }
  os << "],\"tg_total_bytes\":" << tgTotal;

  os << ",\"blocks\":[";
  first = true;
  for (BasicBlock &bb : fn) {
    if (!first)
      os << ',';
    first = false;
    Loop *lp = li.getLoopFor(&bb);
    int depth = lp ? static_cast<int>(lp->getLoopDepth()) : 0;
    bool isHeader = lp && lp->getHeader() == &bb;
    bool isLatch = lp && lp->isLoopLatch(&bb);
    auto *node = dt.getNode(&bb);
    auto *idom = (node && node->getIDom()) ? node->getIDom()->getBlock() : nullptr;

    os << "{\"id\":" << bbIds[&bb] << ",\"idom\":";
    if (idom)
      os << bbIds[idom];
    else
      os << "null";
    os << ",\"loop_depth\":" << depth
       << ",\"is_loop_header\":" << (isHeader ? "true" : "false")
       << ",\"is_loop_latch\":" << (isLatch ? "true" : "false")
       << ",\"preds\":[";
    bool pf = true;
    for (BasicBlock *p : predecessors(&bb)) {
      if (!pf)
        os << ',';
      pf = false;
      os << bbIds[p];
    }
    os << "],\"succs\":[";
    bool sf = true;
    for (BasicBlock *s : successors(&bb)) {
      if (!sf)
        os << ',';
      sf = false;
      os << bbIds[s];
    }
    os << "],\"insts\":[";
    bool inf = true;
    for (Instruction &inst : bb) {
      if (!inf)
        os << ',';
      inf = false;
      os << "{\"op\":";
      writeJsonStr(os, inst.getOpcodeName());
      if (auto it = ids.find(&inst); it != ids.end()) {
        os << ",\"id\":" << it->second;
      }
      os << ",\"type\":";
      writeJsonStr(os, typeStr(inst.getType()));

      if (auto *ld = dyn_cast<LoadInst>(&inst)) {
        os << ",\"addrspace\":" << ld->getPointerAddressSpace()
           << ",\"align\":" << ld->getAlign().value()
           << ",\"atomic\":" << (ld->isAtomic() ? "true" : "false");
      } else if (auto *st = dyn_cast<StoreInst>(&inst)) {
        os << ",\"addrspace\":" << st->getPointerAddressSpace()
           << ",\"align\":" << st->getAlign().value()
           << ",\"atomic\":" << (st->isAtomic() ? "true" : "false");
      } else if (auto *gep = dyn_cast<GetElementPtrInst>(&inst)) {
        os << ",\"addrspace\":" << gep->getAddressSpace()
           << ",\"src_elem_type\":";
        writeJsonStr(os, typeStr(gep->getSourceElementType()));
      } else if (auto *ic = dyn_cast<ICmpInst>(&inst)) {
        os << ",\"pred\":";
        writeJsonStr(os, CmpInst::getPredicateName(ic->getPredicate()));
      } else if (auto *ci = dyn_cast<CallInst>(&inst)) {
        Function *callee = ci->getCalledFunction();
        StringRef cname = callee ? callee->getName() : "<indirect>";
        os << ",\"callee\":";
        writeJsonStr(os, cname);
        if (callee) {
          std::string effBuf;
          raw_string_ostream effOs(effBuf);
          if (emitIntrinsicEffect(effOs, cname)) {
            os << ",\"effect\":" << effBuf;
          } else if (cname.starts_with("air.") ||
                     cname.starts_with("__tensorops_impl_")) {
            unknownIntr.insert(cname.str());
          }
        } else {
          unknownIntr.insert(cname.str());
        }
      }

      if (auto *phi = dyn_cast<PHINode>(&inst)) {
        os << ",\"incomings\":[";
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          if (i)
            os << ',';
          os << "{\"bb\":" << bbIds[phi->getIncomingBlock(i)] << ",\"val\":";
          emitValueRef(os, phi->getIncomingValue(i), ids, dl);
          os << "}";
        }
        os << "]";
      } else if (auto *br = dyn_cast<CondBrInst>(&inst)) {
        os << ",\"conditional\":true,\"cond\":";
        emitValueRef(os, br->getCondition(), ids, dl);
      } else if (isa<UncondBrInst>(&inst)) {
        os << ",\"conditional\":false";
      } else if (auto *sw = dyn_cast<SwitchInst>(&inst)) {
        os << ",\"cond\":";
        emitValueRef(os, sw->getCondition(), ids, dl);
        os << ",\"default_bb\":" << bbIds[sw->getDefaultDest()]
           << ",\"cases\":[";
        bool cf = true;
        for (auto &c : sw->cases()) {
          if (!cf)
            os << ',';
          cf = false;
          os << "{\"val\":" << c.getCaseValue()->getSExtValue()
             << ",\"bb\":" << bbIds[c.getCaseSuccessor()] << "}";
        }
        os << "]";
      }

      os << ",\"fmf\":";
      emitFmf(os, inst);

      os << ",\"operands\":[";
      unsigned nOps = inst.getNumOperands();
      if (isa<CallInst>(&inst))
        nOps = cast<CallInst>(&inst)->arg_size();
      for (unsigned i = 0; i < nOps; ++i) {
        if (i)
          os << ',';
        emitValueRef(os, inst.getOperand(i), ids, dl);
      }
      os << "]}";
    }
    os << "]}";
  }
  os << "],\"unknown_intrinsics\":[";
  first = true;
  for (const std::string &u : unknownIntr) {
    if (!first)
      os << ',';
    first = false;
    writeJsonStr(os, u);
  }
  os << "],\"stats\":{\"max_loop_depth\":" << maxDepth
     << ",\"barriers\":" << barriers << ",\"barriers_by_depth\":{";
  first = true;
  for (const auto &kv : barByDepth) {
    if (!first)
      os << ',';
    first = false;
    os << '"' << kv.first << "\":" << kv.second;
  }
  char ratioBuf[32];
  std::snprintf(ratioBuf, sizeof(ratioBuf), "%.4f",
                static_cast<double>(tgTotal) / 32768.0);
  os << "},\"dev_loads\":" << devLoads << ",\"dev_stores\":" << devStores
     << ",\"tg_loads\":" << tgLoads << ",\"tg_stores\":" << tgStores
     << ",\"matmul2d_ops\":" << matmulOps << ",\"fast_fp_ops\":" << fastFpOps
     << ",\"tg_ratio\":" << ratioBuf << "}}";
}

int main(int argc, char **argv) {
  if (argc != 2) {
    errs() << "usage: airdump <file.ir>\n";
    return 2;
  }
  auto bufOrErr = MemoryBuffer::getFile(argv[1]);
  if (!bufOrErr) {
    errs() << "airdump: cannot read " << argv[1] << ": "
           << bufOrErr.getError().message() << "\n";
    return 1;
  }
  LLVMContext ctx;
  auto modOrErr = parseBitcodeFile((*bufOrErr)->getMemBufferRef(), ctx);
  if (!modOrErr) {
    errs() << "airdump: parseBitcodeFile failed: "
           << toString(modOrErr.takeError()) << "\n";
    return 1;
  }
  Module &mod = **modOrErr;
  const DataLayout &dl = mod.getDataLayout();

  std::map<const Function *, std::map<unsigned, std::string>> entrypoints;
  if (auto *md = mod.getNamedMetadata("air.kernel")) {
    for (MDNode *node : md->operands()) {
      if (node->getNumOperands() > 0) {
        if (auto *vm = dyn_cast<ValueAsMetadata>(node->getOperand(0))) {
          if (auto *fn = dyn_cast<Function>(vm->getValue())) {
            std::map<unsigned, std::string> kinds;
            if (node->getNumOperands() >= 3) {
              if (auto *argsMd = dyn_cast<MDNode>(node->getOperand(2))) {
                for (const MDOperand &op : argsMd->operands()) {
                  auto *am = dyn_cast<MDNode>(op.get());
                  if (!am || am->getNumOperands() < 2)
                    continue;
                  auto *idxC =
                      mdconst::dyn_extract<ConstantInt>(am->getOperand(0));
                  auto *kStr = dyn_cast<MDString>(am->getOperand(1));
                  if (idxC && kStr) {
                    kinds[static_cast<unsigned>(idxC->getZExtValue())] =
                        kStr->getString().str();
                  }
                }
              }
            }
            entrypoints[fn] = std::move(kinds);
          }
        }
      }
    }
  }

  outs() << "{\"triple\":";
  writeJsonStr(outs(), mod.getTargetTriple().str());
  outs() << ",\"kernels\":[";
  bool first = true;
  for (Function &fn : mod) {
    if (fn.isDeclaration())
      continue;
    auto epIt = entrypoints.find(&fn);
    if (!entrypoints.empty() && epIt == entrypoints.end())
      continue;
    if (!first)
      outs() << ',';
    first = false;
    static const std::map<unsigned, std::string> kEmpty;
    emitFunction(outs(), fn, dl,
                 epIt != entrypoints.end() ? epIt->second : kEmpty);
  }
  outs() << "]}\n";
  return 0;
}
