//! Metal 4 AIR verifier: typed roles, CFG uniformity, happens-before, and Z3.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use deser::Deserialize;

/// Apple Silicon static + dynamic threadgroup memory limit in bytes.
pub const MAX_TG: u64 = 32768;

fn z3_bin() -> String {
    if let Ok(path) = std::env::var("BAUX_Z3_BIN")
        && !path.is_empty()
    {
        return path;
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("z3");
            if candidate.is_file() {
                return candidate.to_string_lossy().into_owned();
            }
        }
    }
    let homebrew = "/opt/homebrew/bin/z3";
    if std::path::Path::new(homebrew).is_file() {
        homebrew.to_owned()
    } else {
        "z3".to_owned()
    }
}

/// Closed semantic role for a Metal `!air.kernel` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamRole {
    UniformBuf,
    UniformGroup,
    ThreadIdx,
    GridIdx,
    LaneIdx,
    SgIdx,
    Unknown,
}

impl ParamRole {
    pub fn parse(raw: &str) -> Self {
        match raw {
            "air.buffer" => Self::UniformBuf,
            "air.threadgroup_position_in_grid" | "air.threads_per_threadgroup" => {
                Self::UniformGroup
            }
            "air.thread_position_in_threadgroup" | "air.thread_index_in_threadgroup" => {
                Self::ThreadIdx
            }
            "air.thread_position_in_grid" => Self::GridIdx,
            "air.thread_index_in_simdgroup" => Self::LaneIdx,
            "air.simdgroup_index_in_threadgroup" => Self::SgIdx,
            _ => Self::Unknown,
        }
    }

    pub const fn is_uniform(self) -> bool {
        matches!(self, Self::UniformBuf | Self::UniformGroup)
    }

    pub const fn is_thread(self) -> bool {
        matches!(
            self,
            Self::ThreadIdx | Self::GridIdx | Self::LaneIdx | Self::SgIdx
        )
    }
}

/// Typed AIR memory space parsed once at the boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AddrSpace {
    Tgroup,
    Device,
    Inherit,
}

impl AddrSpace {
    fn parse(raw: Option<&str>) -> Option<Self> {
        match raw? {
            "tgroup" => Some(Self::Tgroup),
            "device" => Some(Self::Device),
            "inherit" => Some(Self::Inherit),
            _ => None,
        }
    }
}

/// Closed intrinsic effect category parsed once at the boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EffKind {
    Barrier,
    Simd,
    Fp,
    Pure,
    TensorMeta,
    CoopMeta,
    CoopStore,
    Matmul2d,
    Lifetime,
    Memcpy,
    Unknown,
}

impl EffKind {
    fn parse(raw: &str) -> Self {
        match raw {
            "barrier" => Self::Barrier,
            "simd" => Self::Simd,
            "fp" => Self::Fp,
            "pure" => Self::Pure,
            "tensor_meta" => Self::TensorMeta,
            "coop_meta" => Self::CoopMeta,
            "coop_store" => Self::CoopStore,
            "matmul2d" => Self::Matmul2d,
            "lifetime" => Self::Lifetime,
            "memcpy" => Self::Memcpy,
            _ => Self::Unknown,
        }
    }
}

/// Verification contract options.
#[derive(Clone, Copy, Debug)]
pub struct AirOpts {
    pub require_f32: bool,
    pub forbid_fast: bool,
    pub threads: u64,
}

impl Default for AirOpts {
    fn default() -> Self {
        Self {
            require_f32: false,
            forbid_fast: false,
            threads: 128,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirDoc {
    pub triple: String,
    pub kernels: Vec<AirKernel>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirKernel {
    pub name: String,
    pub params: Vec<AirParam>,
    pub tg_allocs: Vec<TgAlloc>,
    pub tg_total_bytes: u64,
    pub blocks: Vec<AirBlock>,
    pub unknown_intrinsics: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirParam {
    pub id: u32,
    pub addrspace: u32,
    pub air_kind: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TgAlloc {
    pub name: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirBlock {
    pub id: u32,
    #[deser(default)]
    pub idom: Option<u32>,
    pub is_loop_header: bool,
    pub preds: Vec<u32>,
    pub succs: Vec<u32>,
    pub insts: Vec<AirInst>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirInst {
    pub op: String,
    #[deser(default)]
    pub id: Option<u32>,
    #[deser(default)]
    pub addrspace: Option<u32>,
    #[deser(default)]
    pub pred: Option<String>,
    #[deser(default)]
    pub cond: Option<ValRef>,
    #[deser(default)]
    pub incomings: Vec<PhiIn>,
    #[deser(default)]
    pub fmf: Vec<String>,
    #[deser(default)]
    pub operands: Vec<ValRef>,
    #[deser(default)]
    pub effect: Option<AirEffect>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PhiIn {
    pub bb: u32,
    pub val: ValRef,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ValRef {
    pub kind: String,
    #[deser(default)]
    pub id: Option<u32>,
    #[deser(default)]
    pub value: Option<i64>,
    #[deser(default)]
    pub name: Option<String>,
    #[deser(default)]
    pub offset: Option<i64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AirEffect {
    pub kind: String,
    #[deser(default)]
    pub op: Option<String>,
    #[deser(default)]
    pub space: Option<String>,
    #[deser(default)]
    pub fast: Option<bool>,
    #[deser(default)]
    pub lhs_space: Option<String>,
    #[deser(default)]
    pub lhs_ty: Option<String>,
    #[deser(default)]
    pub rhs_space: Option<String>,
    #[deser(default)]
    pub rhs_ty: Option<String>,
}

fn eff_kind(inst: &AirInst) -> Option<EffKind> {
    inst.effect.as_ref().map(|e| EffKind::parse(&e.kind))
}

fn bv_op(op: &str) -> Option<&'static str> {
    match op {
        "add" => Some("bvadd"),
        "sub" => Some("bvsub"),
        "mul" => Some("bvmul"),
        "shl" => Some("bvshl"),
        "lshr" => Some("bvlshr"),
        "ashr" => Some("bvashr"),
        "and" => Some("bvand"),
        "or" => Some("bvor"),
        "xor" => Some("bvxor"),
        _ => None,
    }
}

fn postdoms(blocks: &[AirBlock]) -> BTreeMap<u32, BTreeSet<u32>> {
    let all: BTreeSet<u32> = blocks.iter().map(|b| b.id).collect();
    let mut pd: BTreeMap<u32, BTreeSet<u32>> = blocks
        .iter()
        .map(|b| {
            let init = if b.succs.is_empty() {
                BTreeSet::from([b.id])
            } else {
                all.clone()
            };
            (b.id, init)
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for blk in blocks {
            if blk.succs.is_empty() {
                continue;
            }
            let mut inter = pd[&blk.succs[0]].clone();
            for s in &blk.succs[1..] {
                inter.retain(|x| pd[s].contains(x));
            }
            inter.insert(blk.id);
            if inter != pd[&blk.id] {
                pd.insert(blk.id, inter);
                changed = true;
            }
        }
    }
    pd
}

fn cond_blocks(blocks: &[AirBlock]) -> BTreeMap<u32, Vec<u32>> {
    let pd = postdoms(blocks);
    let mut deps: BTreeMap<u32, BTreeSet<u32>> =
        blocks.iter().map(|b| (b.id, BTreeSet::new())).collect();
    for br in blocks {
        if br.succs.len() < 2 {
            continue;
        }
        for s in &br.succs {
            for &t in &pd[s] {
                if t == br.id || !pd[&br.id].contains(&t) {
                    deps.entry(t).or_default().insert(br.id);
                }
            }
        }
    }
    deps.into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn br_cond(blk: &AirBlock) -> Option<u32> {
    let c = blk.insts.last()?.cond.as_ref()?;
    if c.kind == "ssa" { c.id } else { None }
}

fn ssa_defs(k: &AirKernel) -> BTreeMap<u32, &AirInst> {
    let mut out = BTreeMap::new();
    for blk in &k.blocks {
        for inst in &blk.insts {
            if let Some(id) = inst.id {
                out.insert(id, inst);
            }
        }
    }
    out
}

fn param_roles(k: &AirKernel) -> BTreeMap<u32, ParamRole> {
    k.params
        .iter()
        .map(|p| (p.id, ParamRole::parse(&p.air_kind)))
        .collect()
}

fn varying_set(
    k: &AirKernel,
    roles: &BTreeMap<u32, ParamRole>,
    by_id: &BTreeMap<u32, &AirBlock>,
    cdeps: &BTreeMap<u32, Vec<u32>>,
) -> BTreeSet<u32> {
    let mut var: BTreeSet<u32> = roles
        .iter()
        .filter(|(_, r)| !r.is_uniform())
        .map(|(id, _)| *id)
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &k.blocks {
            let ctrl = cdeps[&blk.id]
                .iter()
                .any(|pid| br_cond(by_id[pid]).is_some_and(|c| var.contains(&c)));
            let mut after_bar = false;
            for inst in &blk.insts {
                match eff_kind(inst) {
                    Some(EffKind::Barrier) => {
                        after_bar = true;
                        continue;
                    }
                    Some(EffKind::CoopStore) => {
                        after_bar = false;
                    }
                    _ if inst.op == "store" && inst.addrspace == Some(3) => {
                        after_bar = false;
                    }
                    _ => {}
                }
                let Some(iid) = inst.id else { continue };
                if var.contains(&iid) {
                    continue;
                }
                let eff_simd = eff_kind(inst) == Some(EffKind::Simd);
                let proven_ptr = inst.operands.first().is_some_and(|p| {
                    matches!(p.kind.as_str(), "global" | "const_ptr")
                        || (p.kind == "ssa" && p.id.is_some_and(|id| !var.contains(&id)))
                });
                let tg_load =
                    inst.op == "load" && inst.addrspace == Some(3) && !(after_bar && proven_ptr);
                let op_var = inst
                    .operands
                    .iter()
                    .chain(inst.incomings.iter().map(|inc| &inc.val))
                    .any(|v| v.kind == "ssa" && v.id.is_some_and(|id| var.contains(&id)));
                if (ctrl && inst.op == "phi") || op_var || eff_simd || tg_load {
                    var.insert(iid);
                    changed = true;
                }
            }
        }
    }
    var
}

fn base_alloca(v: &ValRef, defs: &BTreeMap<u32, &AirInst>) -> Option<u32> {
    let mut seen = BTreeSet::new();
    let mut cur = v;
    while cur.kind == "ssa" {
        let sid = cur.id?;
        if !seen.insert(sid) {
            return None;
        }
        let inst = defs.get(&sid)?;
        if inst.op == "alloca" {
            return Some(sid);
        }
        if matches!(
            inst.op.as_str(),
            "getelementptr" | "bitcast" | "addrspacecast"
        ) && let Some(first) = inst.operands.first()
        {
            cur = first;
            continue;
        }
        return None;
    }
    None
}

fn tg_roots(k: &AirKernel, defs: &BTreeMap<u32, &AirInst>) -> BTreeMap<u32, String> {
    let names: BTreeSet<&str> = k.tg_allocs.iter().map(|a| a.name.as_str()).collect();
    let mut slots: BTreeMap<u32, String> = BTreeMap::new();
    for blk in &k.blocks {
        for inst in &blk.insts {
            let Some(eff) = &inst.effect else { continue };
            if EffKind::parse(&eff.kind) == EffKind::TensorMeta
                && AddrSpace::parse(eff.space.as_deref()) == Some(AddrSpace::Tgroup)
                && inst.operands.len() >= 3
                && let Some(slot) = base_alloca(&inst.operands[0], defs)
                && inst.operands[2].kind == "global"
                && let Some(name) = &inst.operands[2].name
                && names.contains(name.as_str())
            {
                slots.insert(slot, name.clone());
            }
        }
    }

    let mut cache: BTreeMap<u32, String> = BTreeMap::new();
    fn walk(
        v: &ValRef,
        defs: &BTreeMap<u32, &AirInst>,
        names: &BTreeSet<&str>,
        slots: &BTreeMap<u32, String>,
        cache: &mut BTreeMap<u32, String>,
        seen: &mut BTreeSet<u32>,
    ) -> String {
        if v.kind == "global" || v.kind == "const_ptr" {
            return v
                .name
                .as_deref()
                .filter(|n| names.contains(n))
                .unwrap_or("unknown")
                .to_owned();
        }
        if v.kind != "ssa" {
            return "unknown".into();
        }
        let Some(sid) = v.id else {
            return "unknown".into();
        };
        if let Some(hit) = cache.get(&sid) {
            return hit.clone();
        }
        if let Some(hit) = slots.get(&sid) {
            cache.insert(sid, hit.clone());
            return hit.clone();
        }
        if !seen.insert(sid) {
            return "unknown".into();
        }
        let res = match defs.get(&sid) {
            Some(inst)
                if matches!(
                    inst.op.as_str(),
                    "getelementptr" | "bitcast" | "addrspacecast"
                ) =>
            {
                inst.operands
                    .first()
                    .map(|o| walk(o, defs, names, slots, cache, seen))
                    .unwrap_or_else(|| "unknown".into())
            }
            Some(inst) if inst.op == "phi" => {
                let found: BTreeSet<String> = inst
                    .incomings
                    .iter()
                    .map(|inc| walk(&inc.val, defs, names, slots, cache, seen))
                    .collect();
                if found.len() == 1 {
                    found.into_iter().next().unwrap()
                } else {
                    "unknown".into()
                }
            }
            Some(inst) if inst.op == "select" && inst.operands.len() >= 3 => {
                let a = walk(&inst.operands[1], defs, names, slots, cache, seen);
                let b = walk(&inst.operands[2], defs, names, slots, cache, seen);
                if a == b { a } else { "unknown".into() }
            }
            _ => "unknown".into(),
        };
        cache.insert(sid, res.clone());
        res
    }

    for blk in &k.blocks {
        for inst in &blk.insts {
            for o in &inst.operands {
                if o.kind == "ssa" {
                    let mut seen = BTreeSet::new();
                    walk(o, defs, &names, &slots, &mut cache, &mut seen);
                }
            }
        }
    }
    cache
}

fn is_step(v: &ValRef, sid: u32, defs: &BTreeMap<u32, &AirInst>) -> Option<i64> {
    let id = if v.kind == "ssa" { v.id? } else { return None };
    let inst = defs.get(&id)?;
    if inst.op != "add" || inst.operands.len() != 2 {
        return None;
    }
    let (x, y) = (&inst.operands[0], &inst.operands[1]);
    if x.kind == "ssa" && x.id == Some(sid) && y.kind == "int" {
        return y.value;
    }
    if y.kind == "ssa" && y.id == Some(sid) && x.kind == "int" {
        return x.value;
    }
    None
}

fn affine_iv<'a>(
    sid: u32,
    inst: &'a AirInst,
    defs: &BTreeMap<u32, &'a AirInst>,
) -> Option<(&'a ValRef, i64)> {
    if inst.op != "phi" || inst.incomings.len() != 2 {
        return None;
    }
    let a = &inst.incomings[0].val;
    let b = &inst.incomings[1].val;
    let (init, step_ref) = if is_step(b, sid, defs).is_some() {
        (a, b)
    } else if is_step(a, sid, defs).is_some() {
        (b, a)
    } else {
        return None;
    };
    let stride = is_step(step_ref, sid, defs)?;
    if stride > 0 {
        Some((init, stride))
    } else {
        None
    }
}

/// Extract upper bounds from loop-latch `icmp ult/ule` comparisons on each
/// induction variable `phi` id (zero magic constants).
fn iv_bounds(k: &AirKernel, defs: &BTreeMap<u32, &AirInst>) -> BTreeMap<u32, u64> {
    let mut out = BTreeMap::new();
    for blk in &k.blocks {
        for inst in &blk.insts {
            if inst.op != "icmp" || inst.operands.len() != 2 {
                continue;
            }
            let (lhs, rhs) = (&inst.operands[0], &inst.operands[1]);
            let (Some(lid), Some(limit)) = (lhs.id, rhs.value) else {
                continue;
            };
            if lhs.kind != "ssa" || rhs.kind != "int" || limit < 0 {
                continue;
            }
            let extra = match inst.pred.as_deref() {
                Some("ult") => 0u64,
                Some("ule") => 1u64,
                _ => continue,
            };
            let lim = (limit as u64).saturating_add(extra);
            if defs.get(&lid).is_some_and(|d| d.op == "phi") {
                out.entry(lid)
                    .and_modify(|cur: &mut u64| *cur = (*cur).min(lim))
                    .or_insert(lim);
            } else if let Some(d) = defs.get(&lid)
                && d.op == "add"
                && d.operands.len() == 2
                && let Some(pid) = d.operands[0].id
                && d.operands[1].kind == "int"
                && defs.get(&pid).is_some_and(|p| p.op == "phi")
            {
                let step = d.operands[1].value.unwrap_or(0).max(0) as u64;
                let max_iv = lim.saturating_add(step);
                out.entry(pid)
                    .and_modify(|cur: &mut u64| *cur = (*cur).min(max_iv))
                    .or_insert(max_iv);
            }
        }
    }
    out
}

fn smt_expr(
    v: &ValRef,
    tag: &str,
    defs: &BTreeMap<u32, &AirInst>,
    roles: &BTreeMap<u32, ParamRole>,
    var: &BTreeSet<u32>,
    iv_lim: &BTreeMap<u32, u64>,
    decls: &mut BTreeSet<String>,
    depth: u32,
) -> Option<String> {
    if depth > 24 {
        return None;
    }
    if v.kind == "int" {
        let bits = v.value.unwrap_or(0) as u64;
        return Some(format!("(_ bv{bits} 64)"));
    }
    if v.kind == "global" {
        return Some("(_ bv0 64)".into());
    }
    if v.kind == "const_ptr" {
        let off = v.offset.unwrap_or(0) as u64;
        return Some(format!("(_ bv{off} 64)"));
    }
    if v.kind != "ssa" {
        return None;
    }
    let sid = v.id?;
    if let Some(role) = roles.get(&sid) {
        let name = if role.is_uniform() {
            format!("u_{sid}")
        } else {
            format!("t_{tag}_{sid}")
        };
        decls.insert(format!("(declare-const {name} (_ BitVec 64))"));
        return Some(name);
    }
    let inst = defs.get(&sid)?;
    if let Some((init, stride)) = affine_iv(sid, inst, defs)
        && let Some(limit) = iv_lim.get(&sid)
    {
        let base = smt_expr(init, tag, defs, roles, var, iv_lim, decls, depth + 1)?;
        let iv = format!("k_{tag}_{sid}");
        decls.insert(format!("(declare-const {iv} (_ BitVec 64))"));
        let expr = format!("(bvadd {base} (bvmul {iv} (_ bv{stride} 64)))");
        let max_k = limit.saturating_div(stride as u64).saturating_add(1);
        decls.insert(format!("(assert (bvult {iv} (_ bv{max_k} 64)))"));
        return Some(expr);
    }
    if !var.contains(&sid) && inst.op == "phi" {
        let name = format!("u_{sid}");
        decls.insert(format!("(declare-const {name} (_ BitVec 64))"));
        return Some(name);
    }
    let ops = &inst.operands;
    match inst.op.as_str() {
        "getelementptr" if ops.len() >= 2 => {
            smt_expr(ops.last()?, tag, defs, roles, var, iv_lim, decls, depth + 1)
        }
        "zext" | "sext" | "trunc" | "bitcast" if ops.len() == 1 => {
            smt_expr(&ops[0], tag, defs, roles, var, iv_lim, decls, depth + 1)
        }
        "extractelement" if ops.len() == 2 && ops[1].kind == "int" => {
            let base = smt_expr(&ops[0], tag, defs, roles, var, iv_lim, decls, depth + 1)?;
            let sym = format!("{base}_e{}", ops[1].value.unwrap_or(0));
            decls.insert(format!("(declare-const {sym} (_ BitVec 64))"));
            Some(sym)
        }
        op if ops.len() == 2 => {
            let bv = bv_op(op)?;
            let a = smt_expr(&ops[0], tag, defs, roles, var, iv_lim, decls, depth + 1)?;
            let b = smt_expr(&ops[1], tag, defs, roles, var, iv_lim, decls, depth + 1)?;
            Some(format!("({bv} {a} {b})"))
        }
        _ => None,
    }
}

struct Z3Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Z3Session {
    fn open() -> Result<Self, String> {
        let bin = z3_bin();
        let mut child = Command::new(&bin)
            .arg("-in")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn {bin}: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing z3 stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing z3 stdout")?);
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn check(&mut self, query: &str) -> String {
        let msg = format!("(push 1)\n{query}(check-sat)\n(pop 1)\n");
        if self.stdin.write_all(msg.as_bytes()).is_err() || self.stdin.flush().is_err() {
            return "unknown".into();
        }
        let mut line = String::new();
        if self.stdout.read_line(&mut line).is_err() {
            return "unknown".into();
        }
        let out = line.trim();
        if matches!(out, "sat" | "unsat" | "unknown") {
            out.to_owned()
        } else {
            "unknown".into()
        }
    }
}

impl Drop for Z3Session {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"(exit)\n");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn ptr_root(p: &ValRef, roots: &BTreeMap<u32, String>) -> String {
    if p.kind == "global" || p.kind == "const_ptr" {
        p.name.as_deref().unwrap_or("unknown").to_owned()
    } else {
        p.id.and_then(|id| roots.get(&id))
            .cloned()
            .unwrap_or_else(|| "unknown".into())
    }
}

fn tg_events<'a>(
    inst: &'a AirInst,
    roots: &BTreeMap<u32, String>,
) -> Vec<(String, bool, bool, Option<&'a ValRef>)> {
    if inst.op == "load" && inst.addrspace == Some(3) {
        let p = &inst.operands[0];
        return vec![(ptr_root(p, roots), false, false, Some(p))];
    }
    if inst.op == "store" && inst.addrspace == Some(3) {
        let p = &inst.operands[1];
        return vec![(ptr_root(p, roots), true, false, Some(p))];
    }
    let Some(eff) = &inst.effect else {
        return Vec::new();
    };
    match EffKind::parse(&eff.kind) {
        EffKind::CoopStore if AddrSpace::parse(eff.space.as_deref()) == Some(AddrSpace::Tgroup) => {
            let dst = inst
                .operands
                .get(9)
                .and_then(|v| v.id)
                .and_then(|id| roots.get(&id))
                .cloned()
                .unwrap_or_else(|| "unknown".into());
            vec![(dst, true, true, None)]
        }
        EffKind::Matmul2d => {
            let mut out = Vec::new();
            if AddrSpace::parse(eff.lhs_space.as_deref()) == Some(AddrSpace::Tgroup) {
                let lhs = inst
                    .operands
                    .get(1)
                    .and_then(|v| v.id)
                    .and_then(|id| roots.get(&id))
                    .cloned()
                    .unwrap_or_else(|| "unknown".into());
                out.push((lhs, false, true, None));
            }
            if AddrSpace::parse(eff.rhs_space.as_deref()) == Some(AddrSpace::Tgroup) {
                let rhs = inst
                    .operands
                    .get(8)
                    .and_then(|v| v.id)
                    .and_then(|id| roots.get(&id))
                    .cloned()
                    .unwrap_or_else(|| "unknown".into());
                out.push((rhs, false, true, None));
            }
            out
        }
        _ => Vec::new(),
    }
}

fn dom_guards(
    bid: u32,
    by_id: &BTreeMap<u32, &AirBlock>,
    defs: &BTreeMap<u32, &AirInst>,
    roles: &BTreeMap<u32, ParamRole>,
    var: &BTreeSet<u32>,
    iv_lim: &BTreeMap<u32, u64>,
    tag: &str,
    decls: &mut BTreeSet<String>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = bid;
    let mut seen = BTreeSet::new();
    while seen.insert(cur) {
        let Some(blk) = by_id.get(&cur) else { break };
        let Some(idom) = blk.idom else { break };
        let Some(pblk) = by_id.get(&idom) else { break };
        if pblk.succs.len() == 2
            && let Some(cid) = br_cond(pblk)
            && let Some(cinst) = defs.get(&cid)
            && cinst.op == "icmp"
            && cinst.operands.len() == 2
            && let Some(pred) = cinst.pred.as_deref()
        {
            let smt_pred = match pred {
                "eq" => Some("="),
                "ne" => Some("distinct"),
                "ult" => Some("bvult"),
                "ule" => Some("bvule"),
                "ugt" => Some("bvugt"),
                "uge" => Some("bvuge"),
                _ => None,
            };
            if let Some(sp) = smt_pred
                && let (Some(a), Some(b)) = (
                    smt_expr(&cinst.operands[0], tag, defs, roles, var, iv_lim, decls, 0),
                    smt_expr(&cinst.operands[1], tag, defs, roles, var, iv_lim, decls, 0),
                )
            {
                let expr = format!("({sp} {a} {b})");
                if pblk.succs[0] == cur && pblk.succs[1] != cur {
                    out.push(expr);
                } else if pblk.succs[1] == cur && pblk.succs[0] != cur {
                    out.push(format!("(not {expr})"));
                }
            }
        }
        cur = idom;
    }
    out
}

fn bound_asserts(
    roles: &BTreeMap<u32, ParamRole>,
    decls: &BTreeSet<String>,
    tag: &str,
    threads: u64,
) -> Vec<String> {
    let mut out = Vec::new();
    let nsg = (threads / 32).max(1);
    for (pid, role) in roles {
        match role {
            ParamRole::ThreadIdx => {
                out.push(format!("(bvult t_{tag}_{pid} (_ bv{threads} 64))"));
                let elem0 = format!("t_{tag}_{pid}_e0");
                if decls.iter().any(|d| d.contains(&elem0)) {
                    out.push(format!("(bvult {elem0} (_ bv{threads} 64))"));
                }
            }
            ParamRole::LaneIdx => {
                out.push(format!("(bvult t_{tag}_{pid} (_ bv32 64))"));
            }
            ParamRole::SgIdx => {
                out.push(format!("(bvult t_{tag}_{pid} (_ bv{nsg} 64))"));
            }
            ParamRole::UniformBuf
            | ParamRole::UniformGroup
            | ParamRole::GridIdx
            | ParamRole::Unknown => {}
        }
    }
    out
}

fn thread_eq(
    roles: &BTreeMap<u32, ParamRole>,
    decls: &BTreeSet<String>,
    asserts: &mut Vec<String>,
) -> Vec<String> {
    let primary = roles
        .iter()
        .find(|(_, r)| **r == ParamRole::ThreadIdx)
        .map(|(id, _)| *id);
    if let Some(pid) = primary {
        let ea = format!("t_a_{pid}_e0");
        let eb = format!("t_b_{pid}_e0");
        let has_vec =
            decls.iter().any(|d| d.contains(&ea)) && decls.iter().any(|d| d.contains(&eb));
        let (ta, tb) = if has_vec {
            (ea, eb)
        } else {
            (format!("t_a_{pid}"), format!("t_b_{pid}"))
        };
        for (id, role) in roles {
            match role {
                ParamRole::LaneIdx => {
                    asserts.push(format!("(= t_a_{id} (bvand {ta} (_ bv31 64)))"));
                    asserts.push(format!("(= t_b_{id} (bvand {tb} (_ bv31 64)))"));
                }
                ParamRole::SgIdx => {
                    asserts.push(format!("(= t_a_{id} (bvlshr {ta} (_ bv5 64)))"));
                    asserts.push(format!("(= t_b_{id} (bvlshr {tb} (_ bv5 64)))"));
                }
                _ => {}
            }
        }
        return vec![format!("(distinct {ta} {tb})")];
    }
    roles
        .iter()
        .filter(|(_, r)| r.is_thread())
        .map(|(id, _)| format!("(distinct t_a_{id} t_b_{id})"))
        .collect()
}

fn check_races(
    k: &AirKernel,
    roles: &BTreeMap<u32, ParamRole>,
    var: &BTreeSet<u32>,
    by_id: &BTreeMap<u32, &AirBlock>,
    defs: &BTreeMap<u32, &AirInst>,
    roots: &BTreeMap<u32, String>,
    threads: u64,
) -> Vec<String> {
    let tid_ids: Vec<u32> = roles
        .iter()
        .filter(|(_, r)| r.is_thread())
        .map(|(id, _)| *id)
        .collect();
    let iv_lim = iv_bounds(k, defs);
    let mut z3 = Z3Session::open().ok();
    let mut in_st: BTreeMap<u32, BTreeSet<(String, bool, bool, u32, usize)>> =
        k.blocks.iter().map(|b| (b.id, BTreeSet::new())).collect();
    let mut work: VecDeque<u32> = k.blocks.iter().map(|b| b.id).collect();
    let mut ptrs: BTreeMap<(u32, usize), &ValRef> = BTreeMap::new();
    let mut seen_err = BTreeSet::new();
    let mut errs = Vec::new();
    let mut steps = 0usize;

    while let Some(bid) = work.pop_front() {
        steps += 1;
        if steps > 2000 {
            break;
        }
        let blk = by_id[&bid];
        let mut cur = in_st[&bid].clone();
        for (idx, inst) in blk.insts.iter().enumerate() {
            if eff_kind(inst) == Some(EffKind::Barrier) {
                cur.clear();
                continue;
            }
            for (root, is_wr, opaque, pref) in tg_events(inst, roots) {
                if let Some(p) = pref {
                    ptrs.insert((bid, idx), p);
                }
                for (pr, pw, po, pb, pi) in &cur {
                    if !is_wr && !*pw {
                        continue;
                    }
                    if root != *pr {
                        continue;
                    }
                    let key = (root.clone(), *pb, *pi, bid, idx);
                    if !seen_err.insert(key) {
                        continue;
                    }
                    let pm = if *pw { "w" } else { "r" };
                    let cm = if is_wr { "w" } else { "r" };
                    if opaque || *po || root == "unknown" {
                        errs.push(format!(
                            "tgroup race in bb{pb}#{pi} -> bb{bid}#{idx} on {root} ({pm}/{cm}, opaque=true)"
                        ));
                        continue;
                    }
                    let verdict = match (&mut z3, ptrs.get(&(*pb, *pi)), pref) {
                        (Some(s), Some(p1), Some(p2)) if !tid_ids.is_empty() => {
                            let mut decls = BTreeSet::new();
                            match (
                                smt_expr(p1, "a", defs, roles, var, &iv_lim, &mut decls, 0),
                                smt_expr(p2, "b", defs, roles, var, &iv_lim, &mut decls, 0),
                            ) {
                                (Some(e1), Some(e2)) => {
                                    for id in &tid_ids {
                                        decls.insert(format!(
                                            "(declare-const t_a_{id} (_ BitVec 64))"
                                        ));
                                        decls.insert(format!(
                                            "(declare-const t_b_{id} (_ BitVec 64))"
                                        ));
                                    }
                                    let mut asserts = Vec::new();
                                    asserts.extend(dom_guards(
                                        *pb, by_id, defs, roles, var, &iv_lim, "a", &mut decls,
                                    ));
                                    asserts.extend(dom_guards(
                                        bid, by_id, defs, roles, var, &iv_lim, "b", &mut decls,
                                    ));
                                    asserts.extend(bound_asserts(roles, &decls, "a", threads));
                                    asserts.extend(bound_asserts(roles, &decls, "b", threads));
                                    let dparts = thread_eq(roles, &decls, &mut asserts);
                                    let mut q = String::new();
                                    for d in &decls {
                                        if d.starts_with("(declare-const ") {
                                            q.push_str(d);
                                            q.push('\n');
                                        }
                                    }
                                    for d in &decls {
                                        if d.starts_with("(assert ") {
                                            q.push_str(d);
                                            q.push('\n');
                                        }
                                    }
                                    for a in asserts {
                                        q.push_str(&format!("(assert {a})\n"));
                                    }
                                    q.push_str(&format!("(assert (or {}))\n", dparts.join(" ")));
                                    q.push_str(&format!("(assert (= {e1} {e2}))\n"));
                                    s.check(&q)
                                }
                                _ => "unknown".into(),
                            }
                        }
                        _ => "unknown".into(),
                    };
                    if verdict != "unsat" {
                        errs.push(format!(
                            "tgroup race ({verdict}) in bb{pb}#{pi} -> bb{bid}#{idx} on {root} ({pm}/{cm})"
                        ));
                    }
                }
                cur.insert((root, is_wr, opaque, bid, idx));
            }
        }
        for &succ in &blk.succs {
            let st = in_st.entry(succ).or_default();
            let before = st.len();
            st.extend(cur.iter().cloned());
            if st.len() != before {
                work.push_back(succ);
            }
        }
    }
    errs
}

/// Run all Layer 3 AIR checks on one parsed kernel.
pub fn check_kernel(k: &AirKernel, opts: AirOpts) -> Vec<String> {
    let mut errs = Vec::new();
    let roles = param_roles(k);
    for p in &k.params {
        if roles[&p.id] == ParamRole::Unknown {
            errs.push(format!("unknown param role {:?} on p{}", p.air_kind, p.id));
        }
    }
    if !k.unknown_intrinsics.is_empty() {
        errs.push(format!("unknown intrinsics: {:?}", k.unknown_intrinsics));
    }
    if k.tg_total_bytes > MAX_TG {
        errs.push(format!(
            "tg_total_bytes={} exceeds {MAX_TG}",
            k.tg_total_bytes
        ));
    }
    for blk in &k.blocks {
        for inst in &blk.insts {
            if let Some(eff) = &inst.effect {
                let kind = EffKind::parse(&eff.kind);
                if kind == EffKind::Unknown {
                    errs.push(format!("unknown effect kind {:?}", eff.kind));
                }
                if opts.require_f32 && kind == EffKind::Matmul2d {
                    if AddrSpace::parse(eff.lhs_space.as_deref()) == Some(AddrSpace::Tgroup)
                        && eff.lhs_ty.as_deref() != Some("f32")
                    {
                        errs.push(format!(
                            "matmul2d lhs tgroup downgraded to {:?}",
                            eff.lhs_ty
                        ));
                    }
                    if AddrSpace::parse(eff.rhs_space.as_deref()) == Some(AddrSpace::Tgroup)
                        && eff.rhs_ty.as_deref() != Some("f32")
                    {
                        errs.push(format!(
                            "matmul2d rhs tgroup downgraded to {:?}",
                            eff.rhs_ty
                        ));
                    }
                }
                if opts.forbid_fast && kind == EffKind::Fp && eff.fast == Some(true) {
                    errs.push(format!("fast-math intrinsic forbidden: {:?}", eff.op));
                }
            }
            if opts.forbid_fast && !inst.fmf.is_empty() {
                errs.push(format!("fast-math flags {:?} on {}", inst.fmf, inst.op));
            }
        }
    }
    let by_id: BTreeMap<u32, &AirBlock> = k.blocks.iter().map(|b| (b.id, b)).collect();
    let defs = ssa_defs(k);
    let cdeps = cond_blocks(&k.blocks);
    let var = varying_set(k, &roles, &by_id, &cdeps);
    for blk in &k.blocks {
        if blk
            .insts
            .iter()
            .any(|i| eff_kind(i) == Some(EffKind::Barrier))
        {
            for pid in &cdeps[&blk.id] {
                if br_cond(by_id[pid]).is_some_and(|c| var.contains(&c)) {
                    errs.push(format!(
                        "divergent barrier in bb{} (ctrl-dep on bb{pid})",
                        blk.id
                    ));
                }
            }
        }
    }
    let roots = tg_roots(k, &defs);
    errs.extend(check_races(
        k,
        &roles,
        &var,
        &by_id,
        &defs,
        &roots,
        opts.threads,
    ));
    errs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_inst(op: &str) -> AirInst {
        AirInst {
            op: op.into(),
            id: None,
            addrspace: None,
            pred: None,
            cond: None,
            incomings: Vec::new(),
            fmf: Vec::new(),
            operands: Vec::new(),
            effect: None,
        }
    }

    fn base_kernel(tg_bytes: u64, blocks: Vec<AirBlock>) -> AirKernel {
        AirKernel {
            name: "k".into(),
            params: vec![AirParam {
                id: 0,
                addrspace: 0,
                air_kind: "air.thread_index_in_threadgroup".into(),
            }],
            tg_allocs: vec![TgAlloc {
                name: "sm".into(),
                bytes: tg_bytes,
            }],
            tg_total_bytes: tg_bytes,
            blocks,
            unknown_intrinsics: Vec::new(),
        }
    }

    #[test]
    fn test_airtg() {
        let k = base_kernel(40000, Vec::new());
        let errs = check_kernel(&k, AirOpts::default());
        assert!(errs.iter().any(|e| e.contains("exceeds 32768")));
    }

    #[test]
    fn test_airprec() {
        let mut call = mk_inst("call");
        call.effect = Some(AirEffect {
            kind: "matmul2d".into(),
            op: None,
            space: None,
            fast: None,
            lhs_space: Some("tgroup".into()),
            lhs_ty: Some("bf16".into()),
            rhs_space: Some("device".into()),
            rhs_ty: Some("bf16".into()),
        });
        let blk = AirBlock {
            id: 0,
            idom: None,
            is_loop_header: false,
            preds: Vec::new(),
            succs: Vec::new(),
            insts: vec![call],
        };
        let k = base_kernel(1024, vec![blk]);
        let errs = check_kernel(
            &k,
            AirOpts {
                require_f32: true,
                forbid_fast: false,
                threads: 128,
            },
        );
        assert!(errs.iter().any(|e| e.contains("downgraded to")));
    }

    #[test]
    fn test_airrole() {
        assert_eq!(
            ParamRole::parse("air.thread_position_in_threadgroup"),
            ParamRole::ThreadIdx
        );
        assert_eq!(
            ParamRole::parse("air.thread_index_in_threadgroup"),
            ParamRole::ThreadIdx
        );
        assert_eq!(
            ParamRole::parse("air.thread_position_in_grid"),
            ParamRole::GridIdx
        );
        assert_eq!(ParamRole::parse("air.bogus_attr"), ParamRole::Unknown);
        let mut k = base_kernel(64, Vec::new());
        k.params.push(AirParam {
            id: 1,
            addrspace: 0,
            air_kind: "air.bogus_attr".into(),
        });
        let errs = check_kernel(&k, AirOpts::default());
        assert!(errs.iter().any(|e| e.contains("unknown param role")));
    }

    #[test]
    fn test_airrace() {
        // Loop with `phi(tid, phi+128)`, `icmp ult phi, 896`, store `sm[phi]`.
        let mut phi = mk_inst("phi");
        phi.id = Some(1);
        phi.incomings = vec![
            PhiIn {
                bb: 0,
                val: ValRef {
                    kind: "ssa".into(),
                    id: Some(0),
                    value: None,
                    name: None,
                    offset: None,
                },
            },
            PhiIn {
                bb: 0,
                val: ValRef {
                    kind: "ssa".into(),
                    id: Some(4),
                    value: None,
                    name: None,
                    offset: None,
                },
            },
        ];
        let mut gep = mk_inst("getelementptr");
        gep.id = Some(2);
        gep.addrspace = Some(3);
        gep.operands = vec![
            ValRef {
                kind: "global".into(),
                id: None,
                value: None,
                name: Some("sm".into()),
                offset: None,
            },
            ValRef {
                kind: "ssa".into(),
                id: Some(1),
                value: None,
                name: None,
                offset: None,
            },
        ];
        let mut st = mk_inst("store");
        st.addrspace = Some(3);
        st.operands = vec![
            ValRef {
                kind: "int".into(),
                id: None,
                value: Some(0),
                name: None,
                offset: None,
            },
            ValRef {
                kind: "ssa".into(),
                id: Some(2),
                value: None,
                name: None,
                offset: None,
            },
        ];
        let mut add = mk_inst("add");
        add.id = Some(4);
        add.operands = vec![
            ValRef {
                kind: "ssa".into(),
                id: Some(1),
                value: None,
                name: None,
                offset: None,
            },
            ValRef {
                kind: "int".into(),
                id: None,
                value: Some(128),
                name: None,
                offset: None,
            },
        ];
        let mut cmp = mk_inst("icmp");
        cmp.id = Some(5);
        cmp.pred = Some("ult".into());
        cmp.operands = vec![
            ValRef {
                kind: "ssa".into(),
                id: Some(1),
                value: None,
                name: None,
                offset: None,
            },
            ValRef {
                kind: "int".into(),
                id: None,
                value: Some(896),
                name: None,
                offset: None,
            },
        ];
        let blk = AirBlock {
            id: 0,
            idom: None,
            is_loop_header: true,
            preds: vec![0],
            succs: vec![0],
            insts: vec![phi, gep, st, add, cmp],
        };
        let k = base_kernel(4096, vec![blk]);
        assert!(check_kernel(&k, AirOpts::default()).is_empty());
    }

    #[test]
    fn test_airconst() {
        let mut st0 = mk_inst("store");
        st0.addrspace = Some(3);
        st0.operands = vec![
            ValRef {
                kind: "int".into(),
                id: None,
                value: Some(1),
                name: None,
                offset: None,
            },
            ValRef {
                kind: "const_ptr".into(),
                id: None,
                value: None,
                name: Some("sm".into()),
                offset: Some(0),
            },
        ];
        let mut ld4 = mk_inst("load");
        ld4.id = Some(1);
        ld4.addrspace = Some(3);
        ld4.operands = vec![ValRef {
            kind: "const_ptr".into(),
            id: None,
            value: None,
            name: Some("sm".into()),
            offset: Some(4),
        }];
        let mut ld_unk = mk_inst("load");
        ld_unk.id = Some(2);
        ld_unk.addrspace = Some(3);
        ld_unk.operands = vec![ValRef {
            kind: "other".into(),
            id: None,
            value: None,
            name: None,
            offset: None,
        }];
        let mut bar = mk_inst("call");
        bar.effect = Some(AirEffect {
            kind: "barrier".into(),
            op: None,
            space: None,
            fast: None,
            lhs_space: None,
            lhs_ty: None,
            rhs_space: None,
            rhs_ty: None,
        });
        let blk = AirBlock {
            id: 0,
            idom: None,
            is_loop_header: false,
            preds: Vec::new(),
            succs: Vec::new(),
            insts: vec![bar, ld4, ld_unk, st0],
        };
        let k = base_kernel(64, vec![blk]);
        let by_id: BTreeMap<u32, &AirBlock> = k.blocks.iter().map(|b| (b.id, b)).collect();
        let cdeps = cond_blocks(&k.blocks);
        let roles = param_roles(&k);
        let var = varying_set(&k, &roles, &by_id, &cdeps);
        assert!(!var.contains(&1), "const_ptr load after barrier is uniform");
        assert!(var.contains(&2), "opaque other load must stay varying");
    }
}
