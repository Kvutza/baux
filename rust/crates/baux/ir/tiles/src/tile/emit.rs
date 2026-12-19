//! Structured `cuda_tile` MLIR lowering from solved [`TileGraph`] instances.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::super::uop::{DType, Dim, ReduceOp};
use super::graph::{TileGraph, TileOp, TileType, TileVal};
use super::solve::solve_layouts;
use super::target::{GridPolicy, TileRole, TileTarget};

const fn tile_dt(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "f8E4M3FN",
        DType::Fp8E5M2 => "f8E5M2",
        DType::Fp4E2M1 => "f4E2M1FN",
        DType::U32 | DType::I32 => "i32",
    }
}

const fn reduce_name(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "addf",
        ReduceOp::Max => "maximumf",
        ReduceOp::Min => "minimumf",
    }
}

fn trip_str(dim: Dim) -> String {
    match dim {
        Dim::Lit(n) => format!("{n}"),
        Dim::Sym(s) => String::from(s),
        Dim::Var(i) => format!("var{i}"),
    }
}

fn type_str(ty: &TileType) -> String {
    let dims: Vec<String> = ty.shape.iter().map(|d| format!("{d}")).collect();
    format!("!cuda_tile.tile<{}x{}>", dims.join("x"), tile_dt(ty.dtype))
}

fn emit_copy(
    g: &TileGraph,
    src: TileVal,
    dst: TileVal,
    barrier: Option<&'static str>,
    collective: bool,
    indent: &str,
    out: &mut String,
) {
    let s = g.ty(src);
    let d = g.ty(dst);
    if s.space == MemorySpace::Global {
        out.push_str(&format!(
            "{indent}%{}, %tok_{} = cuda_tile.load_view_tko weak %{}[%c0, %c0] {{allow_tma = true, collective = {collective}, barrier = \"{}\"}} : {} -> {}, !cuda_tile.token\n",
            d.name,
            dst.0,
            s.name,
            barrier.unwrap_or("none"),
            type_str(s),
            type_str(d),
        ));
    } else {
        out.push_str(&format!(
            "{indent}%tok_{} = cuda_tile.store_view_tko weak %{}, %{}[%c0, %c0] {{allow_tma = true}} : {}, {} -> !cuda_tile.token\n",
            dst.0,
            s.name,
            d.name,
            type_str(s),
            type_str(d),
        ));
    }
}

fn emit_leaf(g: &TileGraph, op: &TileOp, indent: &str, out: &mut String) {
    match op {
        TileOp::AsyncCopy {
            src,
            dst,
            barrier,
            collective,
        } => emit_copy(g, *src, *dst, *barrier, *collective, indent, out),
        TileOp::Mma {
            dst,
            lhs,
            rhs,
            acc,
            trans_a,
            trans_b,
            ..
        } => {
            let (d, l, r) = (g.ty(*dst), g.ty(*lhs), g.ty(*rhs));
            let acc_s = acc.map_or_else(
                || format!("%zero_{}", dst.0),
                |a| format!("%{}", g.ty(a).name),
            );
            out.push_str(&format!(
                "{indent}%{} = cuda_tile.mmaf %{}, %{}, {acc_s} {{trans_a = {trans_a}, trans_b = {trans_b}}} : {}, {}, {} -> {}\n",
                d.name,
                l.name,
                r.name,
                type_str(l),
                type_str(r),
                type_str(d),
                type_str(d),
            ));
        }
        TileOp::Reduce { dst, src, axis, op } => {
            let (d, s) = (g.ty(*dst), g.ty(*src));
            out.push_str(&format!(
                "{indent}%{} = cuda_tile.reduce %{} dim={axis} identities=[0.0] {{op = \"{}\"}} : {} -> {}\n",
                d.name,
                s.name,
                reduce_name(*op),
                type_str(s),
                type_str(d),
            ));
        }
        TileOp::Map { dst, inputs, .. } => {
            let d = g.ty(*dst);
            let ins: Vec<String> = inputs
                .iter()
                .map(|v| format!("%{}", g.ty(*v).name))
                .collect();
            out.push_str(&format!(
                "{indent}%{} = cuda_tile.map ({}) : {}\n",
                d.name,
                ins.join(", "),
                type_str(d),
            ));
        }
        TileOp::Cast { dst, src, to } => {
            let (d, s) = (g.ty(*dst), g.ty(*src));
            out.push_str(&format!(
                "{indent}%{} = cuda_tile.ftof %{} : {} -> !cuda_tile.tile<{}>\n",
                d.name,
                s.name,
                type_str(s),
                tile_dt(*to),
            ));
        }
        TileOp::Relayout { dst, src } => {
            let (d, s) = (g.ty(*dst), g.ty(*src));
            out.push_str(&format!(
                "{indent}%{} = cuda_tile.relayout %{} : {} -> {}\n",
                d.name,
                s.name,
                type_str(s),
                type_str(d),
            ));
        }
        TileOp::RemoteSend {
            src,
            dst,
            peer_axis,
            delay_release,
        } => {
            let (s, d) = (g.ty(*src), g.ty(*dst));
            out.push_str(&format!(
                "{indent}%tok_rem_{} = cuda_tile.remote_store_tko weak %{}, %{}[%c0, %c0] {{peer_axis = \"{peer_axis}\", delay_release = {delay_release} : i32}} : {}, {} -> !cuda_tile.token\n",
                dst.0,
                s.name,
                d.name,
                type_str(s),
                type_str(d),
            ));
        }
        _ => {}
    }
}

fn emit_ops(g: &TileGraph, ops: &[TileOp], indent: &str, out: &mut String) {
    for op in ops {
        match op {
            TileOp::RangeLoop {
                label,
                bounds,
                hi_off,
                roles,
            } => {
                let kind = if *hi_off { "csr" } else { "cnt" };
                out.push_str(&format!(
                    "{indent}cuda_tile.range_for %iv_{label} in %{} {{mode = \"{kind}\"}} {{\n",
                    g.ty(*bounds).name
                ));
                let next_indent = format!("{indent}  ");
                for (_, body) in roles {
                    emit_ops(g, body, &next_indent, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
            TileOp::Gather { dst, src, index } => {
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.gather %{}[%{}] : {}\n",
                    g.ty(*dst).name,
                    g.ty(*src).name,
                    g.ty(*index).name,
                    tile_dt(g.ty(*dst).dtype)
                ));
            }
            TileOp::Select {
                val_dst,
                idx_dst,
                src,
                k,
                largest,
            } => {
                out.push_str(&format!(
                    "{indent}(%{}, %{}) = cuda_tile.topk %{} {{k = {}, largest = {largest}}}\n",
                    g.ty(*val_dst).name,
                    g.ty(*idx_dst).name,
                    g.ty(*src).name,
                    trip_str(*k)
                ));
            }
            TileOp::StageLoop {
                label,
                trip_dim,
                step,
                stages,
                acc_slots,
                ping_pong,
                roles,
                ..
            } => {
                out.push_str(&format!(
                    "{indent}cuda_tile.for %iv_{label} in (%c0 to %trip_{} step %c{step}) {{stages = {stages} : i32, acc_slots = {acc_slots} : i32, ping_pong = {ping_pong}}} {{\n",
                    trip_str(*trip_dim)
                ));
                let next_indent = format!("{indent}  ");
                for (role, body) in roles {
                    if !matches!(role, TileRole::Unified) {
                        out.push_str(&format!("{next_indent}// role={role:?}\n"));
                    }
                    emit_ops(g, body, &next_indent, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
            TileOp::WarpMap(lanes) => {
                out.push_str(&format!("{indent}cuda_tile.warp_map {{\n"));
                let next_indent = format!("{indent}  ");
                for (role, body) in lanes {
                    out.push_str(&format!("{next_indent}// warp_role={role:?}\n"));
                    emit_ops(g, body, &next_indent, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
            TileOp::ProfileRegion { name, body } => {
                out.push_str(&format!("{indent}cuda_tile.region \"{name}\" {{\n"));
                let next_indent = format!("{indent}  ");
                emit_ops(g, body, &next_indent, out);
                out.push_str(&format!("{indent}}}\n"));
            }
            _ => emit_leaf(g, op, indent, out),
        }
    }
}

/// Lower a solved [`TileGraph`] into complete, structured `cuda_tile` MLIR
/// carrying verified SRAM footprint, persistent SM grid policy, and cluster
/// attributes.
pub fn emit_cuda(g: &TileGraph, target: TileTarget, sm: u32) -> Result<String, String> {
    let sol = solve_layouts(g, target)?;
    let (cga, grid_attr) = match g.grid {
        GridPolicy::Persistent {
            cluster_x, group_m, ..
        } => (
            cluster_x.max(1),
            format!(", persistent = true, group_m = {group_m}"),
        ),
        GridPolicy::Dynamic {
            cluster_x,
            minor_m,
            snake_w,
            ..
        } => (
            cluster_x.max(1),
            format!(", dynamic_sched = true, minor_m = {minor_m}, snake_w = {snake_w}"),
        ),
        GridPolicy::Tiled { .. } => (1, String::new()),
    };
    let mut args = Vec::new();
    for ty in &g.values {
        if matches!(ty.space, MemorySpace::Global | MemorySpace::Remote) {
            args.push(format!(
                "%{}: !cuda_tile.ptr<{}>",
                ty.name,
                tile_dt(ty.dtype)
            ));
        }
    }
    let mut out = format!(
        "cuda_tile.module @{} attributes {{sram_bytes = {} : i32, layout_iters = {} : i32}} {{\n\
         \x20 cuda_tile.entry @{}({}) attributes {{optimization_hints = <sm_{sm} = {{num_cta_in_cga = {cga}, max_divisibility = 16{grid_attr}}}>}} {{\n\
         \x20   %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n",
        g.name,
        sol.shared_plan.total_bytes,
        sol.iterations,
        g.name,
        args.join(", "),
    );
    emit_ops(g, &g.ops, "    ", &mut out);
    out.push_str("    cuda_tile.return\n  }\n}\n");
    Ok(out)
}
