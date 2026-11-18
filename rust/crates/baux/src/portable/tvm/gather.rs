//! General StableHLO gather and scatter, including batching, collapsed/inserted
//! windows and arbitrary index-vector position.
use super::RawAny as Value;
use super::compiler::{array, binary, call, combine, identity, integer, iteration, reduce_tensor};
use super::contraction::dimensions;
use super::element::{cast, clamp, compute, index, load, select};
use super::graph::Node;
use crate::portable::tensor_layout::Result;

fn parse_dim(numbers: &str) -> Result<usize> {
    // MLIR's canonical printer omits the default value, index_vector_dim=0.
    Ok(numbers
        .split_once("index_vector_dim = ")
        .map(|(_, tail)| {
            tail.split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("")
                .parse::<usize>()
                .map_err(|e| e.to_string())
        })
        .transpose()?
        .unwrap_or(0))
}

pub(super) fn lower(node: &Node, args: &[Value], shapes: &[Vec<i64>]) -> Result<Value> {
    let data_shape = &shapes[node.inputs[0]];
    let index_shape = &shapes[node.inputs[1]];
    let numbers = node.text("dimension_numbers")?;
    let offsets = dimensions(numbers, "offset_dims")?;
    let collapsed = dimensions(numbers, "collapsed_slice_dims")?;
    let mapping = dimensions(numbers, "start_index_map")?;
    let data_batch = dimensions(numbers, "operand_batching_dims")?;
    let index_batch = dimensions(numbers, "start_indices_batching_dims")?;
    let vector = parse_dim(numbers)?;
    let windows = node.integers("slice_sizes")?;
    let batch_output = (0..node.shape.len())
        .filter(|i| !offsets.contains(i))
        .collect::<Vec<_>>();
    let window_input = (0..data_shape.len())
        .filter(|i| !collapsed.contains(i) && !data_batch.contains(i))
        .collect::<Vec<_>>();
    compute(&node.shape, "gather", |output| {
        let mut indices = vec![];
        let mut batch = 0;
        for axis in 0..index_shape.len() {
            if axis == vector {
                indices.push(index(0)?);
            } else {
                indices.push(output[batch_output[batch]].clone());
                batch += 1;
            }
        }
        let mut source = vec![];
        for (axis, &extent) in data_shape.iter().enumerate() {
            let mut start = if let Some(position) = mapping.iter().position(|&i| i == axis) {
                let mut location = indices.clone();
                if vector < index_shape.len() {
                    location[vector] = index(position as i64)?;
                }
                clamp(load(&args[1], &location)?, extent - windows[axis])?
            } else {
                index(0)?
            };
            if let Some(position) = data_batch.iter().position(|&i| i == axis) {
                start = indices[index_batch[position]].clone();
            }
            if let Some(position) = window_input.iter().position(|&i| i == axis) {
                start = binary("prim._OpAdd", start, output[offsets[position]].clone())?;
            }
            source.push(start);
        }
        load(&args[0], &source)
    })
}

struct ScatterDims {
    update_win: Vec<usize>,
    inserted: Vec<usize>,
    op_batch: Vec<usize>,
    idx_batch: Vec<usize>,
    map: Vec<usize>,
    vector: usize,
}

impl ScatterDims {
    fn parse(numbers: &str) -> Result<Self> {
        let mut op_batch = dimensions(numbers, "input_batching_dims")?;
        if op_batch.is_empty() {
            op_batch = dimensions(numbers, "operand_batching_dims")?;
        }
        Ok(Self {
            update_win: dimensions(numbers, "update_window_dims")?,
            inserted: dimensions(numbers, "inserted_window_dims")?,
            op_batch,
            idx_batch: dimensions(numbers, "scatter_indices_batching_dims")?,
            map: dimensions(numbers, "scatter_dims_to_operand_dims")?,
            vector: parse_dim(numbers)?,
        })
    }
}

fn scatter_match(
    dims: &ScatterDims,
    shapes: &[&[i64]; 3],
    indices_val: &Value,
    out_vars: &[Value],
    idx_coords: &mut [Value],
    upd_coords: &mut [Value],
) -> Result<Value> {
    let [data_shape, index_shape, update_shape] = *shapes;
    let op_win_count = (0..data_shape.len())
        .filter(|a| !dims.inserted.contains(a) && !dims.op_batch.contains(a))
        .count();
    if op_win_count != dims.update_win.len() {
        return Err("scatter update_window_dims count mismatch".into());
    }
    let mut hit = integer("bool", 1)?;
    let mut win_i = 0usize;
    for (axis, &extent) in data_shape.iter().enumerate() {
        if dims.op_batch.contains(&axis) {
            continue;
        }
        let start = if let Some(pos) = dims.map.iter().position(|&m| m == axis) {
            if dims.vector < index_shape.len() {
                idx_coords[dims.vector] = index(pos as i64)?;
            }
            cast(load(indices_val, idx_coords)?, "int64")?
        } else {
            index(0)?
        };
        if dims.inserted.contains(&axis) {
            let eq = binary("prim._OpEQ", out_vars[axis].clone(), start)?;
            hit = binary("prim._OpAnd", hit, eq)?;
            continue;
        }
        let ua = dims.update_win[win_i];
        let win_len = update_shape[ua];
        win_i += 1;
        let s_lo = binary("prim._OpGE", start.clone(), index(0)?)?;
        let s_hi = binary("prim._OpLE", start.clone(), index(extent - win_len)?)?;
        let offset = binary("prim._OpSub", out_vars[axis].clone(), start)?;
        let o_lo = binary("prim._OpGE", offset.clone(), index(0)?)?;
        let o_hi = binary("prim._OpLT", offset.clone(), index(win_len)?)?;
        let ok = binary(
            "prim._OpAnd",
            binary("prim._OpAnd", s_lo, s_hi)?,
            binary("prim._OpAnd", o_lo, o_hi)?,
        )?;
        hit = binary("prim._OpAnd", hit, ok)?;
        upd_coords[ua] = clamp(offset, win_len - 1)?;
    }
    Ok(hit)
}

pub(super) fn scatter(node: &Node, args: &[Value], shapes: &[Vec<i64>]) -> Result<Value> {
    let data_shape = &shapes[node.inputs[0]];
    let index_shape = &shapes[node.inputs[1]];
    let update_shape = &shapes[node.inputs[2]];
    if index_shape.contains(&0) || update_shape.contains(&0) {
        return compute(&node.shape, "scatter", |o| load(&args[0], o));
    }
    let dims = ScatterDims::parse(node.text("scatter_dimension_numbers")?)?;
    let batch_axes: Vec<usize> = (0..index_shape.len())
        .filter(|&a| a != dims.vector)
        .collect();
    let upd_scatter: Vec<usize> = (0..update_shape.len())
        .filter(|a| !dims.update_win.contains(a))
        .collect();
    if batch_axes.len() != upd_scatter.len() {
        return Err("scatter update batch axes do not match scatter_indices".into());
    }
    let (mut out_axes, mut out_vars) = (Vec::new(), Vec::new());
    for (a, &extent) in data_shape.iter().enumerate() {
        let (it, var) = iteration(extent, &format!("i{a}"), 0)?;
        out_axes.push(it);
        out_vars.push(var);
    }
    let (mut red_axes, mut idx_coords, mut upd_coords) = (
        Vec::new(),
        vec![index(0)?; index_shape.len()],
        vec![index(0)?; update_shape.len()],
    );
    for (bi, &ia) in batch_axes.iter().enumerate() {
        let coord = if let Some(pos) = dims.idx_batch.iter().position(|&x| x == ia) {
            out_vars[dims.op_batch[pos]].clone()
        } else {
            let (it, var) = iteration(index_shape[ia], &format!("r{bi}"), 2)?;
            red_axes.push(it);
            var
        };
        idx_coords[ia] = coord.clone();
        upd_coords[upd_scatter[bi]] = coord;
    }
    let hit = scatter_match(
        &dims,
        &[data_shape, index_shape, update_shape],
        &args[1],
        &out_vars,
        &mut idx_coords,
        &mut upd_coords,
    )?;
    let reducer = if node.dtype == "bool" {
        match node.reducer.as_str() {
            "add" | "maximum" => "or",
            "multiply" | "minimum" => "and",
            other => other,
        }
    } else {
        &node.reducer
    };
    let contrib = select(
        hit,
        load(&args[2], &upd_coords)?,
        identity(&node.dtype, reducer)?,
    )?;
    if red_axes.is_empty() {
        let body = combine(&node.dtype, reducer, load(&args[0], &out_vars)?, contrib)?;
        let op = call(
            "te.ComputeOp",
            &mut [
                Value::string("scatter")?,
                Value::string("")?,
                Value::none(),
                array(&out_axes)?,
                array(&[body])?,
            ],
        )?;
        return call("te.OpGetOutput", &mut [op, Value::integer(0)]);
    }
    let delta = reduce_tensor(
        contrib,
        &out_axes,
        &red_axes,
        &node.dtype,
        reducer,
        "scatter",
    )?;
    compute(&node.shape, "scatter", |o| {
        combine(&node.dtype, reducer, load(&args[0], o)?, load(&delta, o)?)
    })
}
