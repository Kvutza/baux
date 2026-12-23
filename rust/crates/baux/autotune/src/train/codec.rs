//! Resident weight audit, BLAKE3 digest, and SafeTensors export/import codec
//! for unified-IR training sessions.

use ::executor::target::{State, Target};
use baux::artifact::blake3;
use bayesop::StepGuard;

#[cfg(not(target_arch = "wasm32"))]
use baux::tensor_store::{DType as StoreDType, TensorData, encode_safetensors, parse_safetensors};

use super::session::{AuditTuple, PlanKind};
use super::slots;

pub fn audit_state<T: Target<Err = String>>(
    kind: &PlanKind<T>,
    st: &State<T>,
) -> Result<AuditTuple, String> {
    let table = slots::slot_table(kind);
    let (mut nans, mut infs) = (0usize, 0usize);
    let mut max_list = Vec::with_capacity(table.len());
    for slot in table {
        let elems: usize = slot.shape.iter().product();
        let vals = st.read_f32(slot.id, elems)?;
        let mut hi = 0.0f32;
        for &v in &vals {
            if v.is_nan() {
                nans += 1;
            } else if v.is_infinite() {
                infs += 1;
            } else {
                hi = hi.max(v.abs());
            }
        }
        max_list.push((slot.name, hi));
    }
    max_list.sort_by(|a, b| b.1.total_cmp(&a.1));
    max_list.truncate(8);
    Ok((nans == 0 && infs == 0, nans, infs, max_list))
}

pub fn digest_state<T: Target<Err = String>>(
    kind: &PlanKind<T>,
    st: &State<T>,
) -> Result<String, String> {
    let table = slots::slot_table(kind);
    let mut leaves = Vec::with_capacity(table.len() * blake3::OUT_LEN);
    for slot in table {
        let elems: usize = slot.shape.iter().product();
        let mut raw = vec![0u8; elems * 4];
        st.read_val(slot.id, &mut raw)?;
        leaves.extend_from_slice(&blake3::hash(&raw));
    }
    Ok(blake3::hash_hex(&leaves))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn export_state<T: Target<Err = String>>(
    kind: &PlanKind<T>,
    st: &State<T>,
    vocab: u32,
    width: u32,
    steps: u32,
    guard: StepGuard,
) -> Result<Vec<u8>, String> {
    let mut table = slots::slot_table(kind);
    table.extend(slots::state_table(kind));
    let mut payloads = Vec::with_capacity(table.len());
    for slot in &table {
        let elems: usize = slot.shape.iter().product();
        let mut raw = vec![0u8; elems * 4];
        st.read_val(slot.id, &mut raw)?;
        payloads.push(raw);
    }
    let views: Vec<TensorData<'_>> = table
        .iter()
        .zip(&payloads)
        .map(|(slot, raw)| TensorData {
            name: slot.name.as_str(),
            dtype: StoreDType::F32,
            shape: slot.shape.as_slice(),
            bytes: raw.as_slice(),
        })
        .collect();
    let meta = std::collections::BTreeMap::from([
        (String::from("format"), String::from("baux.ir-arena.v3")),
        (String::from("vocab"), vocab.to_string()),
        (String::from("width"), width.to_string()),
        (String::from("steps"), steps.to_string()),
        (String::from("exec_step"), st.step().to_string()),
        (
            String::from("guard_ema"),
            format!("{:016x}", guard.ema_loss.to_bits()),
        ),
        (
            String::from("guard_scale"),
            format!("{:08x}", guard.scale.to_bits()),
        ),
        (String::from("guard_backoffs"), guard.backoffs.to_string()),
    ]);
    encode_safetensors(meta, &views)
}

#[cfg(target_arch = "wasm32")]
pub fn export_state<T: Target<Err = String>>(
    _kind: &PlanKind<T>,
    _st: &State<T>,
    _vocab: u32,
    _width: u32,
    _steps: u32,
    _guard: StepGuard,
) -> Result<Vec<u8>, String> {
    Err(String::from("safetensors export requires disk-bpann"))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn import_state<T: Target<Err = String>>(
    kind: &PlanKind<T>,
    st: &mut State<T>,
    steps: &mut u32,
    guard: &mut StepGuard,
    blob: &[u8],
) -> Result<(), String> {
    let required = slots::slot_table(kind);
    let optional = slots::state_table(kind);
    let (meta, views) = parse_safetensors(blob)?;
    let marked = required
        .into_iter()
        .map(|s| (s, true))
        .chain(optional.into_iter().map(|s| (s, false)));
    let mut writes = Vec::new();
    for (slot, needed) in marked {
        let Ok(idx) = views.binary_search_by(|v| v.name.as_str().cmp(slot.name.as_str())) else {
            if needed {
                return Err(format!("checkpoint missing tensor {:?}", slot.name));
            }
            continue;
        };
        let view = &views[idx];
        if view.dtype != StoreDType::F32 || view.shape != slot.shape {
            return Err(format!(
                "tensor {:?} expected F32 {:?}, got {:?} {:?}",
                slot.name, slot.shape, view.dtype, view.shape
            ));
        }
        writes.push((slot.id, view.range()));
    }
    let next_steps = match meta.get("steps") {
        Some(raw) => raw
            .parse::<u32>()
            .map_err(|_| format!("checkpoint steps {raw:?} is not a u32"))?,
        None => *steps,
    };
    let next_exec = match meta.get("exec_step") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| format!("checkpoint exec_step {raw:?} is not a u64"))?,
        None => u64::from(next_steps),
    };
    let mut next_guard = *guard;
    if let Some(raw) = meta.get("guard_ema") {
        let bits = u64::from_str_radix(raw, 16)
            .map_err(|_| format!("checkpoint guard_ema {raw:?} is not hex"))?;
        next_guard.ema_loss = f64::from_bits(bits);
    }
    if let Some(raw) = meta.get("guard_scale") {
        let bits = u32::from_str_radix(raw, 16)
            .map_err(|_| format!("checkpoint guard_scale {raw:?} is not hex"))?;
        next_guard.scale = f32::from_bits(bits);
    }
    if let Some(raw) = meta.get("guard_backoffs") {
        next_guard.backoffs = raw
            .parse()
            .map_err(|_| format!("checkpoint guard_backoffs {raw:?} is not a u32"))?;
    }
    for (id, range) in writes {
        st.write_val(id, &blob[range])?;
    }
    *steps = next_steps;
    *guard = next_guard;
    st.set_step(next_exec);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub fn import_state<T: Target<Err = String>>(
    _kind: &PlanKind<T>,
    _st: &mut State<T>,
    _steps: &mut u32,
    _guard: &mut StepGuard,
    _blob: &[u8],
) -> Result<(), String> {
    Err(String::from("safetensors import requires disk-bpann"))
}

pub fn check_inventory(
    inventory: &[(String, Vec<usize>)],
    raw: &[u8],
    step: u32,
) -> Result<(), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (_, views) = parse_safetensors(raw)?;
        for (name, _) in inventory {
            if views
                .binary_search_by(|v| v.name.as_str().cmp(name.as_str()))
                .is_err()
            {
                return Err(format!("checkpoint step {step} missing tensor {name:?}"));
            }
        }
    }
    #[allow(unused_variables)]
    let _ = (inventory, raw, step);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_entry(entry: &baux::artifact::json::Value) -> Option<(String, Vec<usize>)> {
    let tname = entry.get("name")?.as_str()?.to_string();
    let shape_seq = entry.get("shape")?.as_seq()?;
    let shape: Vec<usize> = shape_seq
        .iter()
        .filter_map(|d| d.as_u64().map(|v| v as usize))
        .collect();
    (shape.len() == shape_seq.len()).then_some((tname, shape))
}

pub fn check_manifest(
    manifest_text: &str,
    step: u32,
    name: &str,
    raw: &[u8],
) -> Result<(), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let doc: baux::artifact::json::Value =
            baux::artifact::json::from_str(manifest_text).map_err(|e| e.to_string())?;
        let comps = doc
            .get("components")
            .and_then(|c| c.as_seq())
            .ok_or_else(|| String::from("manifest missing components"))?;
        let comp = comps
            .iter()
            .find(|c| c.get("name").and_then(|n| n.as_str()) == Some(name))
            .ok_or_else(|| format!("manifest missing component {name:?}"))?;
        let mut expected: Vec<(String, Vec<usize>)> = comp
            .get("tensors")
            .and_then(|t| t.as_seq())
            .map(|ts| ts.iter().filter_map(parse_entry).collect())
            .unwrap_or_default();
        let (_, views) = parse_safetensors(raw)?;
        let mut actual: Vec<(String, Vec<usize>)> = views
            .iter()
            .map(|v| (v.name.clone(), v.shape.clone()))
            .collect();
        expected.sort();
        actual.sort();
        if expected != actual {
            return Err(format!(
                "checkpoint step {step} manifest inventory mismatch for {name:?}"
            ));
        }
    }
    #[allow(unused_variables)]
    let _ = (manifest_text, step, name, raw);
    Ok(())
}
