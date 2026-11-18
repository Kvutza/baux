use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path};

use super::{check_noleak, walk_files};

pub(super) const WASM_ARCNAME: &str = "baux/baux_rust.cpython-312-wasm32-emscripten.so";

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn u16_le(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn u32_le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn raw_deflate(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 32 || data.len() > u32::MAX as usize {
        return None;
    }
    let out = miniz_oxide::deflate::compress_to_vec(data, 9);
    if out.len() >= data.len() {
        return None;
    }
    Some(out)
}

struct ZipMeta {
    method: u16,
    crc: u32,
    comp_len: u32,
    uncomp_len: u32,
    name_len: u16,
    offset: u32,
}

fn write_local(out: &mut Vec<u8>, name_bytes: &[u8], payload: &[u8], m: &ZipMeta) {
    u32_le(out, 0x0403_4b50);
    u16_le(out, 20);
    u16_le(out, 0);
    u16_le(out, m.method);
    u16_le(out, 0);
    u16_le(out, 0x21);
    u32_le(out, m.crc);
    u32_le(out, m.comp_len);
    u32_le(out, m.uncomp_len);
    u16_le(out, m.name_len);
    u16_le(out, 0);
    out.extend_from_slice(name_bytes);
    out.extend_from_slice(payload);
}

fn write_central(central: &mut Vec<u8>, name_bytes: &[u8], m: &ZipMeta) {
    u32_le(central, 0x0201_4b50);
    u16_le(central, 0x0314);
    u16_le(central, 20);
    u16_le(central, 0);
    u16_le(central, m.method);
    u16_le(central, 0);
    u16_le(central, 0x21);
    u32_le(central, m.crc);
    u32_le(central, m.comp_len);
    u32_le(central, m.uncomp_len);
    u16_le(central, m.name_len);
    u16_le(central, 0);
    u16_le(central, 0);
    u16_le(central, 0);
    u16_le(central, 0);
    u32_le(central, 0o100644_u32 << 16);
    u32_le(central, m.offset);
    central.extend_from_slice(name_bytes);
}

fn finish_zip(out: &mut Vec<u8>, central: &[u8], entry_count: usize) -> Result<(), String> {
    let central_offset =
        u32::try_from(out.len()).map_err(|_| "ZIP central directory exceeded 4 GiB".to_string())?;
    let central_len =
        u32::try_from(central.len()).map_err(|_| "ZIP central directory too large".to_string())?;
    let count = u16::try_from(entry_count).map_err(|_| "Too many ZIP entries".to_string())?;
    out.extend_from_slice(central);
    let mut eocd = [0_u8; 22];
    eocd[0..4].copy_from_slice(&0x0605_4b50_u32.to_le_bytes());
    eocd[8..10].copy_from_slice(&count.to_le_bytes());
    eocd[10..12].copy_from_slice(&count.to_le_bytes());
    eocd[12..16].copy_from_slice(&central_len.to_le_bytes());
    eocd[16..20].copy_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&eocd);
    Ok(())
}

fn deterministic_zip(entries: &BTreeMap<String, Vec<u8>>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("ZIP entry path too long: {name}"))?;
        let offset = u32::try_from(out.len())
            .map_err(|_| "ZIP payload exceeded 4 GiB offset limit".to_string())?;
        let uncomp_len =
            u32::try_from(data.len()).map_err(|_| format!("ZIP entry too large: {name}"))?;
        let crc = crc32(data);
        let deflated = raw_deflate(data);
        let (method, payload): (u16, &[u8]) = match deflated.as_deref() {
            Some(compressed) => (8, compressed),
            None => (0, data.as_slice()),
        };
        let comp_len = u32::try_from(payload.len())
            .map_err(|_| format!("Compressed ZIP entry too large: {name}"))?;
        let meta = ZipMeta {
            method,
            crc,
            comp_len,
            uncomp_len,
            name_len,
            offset,
        };
        write_local(&mut out, name_bytes, payload, &meta);
        write_central(&mut central, name_bytes, &meta);
    }

    finish_zip(&mut out, &central, entries.len())?;
    Ok(out)
}

fn skip_pyfile(src: &Path) -> bool {
    for comp in src.components() {
        if let Component::Normal(name) = comp {
            let s = name.to_string_lossy();
            if matches!(
                s.as_ref(),
                "__pycache__" | ".ruff_cache" | ".pytest_cache" | ".mypy_cache"
            ) {
                return true;
            }
        }
    }
    matches!(
        src.extension().and_then(|e| e.to_str()),
        Some("pyc" | "pyo" | "so" | "pyd" | "dylib")
    )
}

pub(super) fn pyzip_bytes(root: &Path, so_payload: &[u8]) -> Result<Vec<u8>, String> {
    let py_root = root.join("python/baux");
    if !py_root.is_dir() {
        return Err(format!(
            "Required browser REPL source not found: {}",
            py_root.display()
        ));
    }

    let mut py_files = Vec::new();
    walk_files(&py_root, &mut py_files)?;
    py_files.sort();

    let mut entries = BTreeMap::new();
    for src in py_files {
        if skip_pyfile(&src) {
            continue;
        }
        let rel = src
            .strip_prefix(&py_root)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let arcname = format!("baux/{rel}");
        let payload = fs::read(&src).map_err(|e| format!("read {}: {e}", src.display()))?;
        check_noleak(&arcname, &payload)?;
        entries.insert(arcname, payload);
    }

    check_noleak(WASM_ARCNAME, so_payload)?;
    entries.insert(WASM_ARCNAME.to_string(), so_payload.to_vec());
    deterministic_zip(&entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_deterministic() {
        let mut entries = BTreeMap::new();
        entries.insert(
            "baux/hello.py".to_string(),
            b"print('hello baux')".repeat(40),
        );
        let z1 = deterministic_zip(&entries).expect("zip 1");
        let z2 = deterministic_zip(&entries).expect("zip 2");
        assert_eq!(z1, z2);
        assert!(z1.len() < 400);
        assert_eq!(&z1[0..4], &[0x50, 0x4b, 0x03, 0x04]);
    }
}
