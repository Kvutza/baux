//! Tile IR binary bytecode header writer and structural stream verifier.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::version::{TileIrVersion, version_triple};
use super::wire::{ALIGN_BYTE, Section, TILEIR_MAGIC, TileHeader, read_byte, read_varint};

pub(super) fn write_header(out: &mut Vec<u8>, ver: TileIrVersion) {
    let (major, minor, tag) = version_triple(ver);
    out.extend_from_slice(&TILEIR_MAGIC);
    out.push(major);
    out.push(minor);
    out.extend_from_slice(&tag.to_le_bytes());
}

fn check_pad(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let align_u64 = read_varint(bytes, pos)?;
    if !align_u64.is_power_of_two() {
        return Err(format!("invalid tileir section alignment {align_u64}"));
    }
    let align =
        usize::try_from(align_u64).map_err(|_| String::from("tileir alignment overflow"))?;
    if align < 2 {
        return Ok(());
    }
    let pad = (align - (*pos % align)) % align;
    for _ in 0..pad {
        let b = read_byte(bytes, pos)?;
        if b != ALIGN_BYTE {
            return Err(format!(
                "tileir bad alignment pad 0x{b:02X} (expected 0x{ALIGN_BYTE:02X})"
            ));
        }
    }
    Ok(())
}

/// Parse and structurally verify a binary `.tileir` bytecode stream header and
/// every section framing/alignment record through `EndOfBytecode`.
pub fn decode_header(bytes: &[u8]) -> Result<TileHeader, String> {
    if bytes.len() < 12 {
        return Err(String::from("truncated tileir header"));
    }
    if bytes[..8] != TILEIR_MAGIC {
        return Err(String::from("invalid tileir magic"));
    }
    let major = bytes[8];
    let minor = bytes[9];
    let tag = u16::from_le_bytes([bytes[10], bytes[11]]);

    let mut pos = 12usize;
    let mut sections: u32 = 0;
    loop {
        let hdr = read_byte(bytes, &mut pos)?;
        let id = hdr & 0x7F;
        let has_align = (hdr & 0x80) != 0;
        let sec =
            Section::from_code(id).ok_or_else(|| format!("unknown tileir section id {id}"))?;
        if sec == Section::EndOfBytecode {
            if has_align {
                return Err(String::from("tileir end marker cannot carry alignment"));
            }
            if pos != bytes.len() {
                return Err(String::from("trailing bytes after tileir end marker"));
            }
            return Ok(TileHeader {
                major,
                minor,
                tag,
                sections,
            });
        }
        let len_u64 = read_varint(bytes, &mut pos)?;
        let len =
            usize::try_from(len_u64).map_err(|_| String::from("tileir section length overflow"))?;
        if has_align {
            check_pad(bytes, &mut pos)?;
        }
        let end = pos
            .checked_add(len)
            .ok_or_else(|| String::from("tileir section bounds overflow"))?;
        if end > bytes.len() {
            return Err(String::from("truncated tileir section payload"));
        }
        pos = end;
        sections = sections
            .checked_add(1)
            .ok_or_else(|| String::from("tileir section count overflow"))?;
    }
}
