//! Mach-O / Metal binary archive register and spill metrics inspection.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArchiveMetrics {
    pub text_bytes: usize,
    pub gpr_count: u16,
    pub uniform_register_count: u16,
    pub spill_bytes: u16,
    pub threadgroup_memory_bytes: u16,
}

fn be_u32(buf: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        buf.get(off..off.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_u16(buf: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        buf.get(off..off.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn read_u32(buf: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        buf.get(off..off.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_u64(buf: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        buf.get(off..off.checked_add(8)?)?.try_into().ok()?,
    ))
}

pub fn archive_metrics(bytes: &[u8]) -> Option<ArchiveMetrics> {
    let mut compute = None;
    visit_sections(gpu_slice(bytes)?, |seg, sect, slice| {
        if seg.starts_with(b"__TEXT\0") && sect.starts_with(b"__compute\0") && compute.is_none() {
            compute = Some(slice);
        }
    })?;
    let mut text_bytes = 0usize;
    let mut metadata = None;
    visit_sections(compute?, |seg, sect, slice| {
        if seg.starts_with(b"__TEXT\0") && sect.starts_with(b"__text\0") {
            text_bytes = slice.len();
        } else if seg.starts_with(b"__GPU_METADATA") && sect.starts_with(b"__compute\0") {
            metadata = Some(slice);
        }
    })?;
    scan_metadata(metadata?, text_bytes)
}

fn gpu_slice(bytes: &[u8]) -> Option<&[u8]> {
    let magic = be_u32(bytes, 0)?;
    if magic != 0xcbfe_babe && magic != 0xcafe_babe {
        return None;
    }
    for index in 0..be_u32(bytes, 4)? as usize {
        let entry = 8usize.checked_add(index.checked_mul(20)?)?;
        if be_u32(bytes, entry)? == 0x0100_0013 {
            let offset = be_u32(bytes, entry + 8)? as usize;
            let size = be_u32(bytes, entry + 12)? as usize;
            return bytes.get(offset..offset.checked_add(size)?);
        }
    }
    None
}

fn visit_sections<'a>(
    mach: &'a [u8],
    mut f: impl FnMut(&'a [u8], &'a [u8], &'a [u8]),
) -> Option<()> {
    if read_u32(mach, 0)? != 0xfeed_facf {
        return None;
    }
    let mut cmd_off = 32usize;
    for _ in 0..read_u32(mach, 16)? as usize {
        let cmdsize = read_u32(mach, cmd_off + 4)? as usize;
        if cmdsize < 8 {
            return None;
        }
        if read_u32(mach, cmd_off)? == 0x19 {
            for sect in 0..read_u32(mach, cmd_off + 64)? as usize {
                let so = cmd_off
                    .checked_add(72)?
                    .checked_add(sect.checked_mul(80)?)?;
                let size = read_u64(mach, so + 40)? as usize;
                let offset = read_u32(mach, so + 48)? as usize;
                f(
                    mach.get(so + 16..so + 32)?,
                    mach.get(so..so + 16)?,
                    mach.get(offset..offset.checked_add(size)?)?,
                );
            }
        }
        cmd_off = cmd_off.checked_add(cmdsize)?;
    }
    Some(())
}

fn scan_metadata(buf: &[u8], text_bytes: usize) -> Option<ArchiveMetrics> {
    let needle = b"agc.main\0";
    let mut pos = buf
        .windows(needle.len())
        .position(|window| window == needle)?;
    while pos + 4 <= buf.len() {
        if let Some(metrics) = vtable_metrics(buf, pos, text_bytes)? {
            return Some(metrics);
        }
        pos += 4;
    }
    None
}

fn vtable_metrics(buf: &[u8], pos: usize, text_bytes: usize) -> Option<Option<ArchiveMetrics>> {
    let soff = read_u32(buf, pos)? as i32 as isize;
    let vt_isize = (pos as isize).checked_sub(soff)?;
    if vt_isize < 0 || (vt_isize as usize) + 4 > buf.len() || !(vt_isize as usize).is_multiple_of(2)
    {
        return Some(None);
    }
    let vt = vt_isize as usize;
    let vlen = read_u16(buf, vt)? as usize;
    let tlen = read_u16(buf, vt + 2)? as usize;
    if vlen < 64
        || !(40..=120).contains(&tlen)
        || vt.checked_add(vlen)? > buf.len()
        || pos.checked_add(tlen)? > buf.len()
        || pos < vt + vlen
    {
        return Some(None);
    }
    let nfields = (vlen - 4) / 2;
    for field in 0..nfields {
        let fo = read_u16(buf, vt + 4 + 2 * field)? as usize;
        if fo != 0 && (fo < 4 || fo >= tlen) {
            return Some(None);
        }
    }
    let fo0 = read_u16(buf, vt + 4)? as usize;
    if fo0 == 0 {
        return Some(None);
    }
    Some(Some(ArchiveMetrics {
        text_bytes,
        gpr_count: field_val(buf, vt, pos, nfields, 0),
        uniform_register_count: field_val(buf, vt, pos, nfields, 1),
        spill_bytes: field_val(buf, vt, pos, nfields, 14),
        threadgroup_memory_bytes: field_val(buf, vt, pos, nfields, 28),
    }))
}

fn field_val(buf: &[u8], vt: usize, pos: usize, nfields: usize, field: usize) -> u16 {
    if field >= nfields {
        return 0;
    }
    let fo = read_u16(buf, vt + 4 + 2 * field).unwrap_or(0) as usize;
    if fo == 0 {
        0
    } else {
        read_u16(buf, pos + fo).unwrap_or(0)
    }
}
