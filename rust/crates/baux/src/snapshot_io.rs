//! Hardened binary checkpoint primitives with bounded allocation and BLAKE3
//! authentication.

use ndarray::{Array1, Array2};

use crate::error::ENNError;

mod encode;
pub(crate) use encode::{
    FREEZE_MAGIC, MAX_BYTES, MAX_DIM, MAX_METRICS, MAX_OBS, MAX_PENDING, MAX_REGIONS, MAX_SOBOL,
    MAX_TEXT, SNAPSHOT_VERSION, bad_state, seal_frame, write_arr, write_bool, write_byte,
    write_header, write_int, write_len, write_mat, write_quad, write_real, write_slice, write_uint,
    write_word,
};

pub(crate) struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    pub(crate) fn open_frame(bytes: &'a [u8]) -> Result<Self, ENNError> {
        if bytes.len() > MAX_BYTES {
            return Err(bad_state("frozen state exceeds maximum allowed byte size"));
        }
        if bytes.len() < 48 {
            return Err(bad_state("frozen state buffer too short"));
        }
        let (payload, tag) = bytes.split_at(bytes.len() - 32);
        if &payload[..8] != FREEZE_MAGIC {
            return Err(bad_state("invalid or unsupported frozen state magic"));
        }
        if crate::artifact::blake3::hash(payload).as_slice() != tag {
            return Err(bad_state("frozen optimizer BLAKE3 integrity check failed"));
        }
        let mut reader = Self {
            bytes: payload,
            pos: 8,
        };
        let version = reader.read_word()?;
        if version != SNAPSHOT_VERSION {
            return Err(bad_state("unsupported frozen state wire version"));
        }
        Ok(reader)
    }

    pub(crate) fn from_slice(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn finish(&self) -> Result<(), ENNError> {
        if self.pos != self.bytes.len() {
            return Err(bad_state("trailing bytes in frozen state payload"));
        }
        Ok(())
    }

    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ENNError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| bad_state("frozen state read offset overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| bad_state("truncated frozen state payload"))?;
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_byte(&mut self) -> Result<u8, ENNError> {
        Ok(self.read_bytes(1)?[0])
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool, ENNError> {
        match self.read_byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad_state("invalid boolean tag in frozen state")),
        }
    }

    pub(crate) fn read_int(&mut self) -> Result<i32, ENNError> {
        let raw = self.read_bytes(4)?;
        let mut arr = [0u8; 4];
        arr.copy_from_slice(raw);
        Ok(i32::from_le_bytes(arr))
    }

    pub(crate) fn read_uint(&mut self) -> Result<u32, ENNError> {
        let raw = self.read_bytes(4)?;
        let mut arr = [0u8; 4];
        arr.copy_from_slice(raw);
        Ok(u32::from_le_bytes(arr))
    }

    pub(crate) fn read_word(&mut self) -> Result<u64, ENNError> {
        let raw = self.read_bytes(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(raw);
        Ok(u64::from_le_bytes(arr))
    }

    pub(crate) fn read_quad(&mut self) -> Result<u128, ENNError> {
        let raw = self.read_bytes(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(raw);
        Ok(u128::from_le_bytes(arr))
    }

    pub(crate) fn read_len(&mut self, max_len: usize) -> Result<usize, ENNError> {
        let raw = self.read_word()?;
        let val =
            usize::try_from(raw).map_err(|_| bad_state("frozen length exceeds platform usize"))?;
        if val > max_len {
            return Err(bad_state("frozen length exceeds safety limit"));
        }
        Ok(val)
    }

    pub(crate) fn read_real(&mut self) -> Result<f64, ENNError> {
        Ok(f64::from_bits(self.read_word()?))
    }

    pub(crate) fn read_finite(&mut self) -> Result<f64, ENNError> {
        let val = self.read_real()?;
        if !val.is_finite() {
            return Err(bad_state("non-finite float in frozen state"));
        }
        Ok(val)
    }

    pub(crate) fn read_vec(
        &mut self,
        max_len: usize,
        require_finite: bool,
    ) -> Result<Vec<f64>, ENNError> {
        let len = self.read_len(max_len)?;
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| bad_state("frozen vector byte size overflow"))?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| bad_state("frozen vector allocation failed"))?;
        for &chunk in raw.as_chunks::<8>().0 {
            let val = f64::from_bits(u64::from_le_bytes(chunk));
            if require_finite && !val.is_finite() {
                return Err(bad_state("non-finite element in frozen vector"));
            }
            out.push(val);
        }
        Ok(out)
    }

    pub(crate) fn read_arr(
        &mut self,
        expected_len: usize,
        require_finite: bool,
    ) -> Result<Array1<f64>, ENNError> {
        let vals = self.read_vec(expected_len, require_finite)?;
        if vals.len() != expected_len {
            return Err(bad_state("frozen array length mismatch"));
        }
        Ok(Array1::from_vec(vals))
    }

    pub(crate) fn read_mat(
        &mut self,
        max_rows: usize,
        max_cols: usize,
        require_finite: bool,
    ) -> Result<Array2<f64>, ENNError> {
        let rows = self.read_len(max_rows)?;
        let cols = self.read_len(max_cols)?;
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| bad_state("frozen matrix element count overflow"))?;
        let byte_len = total
            .checked_mul(8)
            .ok_or_else(|| bad_state("frozen matrix byte size overflow"))?;
        let raw = self.read_bytes(byte_len)?;
        let mut vals = Vec::new();
        vals.try_reserve_exact(total)
            .map_err(|_| bad_state("frozen matrix allocation failed"))?;
        for &chunk in raw.as_chunks::<8>().0 {
            let val = f64::from_bits(u64::from_le_bytes(chunk));
            if require_finite && !val.is_finite() {
                return Err(bad_state("non-finite element in frozen matrix"));
            }
            vals.push(val);
        }
        Array2::from_shape_vec((rows, cols), vals).map_err(|e| bad_state(e.to_string()))
    }

    pub(crate) fn read_str(&mut self, max_len: usize) -> Result<String, ENNError> {
        let len = self.read_len(max_len)?;
        let raw = self.read_bytes(len)?;
        let s =
            std::str::from_utf8(raw).map_err(|_| bad_state("invalid UTF-8 in frozen string"))?;
        Ok(s.to_owned())
    }
}
