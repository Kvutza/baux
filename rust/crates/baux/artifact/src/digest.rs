//! Canonical qualified digests (OCI/REAPI form `alg:hex`), the single
//! representation for content identity across Baux tooling. Bare hex is
//! never a digest: algorithm moves with the value so formats can migrate
//! (sha256 today, blake3 where already computed) without ambiguity. The
//! Python mirror lives in `admin/tools/digest.py` and shares test vectors.

use crate::blake3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alg {
    Blake3,
    Sha256,
}

impl Alg {
    pub fn name(self) -> &'static str {
        match self {
            Alg::Blake3 => "blake3",
            Alg::Sha256 => "sha256",
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "blake3" => Ok(Alg::Blake3),
            "sha256" => Ok(Alg::Sha256),
            other => Err(format!("unknown digest algorithm {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Digest {
    pub alg: Alg,
    pub hex: String,
    pub size: u64,
}

fn validhex(hex: &str) -> bool {
    hex.len() == 64
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Digest {
    pub fn blake(bytes: &[u8]) -> Self {
        Digest {
            alg: Alg::Blake3,
            hex: blake3::hash_hex(bytes),
            size: bytes.len() as u64,
        }
    }

    pub fn sha(bytes: &[u8]) -> Self {
        Digest {
            alg: Alg::Sha256,
            hex: blake3::sha256_hex(bytes),
            size: bytes.len() as u64,
        }
    }

    pub fn frombare(alg: Alg, hex: &str) -> Result<Self, String> {
        let hex = hex.to_ascii_lowercase();
        if !validhex(&hex) {
            return Err(format!("invalid {} digest hex", alg.name()));
        }
        Ok(Digest { alg, hex, size: 0 })
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let (alg, hex) = text
            .split_once(':')
            .ok_or_else(|| format!("digest must be qualified alg:hex, got {text}"))?;
        Digest::frombare(Alg::parse(alg)?, hex)
    }

    pub fn qualified(&self) -> String {
        format!("{}:{}", self.alg.name(), self.hex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_digest() {
        let empty = Digest::sha(b"");
        assert_eq!(
            empty.hex,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            Digest::sha(b"abc").hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            Digest::blake(b"").hex,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        let parsed = Digest::parse(&empty.qualified()).expect("roundtrip");
        assert_eq!(parsed.alg, Alg::Sha256);
        assert_eq!(parsed.hex, empty.hex);
        assert_eq!(parsed.size, 0);
        assert!(Digest::parse(&empty.hex).is_err());
        assert!(Digest::parse("md5:00").is_err());
        assert_eq!(Digest::sha(b"abc").size, 3);
    }
}
