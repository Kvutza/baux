//! ACID `redb` memo store persisting verified RSP file snapshots and cached
//! Buck2 toolchain/rlib metadata at `.cache/baux/sac.redb`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use deser::{Deserialize, Serialize};
use rayon::prelude::*;
use redb::{Database, ReadableTable, TableDefinition};

use super::types::FileSnap;

const CRATE_SNAPS: TableDefinition<&str, &str> = TableDefinition::new("sac_crate_snaps");
const PATCHED: TableDefinition<&str, &str> = TableDefinition::new("sac_patched");
const ARTIFACTS: TableDefinition<&str, &str> = TableDefinition::new("sac_artifacts");

/// Cached Buck2 toolchain and crate `.rlib` link metadata for Regime 1 patches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrateArt {
    pub rustc: String,
    pub sysroot: String,
    pub rlib: String,
    pub deps_dir: String,
}

/// Persistent memo store backed by `redb` with per-crate B-tree keys.
pub struct MemoStore {
    path: PathBuf,
    handle: OnceLock<Database>,
}

impl MemoStore {
    pub fn open_default(root: &Path) -> Self {
        Self {
            path: root.join(".cache/baux/sac.redb"),
            handle: OnceLock::new(),
        }
    }

    pub fn at(path: PathBuf) -> Self {
        Self {
            path,
            handle: OnceLock::new(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn db(&self) -> Result<&Database, String> {
        if let Some(db) = self.handle.get() {
            return Ok(db);
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let db = Database::create(&self.path)
            .map_err(|e| format!("open {}: {e}", self.path.display()))?;
        let _ = self.handle.set(db);
        self.handle
            .get()
            .ok_or_else(|| "memo db init failed".to_owned())
    }

    /// Load all persisted [`FileSnap`] records across all stored crates.
    pub fn load_snaps(&self) -> Result<BTreeMap<String, FileSnap>, String> {
        self.load_crates(None)
    }

    /// Load persisted [`FileSnap`] records strictly for `crates` in parallel.
    pub fn load_for(&self, crates: &[&str]) -> Result<BTreeMap<String, FileSnap>, String> {
        self.load_crates(Some(crates))
    }

    fn load_crates(&self, filter: Option<&[&str]>) -> Result<BTreeMap<String, FileSnap>, String> {
        if !self.path.is_file() {
            return Ok(BTreeMap::new());
        }
        let db = self.db()?;
        let tx = db.begin_read().map_err(|e| e.to_string())?;
        let Ok(table) = tx.open_table(CRATE_SNAPS) else {
            return Ok(BTreeMap::new());
        };
        let mut blobs = Vec::new();
        if let Some(names) = filter {
            for &name in names {
                if let Some(val) = table.get(name).map_err(|e| e.to_string())? {
                    blobs.push(val.value().to_owned());
                }
            }
        } else {
            for entry in table.iter().map_err(|e| e.to_string())? {
                let (_, v) = entry.map_err(|e| e.to_string())?;
                blobs.push(v.value().to_owned());
            }
        }
        let decoded: Vec<Vec<FileSnap>> = blobs
            .par_iter()
            .filter_map(|raw| baux_artifact::json::from_str::<Vec<FileSnap>>(raw).ok())
            .collect();
        let mut out = BTreeMap::new();
        for batch in decoded {
            for snap in batch {
                out.insert(snap.rel_path.clone(), snap);
            }
        }
        Ok(out)
    }

    /// Load Regime-1 patch-verified file snapshots (overlay ahead of Buck2
    /// rlib).
    pub fn load_patched(&self) -> Result<BTreeMap<String, FileSnap>, String> {
        if !self.path.is_file() {
            return Ok(BTreeMap::new());
        }
        let db = self.db()?;
        let tx = db.begin_read().map_err(|e| e.to_string())?;
        let Ok(table) = tx.open_table(PATCHED) else {
            return Ok(BTreeMap::new());
        };
        let mut out = BTreeMap::new();
        for entry in table.iter().map_err(|e| e.to_string())? {
            let (k, v) = entry.map_err(|e| e.to_string())?;
            if let Ok(snap) = baux_artifact::json::from_str::<FileSnap>(v.value()) {
                out.insert(k.value().to_owned(), snap);
            }
        }
        Ok(out)
    }

    /// Record one Regime-1 patch-verified file snapshot without advancing base
    /// rlib snaps.
    pub fn save_patched(&self, snap: &FileSnap) -> Result<(), String> {
        let db = self.db()?;
        let tx = db.begin_write().map_err(|e| e.to_string())?;
        {
            let mut table = tx.open_table(PATCHED).map_err(|e| e.to_string())?;
            let encoded = baux_artifact::json::to_string(snap).map_err(|e| e.to_string())?;
            table
                .insert(snap.rel_path.as_str(), encoded.as_str())
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())
    }

    /// Clear Regime-1 patch entries for crates that just completed a Buck2
    /// build.
    pub fn clear_patched(&self, crates: &[&str]) -> Result<(), String> {
        if !self.path.is_file() {
            return Ok(());
        }
        let db = self.db()?;
        let tx = db.begin_write().map_err(|e| e.to_string())?;
        {
            let mut table = tx.open_table(PATCHED).map_err(|e| e.to_string())?;
            let keys: Vec<String> = table
                .iter()
                .map_err(|e| e.to_string())?
                .filter_map(|row| {
                    let (k, v) = row.ok()?;
                    let snap: FileSnap = baux_artifact::json::from_str(v.value()).ok()?;
                    crates
                        .contains(&snap.crate_name.as_str())
                        .then(|| k.value().to_owned())
                })
                .collect();
            for k in keys {
                let _ = table.remove(k.as_str());
            }
        }
        tx.commit().map_err(|e| e.to_string())
    }

    /// Atomically replace persisted snapshots for the given crates.
    pub fn save_snaps(
        &self,
        crates: &[&str],
        snaps: &BTreeMap<String, FileSnap>,
    ) -> Result<(), String> {
        let encoded: Vec<(&str, String)> = crates
            .par_iter()
            .map(|&cname| {
                let batch: Vec<&FileSnap> =
                    snaps.values().filter(|s| s.crate_name == cname).collect();
                let json = baux_artifact::json::to_string(&batch).map_err(|e| e.to_string())?;
                Ok((cname, json))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let db = self.db()?;
        let tx = db.begin_write().map_err(|e| e.to_string())?;
        {
            let mut table = tx.open_table(CRATE_SNAPS).map_err(|e| e.to_string())?;
            for (cname, json) in &encoded {
                table
                    .insert(*cname, json.as_str())
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())
    }

    /// Load cached Buck2 link metadata for `crate_name`.
    pub fn load_art(&self, crate_name: &str) -> Result<Option<CrateArt>, String> {
        if !self.path.is_file() {
            return Ok(None);
        }
        let db = self.db()?;
        let tx = db.begin_read().map_err(|e| e.to_string())?;
        let Ok(table) = tx.open_table(ARTIFACTS) else {
            return Ok(None);
        };
        let Some(val) = table.get(crate_name).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        Ok(baux_artifact::json::from_str::<CrateArt>(val.value()).ok())
    }

    /// Persist Buck2 link metadata for `crate_name`.
    pub fn save_art(&self, crate_name: &str, art: &CrateArt) -> Result<(), String> {
        let db = self.db()?;
        let tx = db.begin_write().map_err(|e| e.to_string())?;
        {
            let mut table = tx.open_table(ARTIFACTS).map_err(|e| e.to_string())?;
            let encoded = baux_artifact::json::to_string(art).map_err(|e| e.to_string())?;
            table
                .insert(crate_name, encoded.as_str())
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())
    }

    /// Remove the persisted database file to reset verification state cleanly.
    pub fn clear(&self) -> Result<(), String> {
        if self.path.is_file() {
            fs::remove_file(&self.path)
                .map_err(|e| format!("remove {}: {e}", self.path.display()))?;
        }
        Ok(())
    }
}
