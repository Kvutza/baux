//! File-backed baux configuration (`~/.baux/config.toml`).

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use deser::{Deserialize, Serialize};

/// Default path: `~/.baux/config.toml`.
pub fn config_path() -> PathBuf {
    home_dir().join(".baux").join("config.toml")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Ensure the config file exists at `path`. If missing, creates the file with
/// default settings along with any missing parent directories.
pub fn ensure_config(path: &Path) -> Result<(), String> {
    match fs::metadata(path) {
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(format!("read config {}: {error}", path.display())),
    }
    let create = || -> Result<(), String> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let text = crate::baux::artifact::toml::pretty_string(&ConfigFile::default())
            .map_err(|error| error.to_string())?;
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
        {
            Ok(mut file) => file
                .write_all(text.as_bytes())
                .map_err(|error| error.to_string()),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    };
    create().map_err(|error| format!("create config {}: {error}", path.display()))
}

/// Tunable BPANN parameters persisted under `[bpann]` in the config file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[deser(default, deny_unknown_fields)]
pub struct BpannConfig {
    pub index_fragment: usize,
    pub index_max: usize,
    pub search_fragment: usize,
    pub fragment_rows: usize,
    pub search_limit: usize,
    /// When set, used as the k-means build seed; otherwise the batch start row
    /// is used.
    pub build_seed: Option<u64>,
    /// Rows of pending observations before an index flush is scheduled.
    pub soft_threshold: usize,
    /// Hard pending cap (soft-sync on caller). `None` means the key was absent
    /// in TOML; resolved to `max(PENDING_HARD, soft)` on load.
    #[deser(default, skip_serializing_if = Option::is_none)]
    pub hard_threshold: Option<usize>,
    /// Batch size at or below which builds use a single row-ID leaf (no k-means
    /// tree).
    pub structured_limit: usize,
    /// Beam width used during approximate tree traversal.
    pub search_width: usize,
    /// Max indexed rows using exhaustive leaf search; build stores no skip
    /// edges at or below.
    pub exhaustive_limit: usize,
    /// Max indexed rows using skip-refinement search; build stores skip edges
    /// in the middle band.
    pub skip_limit: usize,
}

impl Default for BpannConfig {
    /// Mirror the compiled-in BPANN defaults so the values live in exactly one
    /// place.
    fn default() -> Self {
        crate::baux::neighbor_index::BpannTuning::default().into()
    }
}

impl From<crate::baux::neighbor_index::BpannTuning> for BpannConfig {
    fn from(t: crate::baux::neighbor_index::BpannTuning) -> Self {
        Self {
            index_fragment: t.index_fragment,
            index_max: t.index_max,
            search_fragment: t.search_fragment,
            fragment_rows: t.fragment_rows,
            search_limit: t.search_limit,
            build_seed: t.build_seed,
            soft_threshold: t.soft_threshold,
            hard_threshold: Some(t.hard_threshold),
            structured_limit: t.structured_limit,
            search_width: t.search_width,
            exhaustive_limit: t.exhaustive_limit,
            skip_limit: t.skip_limit,
        }
    }
}

impl BpannConfig {
    /// Load and validate BPANN configuration from the given file path.
    ///
    /// If the file is missing, it is created with defaults.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        ensure_config(path)?;
        let text = fs::read_to_string(path)
            .map_err(|error| format!("read config {}: {error}", path.display()))?;
        let file: ConfigFile = crate::baux::artifact::toml::from_str(&text)
            .map_err(|error| format!("parse config {}: {error}", path.display()))?;
        file.bpann
            .validate()
            .map_err(|error| format!("invalid config {}: {error}", path.display()))?;
        Ok(file.bpann)
    }

    /// Parse and validate BPANN configuration from a TOML string.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let bpann = if let Ok(file) = crate::baux::artifact::toml::from_str::<ConfigFile>(text) {
            file.bpann
        } else {
            crate::baux::artifact::toml::from_str::<BpannConfig>(text)
                .map_err(|error| error.to_string())?
        };
        bpann.validate()?;
        Ok(bpann)
    }

    /// Validate all tunable fields. Returns an error describing the first
    /// violation.
    pub fn validate(&self) -> Result<(), String> {
        self.to_tuning().validate()
    }

    /// Resolve the hard pending cap: absent key → `max(DEFAULT_HARD, soft)`.
    pub fn resolved_threshold(&self) -> usize {
        self.hard_threshold.unwrap_or_else(|| {
            std::cmp::max(
                crate::baux::neighbor_index::PENDING_HARD,
                self.soft_threshold,
            )
        })
    }

    /// Convert this configuration snapshot to
    /// [`crate::baux::neighbor_index::BpannTuning`].
    pub fn to_tuning(&self) -> crate::baux::neighbor_index::BpannTuning {
        crate::baux::neighbor_index::BpannTuning {
            index_fragment: self.index_fragment,
            index_max: self.index_max,
            search_fragment: self.search_fragment,
            fragment_rows: self.fragment_rows,
            search_limit: self.search_limit,
            build_seed: self.build_seed,
            soft_threshold: self.soft_threshold,
            hard_threshold: self.resolved_threshold(),
            structured_limit: self.structured_limit,
            search_width: self.search_width,
            exhaustive_limit: self.exhaustive_limit,
            skip_limit: self.skip_limit,
        }
    }
}

/// Convert a [`BpannConfig`] snapshot to
/// [`crate::baux::neighbor_index::BpannTuning`].
pub fn tuning_for(config: &BpannConfig) -> crate::baux::neighbor_index::BpannTuning {
    config.to_tuning()
}

/// Root document for `~/.baux/config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[deser(default, deny_unknown_fields)]
pub struct ConfigFile {
    pub bpann: BpannConfig,
}

/// File-backed configuration object.
///
/// Each parameter accessor re-reads `~/.baux/config.toml` (or the configured
/// path). If the file is missing, it is created with defaults. Invalid files
/// return an error with the path; only missing files receive defaults.
#[derive(Debug, Clone)]
pub struct Config {
    path: PathBuf,
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

impl Config {
    /// Config for the default path (`~/.baux/config.toml`).
    pub fn new() -> Self {
        Self {
            path: config_path(),
        }
    }

    /// Config for an explicit path.
    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Ensure the config file exists, then load and validate it.
    ///
    /// Report unreadable files, malformed TOML, and invalid parameter values.
    pub fn load(&self) -> Result<ConfigFile, String> {
        ensure_config(&self.path)?;
        let text = fs::read_to_string(&self.path)
            .map_err(|error| format!("read config {}: {error}", self.path.display()))?;
        let file: ConfigFile = crate::baux::artifact::toml::from_str(&text)
            .map_err(|error| format!("parse config {}: {error}", self.path.display()))?;
        file.bpann
            .validate()
            .map_err(|error| format!("invalid config {}: {error}", self.path.display()))?;
        Ok(file)
    }

    /// Write `file` to this config path, creating parent directories as needed.
    ///
    /// Rejects invalid BPANN parameter values.
    pub fn save(&self, file: &ConfigFile) -> Result<(), String> {
        file.bpann.validate()?;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = crate::baux::artifact::toml::pretty_string(file).map_err(|e| e.to_string())?;
        fs::write(&self.path, text).map_err(|e| e.to_string())
    }
}

pub type IndexConfig = BpannConfig;
pub type TreeConfig = BpannConfig;

/// Load BPANN configuration from the given path, or from the default config
/// path (`~/.baux/config.toml`) if `path` is `None`.
pub fn load_config(path: Option<&Path>) -> Result<BpannConfig, String> {
    match path {
        Some(p) => BpannConfig::from_path(p),
        None => BpannConfig::from_path(&config_path()),
    }
}

/// Read BPANN configuration from the default config path
/// (`~/.baux/config.toml`).
pub fn bpann_config() -> Result<BpannConfig, String> {
    load_config(None)
}

/// Alias for [`bpann_config`].
pub fn index_config() -> Result<BpannConfig, String> {
    bpann_config()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn creates_missing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        assert!(!path.exists());
        let cfg = Config::with_path(&path);
        let bpann = cfg.load().unwrap().bpann;
        assert_eq!(bpann.index_fragment, 10_000);
        assert_eq!(bpann.soft_threshold, 250);
        assert_eq!(bpann.resolved_threshold(), 3000);
        assert_eq!(bpann.structured_limit, 1024);
        assert_eq!(bpann.search_width, 1);
        assert_eq!(bpann.exhaustive_limit, 2500);
        assert_eq!(bpann.skip_limit, 150_000);
        assert!(path.exists());
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("index_fragment"));
        assert!(text.contains("soft_threshold"));
        assert!(text.contains("hard_threshold"));
        assert!(text.contains("structured_limit"));
        assert!(text.contains("search_width"));
        assert!(text.contains("exhaustive_limit"));
        assert!(text.contains("skip_limit"));
        assert!(text.contains("search_limit"));
        assert!(text.contains("10000"));
        assert!(text.contains("soft_threshold = 250"));
        assert!(text.contains("hard_threshold = 3000"));
        assert!(text.contains("exhaustive_limit = 2500"));
        assert!(text.contains("skip_limit = 150000"));
        assert!(text.contains("search_limit = 1"));
    }

    #[test]
    fn accessors_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.load().unwrap().bpann.search_limit, 1);
        let mut file = ConfigFile::default();
        file.bpann.search_limit = 7;
        file.bpann.search_width = 4;
        file.bpann.soft_threshold = 2_000;
        file.bpann.hard_threshold = Some(4_000);
        file.bpann.structured_limit = 2_048;
        file.bpann.exhaustive_limit = 5_000;
        file.bpann.skip_limit = 200_000;
        cfg.save(&file).unwrap();
        let bpann = cfg.load().unwrap().bpann;
        assert_eq!(bpann.search_limit, 7);
        assert_eq!(bpann.search_width, 4);
        assert_eq!(bpann.soft_threshold, 2_000);
        assert_eq!(bpann.resolved_threshold(), 4_000);
        assert_eq!(bpann.structured_limit, 2_048);
        assert_eq!(bpann.exhaustive_limit, 5_000);
        assert_eq!(bpann.skip_limit, 200_000);
    }

    #[test]
    fn missing_soft() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\nsoft_threshold = 2000\nsearch_width = 1\n").unwrap();
        let bpann = BpannConfig::from_path(&path).unwrap();
        assert_eq!(bpann.soft_threshold, 2_000);
        assert_eq!(bpann.resolved_threshold(), 3_000);
    }

    #[test]
    fn missing_soft2() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\nsoft_threshold = 5000\nsearch_width = 1\n").unwrap();
        let bpann = load_config(Some(&path)).unwrap();
        assert_eq!(bpann.soft_threshold, 5_000);
        assert_eq!(bpann.resolved_threshold(), 5_000);
    }

    #[test]
    fn missing_hard() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\nsoft_threshold = 250\nsearch_width = 1\n").unwrap();
        let bpann = BpannConfig::from_path(&path).unwrap();
        assert_eq!(bpann.soft_threshold, 250);
        assert_eq!(bpann.resolved_threshold(), 3000);
    }

    #[test]
    fn rejects_other() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\nsoft_threshold = 2000\nhard_threshold = 1000\nsearch_width = 1\n",
        )
        .unwrap();
        let error = BpannConfig::from_path(&path).unwrap_err();
        assert!(error.contains("hard_threshold"));
        assert!(error.contains(path.to_str().unwrap()));
    }

    #[test]
    fn save_soft() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.soft_threshold = 500;
        file.bpann.hard_threshold = Some(100);
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("hard_threshold"));
    }

    #[test]
    fn save_parameters() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.search_width = 0;
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("search_width"));

        let mut file = ConfigFile::default();
        file.bpann.exhaustive_limit = 0;
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("exhaustive_limit"));

        let mut file = ConfigFile::default();
        file.bpann.exhaustive_limit = 100;
        file.bpann.skip_limit = 50;
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("skip_limit"));
    }

    #[test]
    fn rejects_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\nindex_fragment = 0\nsearch_width = 1\n").unwrap();
        let error = BpannConfig::from_path(&path).unwrap_err();
        assert!(error.contains("index_fragment"));
        assert!(error.contains(path.to_str().unwrap()));
        assert!(fs::read_to_string(&path).unwrap().contains("= 0"));
    }

    #[test]
    fn explicit_load() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.path(), path.as_path());
        let config = BpannConfig::from_path(&path).unwrap();
        assert_eq!(config.index_max, 32);
        let loaded = load_config(Some(&path)).unwrap();
        assert_eq!(loaded.index_max, 32);
    }

    #[test]
    fn bpann_config2() {
        assert!(BpannConfig::default().validate().is_ok());
    }

    #[test]
    fn baux_home() {
        let expected = home_dir().join(".baux").join("config.toml");
        assert_eq!(config_path(), expected);
        assert!(config_path().ends_with("config.toml"));
    }

    #[test]
    fn load_path() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        let config1 = BpannConfig::from_path(&path).unwrap();
        let config2 = load_config(Some(&path)).unwrap();
        assert_eq!(config1, config2);
    }

    #[test]
    fn parse_toml() {
        let toml_str = "[bpann]\nsoft_threshold = 400\nhard_threshold = 4000\nsearch_width = 2\n";
        let config = BpannConfig::from_toml(toml_str).unwrap();
        assert_eq!(config.soft_threshold, 400);
        assert_eq!(config.resolved_threshold(), 4000);
        assert_eq!(config.search_width, 2);
    }

    #[test]
    fn accessors_seed() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let bpann = cfg.load().unwrap().bpann;
        assert_eq!(bpann.search_fragment, 80_000);
        assert_eq!(bpann.fragment_rows, 15_000);
        assert_eq!(bpann.build_seed, None);

        let mut file = ConfigFile::default();
        file.bpann.search_fragment = 50_000;
        file.bpann.fragment_rows = 9_000;
        file.bpann.build_seed = Some(42);
        cfg.save(&file).unwrap();

        let bpann = BpannConfig::from_path(&path).unwrap();
        assert_eq!(bpann.search_fragment, 50_000);
        assert_eq!(bpann.fragment_rows, 9_000);
        assert_eq!(bpann.build_seed, Some(42));
    }

    #[test]
    fn tuning_for() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.exhaustive_limit = 7_000;
        file.bpann.skip_limit = 90_000;
        cfg.save(&file).unwrap();

        let config = load_config(Some(&path)).unwrap();
        let t = super::tuning_for(&config);
        assert_eq!(t.exhaustive_limit, 7_000);
        assert_eq!(t.skip_limit, 90_000);
        assert!(!t.rows_edges(5_000));
        assert!(t.rows_edges(8_000));
        assert!(!t.rows_edges(100_000));
    }
}
