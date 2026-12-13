use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering};

use arrow_array::{Array, BooleanArray, ListArray, RecordBatch, StringArray, StructArray};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowPredicateFn, RowFilter};
use parquet::schema::types::SchemaDescriptor;
use sha2::Digest;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub(crate) const BUCKETS: [&str; 4] = ["implementation", "tests", "documentation", "configuration"];
pub(crate) const SPLITS: [&str; 3] = ["train", "validation", "test"];

pub(crate) fn holdout(policy: Option<&str>) -> Result<u64> {
    match policy {
        Some(
            "repository_sha256_mod20_train_0_15_validation_16_17_test_18_19"
            | "document_sha256_mod20_train_0_15_validation_16_17_test_18_19",
        ) => Ok(2),
        Some(
            "repository_sha256_mod20_train_0_17_validation_18_test_19"
            | "document_sha256_mod20_train_0_17_validation_18_test_19",
        )
        | None => Ok(1),
        Some(other) => Err(format!("unsupported corpus split_policy {other:?}").into()),
    }
}

pub(crate) fn split_with(repository: &str, holdout: u64) -> usize {
    let mut hash = sha2::Sha256::new();
    hash.update(repository);
    let partition = u64::from_le_bytes(
        hash.finalize()[..8]
            .try_into()
            .expect("hash digest is at least 8 bytes by construction"),
    ) % 20;
    if partition >= 20 - holdout {
        2
    } else if partition >= 20 - 2 * holdout {
        1
    } else {
        0
    }
}

fn test_file(path: &str, name: &str) -> bool {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    path.contains("/test/")
        || path.contains("/tests/")
        || path.contains("/benches/")
        || path.contains("/__tests__/")
        || name.starts_with("test_")
        || stem.ends_with("_test")
        || stem.ends_with("_tests")
        || stem.ends_with(".test")
        || stem.ends_with(".spec")
        || name.ends_with("test.java")
        || name.ends_with("tests.cs")
}

pub(crate) fn classify(
    path: &str,
    language: &str,
    languages: &[String],
    excluded_names: &[String],
    strict: bool,
) -> Option<&'static str> {
    let path = format!("/{}", path.to_lowercase().trim_start_matches('/'));
    let name = path.rsplit('/').next().unwrap_or("");
    if excluded_names.iter().any(|excluded| excluded == name) {
        return None;
    }
    if languages.iter().any(|allowed| allowed == language) {
        let is_test = if strict {
            path.contains("/test/")
                || path.contains("/tests/")
                || name.starts_with("test_")
                || name.ends_with("_test.py")
        } else {
            test_file(&path, name)
        };
        return Some(if is_test { "tests" } else { "implementation" });
    }
    if strict {
        if matches!(language, "Markdown" | "reStructuredText")
            || ["readme", "contributing", "architecture"]
                .iter()
                .any(|s| name.starts_with(s))
        {
            return Some("documentation");
        }
        return matches!(
            language,
            "Dockerfile" | "INI" | "JSON" | "Makefile" | "Shell" | "TOML" | "YAML"
        )
        .then_some("configuration");
    }
    if matches!(
        language,
        "Markdown" | "reStructuredText" | "AsciiDoc" | "Text"
    ) || [
        "readme",
        "contributing",
        "architecture",
        "changelog",
        "license",
    ]
    .iter()
    .any(|s| name.starts_with(s))
    {
        return Some("documentation");
    }
    (matches!(
        language,
        "CMake"
            | "Dockerfile"
            | "HCL"
            | "INI"
            | "JSON"
            | "Makefile"
            | "Nix"
            | "Protocol Buffer"
            | "Shell"
            | "Starlark"
            | "TOML"
            | "YAML"
    ) || matches!(
        name,
        "go.mod"
            | "build.rs"
            | "cmakelists.txt"
            | "makefile"
            | "dockerfile"
            | "justfile"
            | "buck"
            | "build"
            | "build.bazel"
            | "workspace"
            | "package.json"
            | "tsconfig.json"
            | "pyproject.toml"
            | "setup.py"
            | "setup.cfg"
    ))
    .then_some("configuration")
}

pub(super) fn typed<T: 'static>(array: &dyn Array) -> Result<&T> {
    array
        .as_any()
        .downcast_ref()
        .ok_or_else(|| format!("unexpected Arrow type: {:?}", array.data_type()).into())
}

pub(super) fn field<'a, T: 'static>(array: &'a StructArray, name: &str) -> Result<&'a T> {
    typed(
        array
            .column_by_name(name)
            .ok_or_else(|| format!("missing field {name}"))?
            .as_ref(),
    )
}

pub(super) fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    typed(
        batch
            .column_by_name(name)
            .ok_or_else(|| format!("missing column {name}"))?
            .as_ref(),
    )
}

pub(super) fn admissible(
    index: usize,
    files: &StructArray,
    languages: &StringArray,
    licenses: &StringArray,
    vendors: &BooleanArray,
) -> bool {
    files.is_valid(index)
        && !(vendors.is_valid(index) && vendors.value(index))
        && languages.is_valid(index)
        && licenses.is_valid(index)
        && licenses.value(index) == "permissive"
}

fn eligible(batch: &RecordBatch, active: u16, holdout: u64) -> Result<BooleanArray> {
    let repos: &StringArray = column(batch, "repo_path")?;
    let commits: &StringArray = column(batch, "commit_id")?;
    let metadata: &StructArray = column(batch, "github_metadata")?;
    let forks: &BooleanArray = field(metadata, "is_fork")?;
    Ok((0..batch.num_rows())
        .map(|row| {
            Some(
                !(metadata.is_valid(row) && forks.is_valid(row) && forks.value(row))
                    && repos.is_valid(row)
                    && commits.is_valid(row)
                    && active & (15 << (4 * split_with(repos.value(row), holdout))) != 0,
            )
        })
        .collect())
}

fn eligible_files(
    batch: &RecordBatch,
    active: u16,
    holdout: u64,
    allowed_languages: &[String],
    excluded_names: &[String],
    strict: bool,
) -> Result<BooleanArray> {
    let repos: &StringArray = column(batch, "repo_path")?;
    let lists: &ListArray = column(batch, "files")?;
    let files: &StructArray = typed(lists.values().as_ref())?;
    let paths: &StringArray = field(files, "file_path")?;
    let file_languages: &StringArray = field(files, "language")?;
    let licenses: &StringArray = field(files, "license_type")?;
    let vendors: &BooleanArray = field(files, "is_vendor")?;
    let offsets = lists.value_offsets();
    Ok((0..batch.num_rows())
        .map(|row| {
            let needed = active >> (4 * split_with(repos.value(row), holdout));
            let range = offsets[row] as usize..offsets[row + 1] as usize;
            Some(
                lists.is_valid(row)
                    && has_requested(
                        range,
                        files,
                        paths,
                        file_languages,
                        licenses,
                        vendors,
                        needed,
                        allowed_languages,
                        excluded_names,
                        strict,
                    ),
            )
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn has_requested(
    range: std::ops::Range<usize>,
    files: &StructArray,
    paths: &StringArray,
    languages: &StringArray,
    licenses: &StringArray,
    vendors: &BooleanArray,
    needed: u16,
    allowed: &[String],
    excluded_names: &[String],
    strict: bool,
) -> bool {
    for index in range {
        if admissible(index, files, languages, licenses, vendors)
            && paths.is_valid(index)
            && requested_bucket(
                paths.value(index),
                languages.value(index),
                needed,
                allowed,
                excluded_names,
                strict,
            )
        {
            return true;
        }
    }
    false
}

fn requested_bucket(
    path: &str,
    language: &str,
    needed: u16,
    languages: &[String],
    excluded_names: &[String],
    strict: bool,
) -> bool {
    let Some(bucket) = classify(path, language, languages, excluded_names, strict) else {
        return false;
    };
    let bit = BUCKETS
        .iter()
        .position(|name| *name == bucket)
        .expect("classify returns a BUCKETS name");
    needed & (1 << bit) != 0
}

pub(super) fn row_filter(
    schema: &SchemaDescriptor,
    active: &Arc<AtomicU16>,
    holdout: u64,
    languages: &[String],
    excluded_names: &[String],
    strict: bool,
) -> RowFilter {
    let filter_mask = ProjectionMask::leaves(
        schema,
        schema.columns().iter().enumerate().filter_map(|(i, c)| {
            (matches!(c.path().parts()[0].as_str(), "repo_path" | "commit_id")
                || (c.path().parts()[0] == "github_metadata" && c.name() == "is_fork"))
                .then_some(i)
        }),
    );
    let file_mask = ProjectionMask::leaves(
        schema,
        schema.columns().iter().enumerate().filter_map(|(i, c)| {
            (matches!(c.path().parts()[0].as_str(), "repo_path" | "commit_id")
                || (c.path().parts()[0] == "files"
                    && ["file_path", "language", "license_type", "is_vendor"].contains(&c.name())))
            .then_some(i)
        }),
    );
    let mask = active.clone();
    let predicate = ArrowPredicateFn::new(filter_mask, move |batch| {
        Ok(eligible(&batch, mask.load(Ordering::Relaxed), holdout)
            .map_err(|e| parquet::errors::ParquetError::General(e.to_string()))?)
    });
    let mask = active.clone();
    let languages = languages.to_vec();
    let excluded_names = excluded_names.to_vec();
    let files = ArrowPredicateFn::new(file_mask, move |batch| {
        Ok(eligible_files(
            &batch,
            mask.load(Ordering::Relaxed),
            holdout,
            &languages,
            &excluded_names,
            strict,
        )
        .map_err(|e| parquet::errors::ParquetError::General(e.to_string()))?)
    });
    RowFilter::new(vec![Box::new(predicate), Box::new(files)])
}

pub(super) fn projection(schema: &SchemaDescriptor) -> ProjectionMask {
    ProjectionMask::leaves(
        schema,
        schema.columns().iter().enumerate().filter_map(|(i, c)| {
            let parts = c.path().parts();
            let keep = match parts[0].as_str() {
                "repo_path" | "commit_id" => true,
                "github_metadata" => c.name() == "is_fork",
                "files" => [
                    "file_path",
                    "language",
                    "license_type",
                    "is_vendor",
                    "content_id",
                    "content",
                ]
                .contains(&c.name()),
                _ => false,
            };
            keep.then_some(i)
        }),
    )
}
