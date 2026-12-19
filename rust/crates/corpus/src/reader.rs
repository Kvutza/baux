mod filter;

use std::collections::{BTreeMap, HashSet};

use arrow_array::{Array, BooleanArray, ListArray, RecordBatch, StringArray, StructArray};
use deser::{Deserialize, Serialize};
use futures::{StreamExt, TryStreamExt};
use opendal::{Operator, layers};
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet_opendal::AsyncReader;

pub(crate) use filter::{BUCKETS, Result, SPLITS, classify, holdout, split_with};
use filter::{admissible, column, field, projection, row_filter, typed};

pub(crate) type Counts = BTreeMap<String, BTreeMap<String, usize>>;
pub(crate) const MINFILE: usize = 64;

#[derive(Deserialize)]
pub(crate) struct Job {
    pub(crate) root: String,
    pub(crate) paths: Vec<String>,
    #[deser(default)]
    pub(crate) targets: Counts,
    #[deser(default)]
    pub(crate) target_characters: BTreeMap<String, usize>,
    #[deser(default)]
    pub(crate) languages: Vec<String>,
    #[deser(default)]
    pub(crate) excluded_names: Vec<String>,
    #[deser(default = one())]
    pub(crate) holdout_partitions: u64,
    pub(crate) max_file: usize,
    pub(crate) max_repository: usize,
}

#[derive(Serialize)]
pub(crate) struct Document {
    pub(crate) repository: String,
    pub(crate) commit: String,
    pub(crate) content_id: String,
    pub(crate) path: String,
    pub(crate) bucket: String,
    pub(crate) text: String,
}

#[derive(Serialize)]
pub(crate) struct Selection {
    pub(crate) documents: BTreeMap<String, BTreeMap<String, Vec<Document>>>,
    pub(crate) characters: Counts,
    pub(crate) total_characters: BTreeMap<String, usize>,
    #[deser(skip)]
    pub(crate) seen: HashSet<String>,
}

fn one() -> u64 {
    1
}

impl Selection {
    pub(crate) fn new(job: &Job) -> Self {
        let splits = if job.target_characters.is_empty() {
            job.targets.keys().cloned().collect::<Vec<_>>()
        } else {
            job.target_characters.keys().cloned().collect::<Vec<_>>()
        };
        Self {
            documents: splits
                .iter()
                .map(|s| {
                    (
                        s.clone(),
                        BUCKETS
                            .into_iter()
                            .map(|b| (b.into(), Vec::new()))
                            .collect(),
                    )
                })
                .collect(),
            characters: splits
                .iter()
                .map(|s| {
                    (
                        s.clone(),
                        BUCKETS.into_iter().map(|b| (b.into(), 0)).collect(),
                    )
                })
                .collect(),
            total_characters: splits.into_iter().map(|split| (split, 0)).collect(),
            seen: HashSet::new(),
        }
    }

    pub(crate) fn seed(&self, job: &Job) -> Self {
        let mut seeded = Self::new(job);
        seeded.characters = self.characters.clone();
        seeded.total_characters = self.total_characters.clone();
        seeded.seen = self.seen.clone();
        seeded
    }

    pub(crate) fn active(&self, job: &Job) -> u16 {
        let mut mask = 0;
        if !job.target_characters.is_empty() {
            for (index, split) in SPLITS.iter().enumerate() {
                if job.target_characters.get(*split).is_some_and(|target| {
                    self.total_characters.get(*split).copied().unwrap_or(0) < *target
                }) {
                    mask |= 15 << (4 * index);
                }
            }
            return mask;
        }
        for (index, split) in SPLITS.iter().enumerate() {
            let Some(buckets) = job.targets.get(*split) else {
                continue;
            };
            for (bucket, name) in BUCKETS.iter().enumerate() {
                if self.characters[*split][*name] < buckets[*name] {
                    mask |= 1 << (4 * index + bucket);
                }
            }
        }
        mask
    }

    fn merge(&mut self, shard: Selection, job: &Job) {
        for split in SPLITS {
            if !shard.documents.contains_key(split) || !self.documents.contains_key(split) {
                continue;
            }
            for bucket in BUCKETS {
                for document in shard.documents[split][bucket].iter() {
                    let characters = document.text.chars().count();
                    let full = if job.target_characters.is_empty() {
                        self.characters[split][bucket] >= job.targets[split][bucket]
                    } else {
                        self.total_characters[split] >= job.target_characters[split]
                    };
                    if full || !self.seen.insert(document.content_id.clone()) {
                        continue;
                    }
                    self.characters
                        .get_mut(split)
                        .expect("split initialized in Selection::new")
                        .entry(bucket.into())
                        .and_modify(|count| *count += characters);
                    *self
                        .total_characters
                        .get_mut(split)
                        .expect("split initialized in Selection::new") += characters;
                    self.documents
                        .get_mut(split)
                        .expect("bucket initialized for split")
                        .get_mut(bucket)
                        .expect("bucket initialized for split")
                        .push(Document {
                            repository: document.repository.clone(),
                            commit: document.commit.clone(),
                            content_id: document.content_id.clone(),
                            path: document.path.clone(),
                            bucket: document.bucket.clone(),
                            text: document.text.clone(),
                        });
                }
            }
        }
    }

    fn accept(&mut self, batch: &RecordBatch, job: &Job) -> Result<()> {
        let repos: &StringArray = column(batch, "repo_path")?;
        let commits: &StringArray = column(batch, "commit_id")?;
        let lists: &ListArray = column(batch, "files")?;
        let files: &StructArray = typed(lists.values().as_ref())?;
        let paths: &StringArray = field(files, "file_path")?;
        let languages: &StringArray = field(files, "language")?;
        let licenses: &StringArray = field(files, "license_type")?;
        let vendors: &BooleanArray = field(files, "is_vendor")?;
        let ids: &StringArray = field(files, "content_id")?;
        let texts: &StringArray = field(files, "content")?;
        for row in 0..batch.num_rows() {
            let repository = repos.value(row);
            let commit = commits.value(row);
            let index = split_with(repository, job.holdout_partitions);
            let split = SPLITS[index];
            if self.active(job) & (15 << (4 * index)) == 0 || lists.is_null(row) {
                continue;
            }
            let mut used = 0;
            let offsets = lists.value_offsets();
            for index in offsets[row] as usize..offsets[row + 1] as usize {
                if used >= job.max_repository {
                    break;
                }
                if !admissible(index, files, languages, licenses, vendors)
                    || paths.is_null(index)
                    || ids.is_null(index)
                    || texts.is_null(index)
                {
                    continue;
                }
                let Some(bucket) = classify(
                    paths.value(index),
                    languages.value(index),
                    &job.languages,
                    &job.excluded_names,
                    job.target_characters.is_empty(),
                ) else {
                    continue;
                };
                if (!job.target_characters.is_empty()
                    && self.total_characters[split] >= job.target_characters[split])
                    || (job.target_characters.is_empty()
                        && self.characters[split][bucket] >= job.targets[split][bucket])
                    || self.seen.contains(ids.value(index))
                {
                    continue;
                }
                let text = texts.value(index);
                // Match Python len(str), not UTF-8 byte length.
                let count = text.chars().count();
                if !(MINFILE..=job.max_file).contains(&count)
                    || count > job.max_repository - used
                    || text.contains('\0')
                {
                    continue;
                }
                self.seen.insert(ids.value(index).into());
                self.documents
                    .get_mut(split)
                    .expect("split initialized in Selection::new")
                    .get_mut(bucket)
                    .expect("bucket initialized for split")
                    .push(Document {
                        repository: repository.into(),
                        commit: commit.into(),
                        content_id: ids.value(index).into(),
                        path: paths.value(index).into(),
                        bucket: bucket.into(),
                        text: text.into(),
                    });
                *self
                    .characters
                    .get_mut(split)
                    .expect("bucket initialized for split")
                    .get_mut(bucket)
                    .expect("split initialized in Selection::new") += count;
                *self
                    .total_characters
                    .get_mut(split)
                    .expect("split initialized in Selection::new") += count;
                used += count;
            }
            if self.active(job) == 0 {
                break;
            }
        }
        Ok(())
    }

    fn report(&self, job: &Job, started: std::time::Instant) {
        let mut remaining = Vec::new();
        if job.target_characters.is_empty() {
            for (split, buckets) in &job.targets {
                for (bucket, target) in buckets {
                    let left = target.saturating_sub(self.characters[split][bucket]);
                    if left > 0 {
                        remaining.push(format!("{split}/{bucket}={left}"));
                    }
                }
            }
        } else {
            for (split, target) in &job.target_characters {
                let left = target.saturating_sub(self.total_characters[split]);
                if left > 0 {
                    remaining.push(format!("{split}={left}"));
                }
            }
        }
        eprintln!(
            "collect | kept {} documents | {:.1}s | characters remaining: {}",
            self.seen.len(),
            started.elapsed().as_secs_f64(),
            if remaining.is_empty() {
                "none".into()
            } else {
                remaining.join(", ")
            }
        );
    }
}

pub(super) async fn collect(job: Job) -> Result<Selection> {
    if (job.targets.is_empty() == job.target_characters.is_empty())
        || (!job.targets.is_empty()
            && job.targets.iter().any(|(s, b)| {
                !SPLITS.contains(&s.as_str())
                    || b.len() != BUCKETS.len()
                    || BUCKETS.iter().any(|name| !b.contains_key(*name))
            }))
        || (!job.target_characters.is_empty()
            && job
                .target_characters
                .iter()
                .any(|(split, target)| !SPLITS.contains(&split.as_str()) || *target == 0))
        || job.languages.is_empty()
    {
        return Err("invalid corpus language or split targets".into());
    }
    opendal::install_default();
    let operator = if job.root.starts_with("https://") || job.root.starts_with("http://") {
        Operator::via_iter("http", [("endpoint".into(), job.root.clone())])?
    } else {
        Operator::via_iter("fs", [("root".into(), job.root.clone())])?
    }
    .layer(layers::TimeoutLayer::new().with_timeout(std::time::Duration::from_secs(60)))
    .layer(layers::RetryLayer::new().with_max_times(3));
    let mut selected = Selection::new(&job);
    let started = std::time::Instant::now();
    loop {
        let before = selected.seen.len();
        let seed = selected.seed(&job);
        let global = std::sync::Arc::new(std::sync::atomic::AtomicU16::new(selected.active(&job)));
        {
            let reads = futures::stream::iter(job.paths.iter().enumerate())
                .map(|(index, path)| {
                    let operator = &operator;
                    let job = &job;
                    let seed = &seed;
                    let global = global.clone();
                    async move {
                        eprintln!(
                            "read | shard {}/{} | {}",
                            index + 1,
                            job.paths.len(),
                            path.rsplit('/').next().unwrap_or(path)
                        );
                        read_shard(operator, path, job, global, seed).await
                    }
                })
                .buffered(8);
            futures::pin_mut!(reads);
            while let Some(shard) = reads.next().await {
                selected.merge(shard?, &job);
                selected.report(&job, started);
                let mask = selected.active(&job);
                global.store(mask, std::sync::atomic::Ordering::Relaxed);
                if mask == 0 {
                    break;
                }
            }
        }
        if selected.active(&job) == 0 || selected.seen.len() == before {
            break;
        }
    }
    selected.report(&job, started);
    if selected.active(&job) != 0 {
        return Err("source exhausted before corpus quotas were met".into());
    }
    Ok(selected)
}

async fn read_shard(
    operator: &Operator,
    path: &str,
    job: &Job,
    global: std::sync::Arc<std::sync::atomic::AtomicU16>,
    base: &Selection,
) -> Result<Selection> {
    use std::sync::atomic::Ordering;
    let mut selected = base.seed(job);
    let init = selected.active(job) & global.load(Ordering::Relaxed);
    if init == 0 {
        return Ok(selected);
    }
    let active = std::sync::Arc::new(std::sync::atomic::AtomicU16::new(init));
    let length = operator.stat(path).await?.content_length();
    let reader = operator
        .reader_with(path)
        .gap(512 * 1024)
        .chunk(8 * 1024 * 1024)
        .concurrent(4)
        .await?;
    let builder = ParquetRecordBatchStreamBuilder::new(AsyncReader::new(reader, length)).await?;
    let schema = builder.parquet_schema();
    let proj = projection(schema);
    let filter = row_filter(
        schema,
        &active,
        job.holdout_partitions,
        &job.languages,
        &job.excluded_names,
        job.target_characters.is_empty(),
    );
    let mut stream = builder
        .with_batch_size(64)
        .with_projection(proj)
        .with_row_filter(filter)
        .build()?;
    while let Some(batch) = stream.try_next().await? {
        selected.accept(&batch, job)?;
        let next = selected.active(job) & global.load(Ordering::Relaxed);
        active.store(next, Ordering::Relaxed);
        if next == 0 {
            break;
        }
    }
    Ok(selected)
}
