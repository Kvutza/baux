//! Step-folder checkpoint manager shared by the training runner and the
//! Python frontend.
//!
//! Layout: `<root>/<step>/manifest.json` plus one `<component>.safetensors`
//! per component. Step writes are atomic (temp folder renamed into place),
//! manifests carry the full tensor inventory per component, and the policy
//! helpers cover latest-step lookup, keep-newest-N retention, and rollback
//! by deleting every step after a target. Component payloads are opaque
//! blobs; inventory validation against a live arena stays with callers.

use deser::Serialize;
use std::path::Path;

/// One named component of a composite checkpoint step.
pub struct Component {
    pub name: String,
    pub blob: Vec<u8>,
    pub tensors: Vec<(String, Vec<usize>)>,
}

/// A path is a manager root when it is not a `.safetensors` file path
/// (and carries no `{round}` placeholder).
pub fn is_root(path: &Path) -> bool {
    !path.to_string_lossy().contains("{round}")
        && path.extension().and_then(|e| e.to_str()) != Some("safetensors")
}

/// Sorted step numbers with a complete checkpoint under `root`.
pub fn steps(root: &Path) -> Result<Vec<u32>, String> {
    let mut found = Vec::new();
    if root.is_dir() {
        let entries =
            std::fs::read_dir(root).map_err(|e| format!("read {}: {e}", root.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("read {}: {e}", root.display()))?;
            if entry.path().join("manifest.json").is_file()
                && let Ok(step) = entry.file_name().to_string_lossy().parse::<u32>()
            {
                found.push(step);
            }
        }
    }
    found.sort_unstable();
    Ok(found)
}

/// Newest checkpointed step under `root`, if any.
pub fn latest(root: &Path) -> Result<Option<u32>, String> {
    Ok(steps(root)?.pop())
}

/// Delete the oldest step folders until at most `keep` remain.
pub fn prune(root: &Path, keep: u32) -> Result<(), String> {
    if keep == 0 {
        return Ok(());
    }
    let mut found = steps(root)?;
    while found.len() as u32 > keep {
        let old = found.remove(0);
        std::fs::remove_dir_all(root.join(old.to_string()))
            .map_err(|e| format!("prune {}: {e}", root.display()))?;
    }
    Ok(())
}

/// Delete every step after `step`; return the removed step numbers.
pub fn rollback(root: &Path, step: u32) -> Result<Vec<u32>, String> {
    let mut removed = Vec::new();
    for old in steps(root)?.into_iter().filter(|s| *s > step) {
        std::fs::remove_dir_all(root.join(old.to_string()))
            .map_err(|e| format!("rollback {}: {e}", root.display()))?;
        removed.push(old);
    }
    Ok(removed)
}

/// Atomically write one checkpoint step with all components and a manifest.
pub fn save_step(
    root: &Path,
    step: u32,
    components: &[Component],
    keep: u32,
) -> Result<(), String> {
    for comp in components {
        if comp.name.is_empty()
            || !comp
                .name
                .chars()
                .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!("invalid checkpoint component name {:?}", comp.name));
        }
    }
    std::fs::create_dir_all(root).map_err(|e| format!("mkdir {}: {e}", root.display()))?;
    let tmp = root.join(format!(".tmp-{step}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("mkdir {}: {e}", tmp.display()))?;
    #[derive(Serialize)]
    struct TensorMeta<'a> {
        name: &'a str,
        dtype: &'static str,
        shape: &'a [usize],
    }

    #[derive(Serialize)]
    struct ComponentMeta<'a> {
        name: &'a str,
        file: String,
        format: &'static str,
        tensors: Vec<TensorMeta<'a>>,
    }

    #[derive(Serialize)]
    struct Manifest<'a> {
        format: &'static str,
        step: u32,
        components: Vec<ComponentMeta<'a>>,
    }

    let mut metas = Vec::with_capacity(components.len());
    for comp in components {
        let fname = format!("{}.safetensors", comp.name);
        std::fs::write(tmp.join(&fname), &comp.blob)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        metas.push(ComponentMeta {
            name: &comp.name,
            file: fname,
            format: "baux.ir-arena.v3",
            tensors: comp
                .tensors
                .iter()
                .map(|(tname, shape)| TensorMeta {
                    name: tname,
                    dtype: "F32",
                    shape,
                })
                .collect(),
        });
    }
    let manifest = Manifest {
        format: "baux.checkpoint.v1",
        step,
        components: metas,
    };
    let manifest_bytes =
        crate::baux::artifact::json::to_vec(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(tmp.join("manifest.json"), manifest_bytes)
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    let dst = root.join(step.to_string());
    let _ = std::fs::remove_dir_all(&dst);
    std::fs::rename(&tmp, &dst).map_err(|e| format!("rename {}: {e}", dst.display()))?;
    prune(root, keep)
}

/// Read one named component blob of a checkpoint step.
pub fn load_component(root: &Path, step: u32, name: &str) -> Result<Vec<u8>, String> {
    let file = root
        .join(step.to_string())
        .join(format!("{name}.safetensors"));
    std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temproot(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("baux-ckpt-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn component(name: &str, byte: u8) -> Component {
        Component {
            name: String::from(name),
            blob: vec![byte; 16],
            tensors: vec![(String::from("w"), vec![2, 3])],
        }
    }

    #[test]
    fn saves_steps() {
        let root = temproot("steps");
        save_step(&root, 1, &[component("arena", 1)], 0).unwrap();
        save_step(&root, 2, &[component("arena", 2), component("text", 3)], 0).unwrap();
        assert_eq!(steps(&root).unwrap(), vec![1, 2]);
        assert_eq!(latest(&root).unwrap(), Some(2));
        assert_eq!(load_component(&root, 2, "text").unwrap(), vec![3; 16]);
        assert!(root.join("2/manifest.json").is_file());
        #[derive(deser::Deserialize)]
        struct TensorMeta {
            name: String,
            dtype: String,
            shape: Vec<usize>,
        }
        #[derive(deser::Deserialize)]
        struct ComponentMeta {
            name: String,
            file: String,
            tensors: Vec<TensorMeta>,
        }
        #[derive(deser::Deserialize)]
        struct Manifest {
            step: u32,
            components: Vec<ComponentMeta>,
        }
        let raw = std::fs::read(root.join("2/manifest.json")).unwrap();
        let man: Manifest = crate::baux::artifact::json::from_slice(&raw).unwrap();
        assert_eq!(man.step, 2);
        assert_eq!(man.components.len(), 2);
        assert_eq!(man.components[1].file, "text.safetensors");
        assert_eq!(man.components[1].tensors[0].name, "w");
        assert_eq!(man.components[1].tensors[0].shape, vec![2, 3]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rollback_later() {
        let root = temproot("rollback");
        for s in [1u32, 2, 3] {
            save_step(&root, s, &[component("arena", 1)], 0).unwrap();
        }
        assert_eq!(rollback(&root, 1).unwrap(), vec![2, 3]);
        assert_eq!(steps(&root).unwrap(), vec![1]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn keep_prunes() {
        let root = temproot("keep");
        for s in [1u32, 2, 3] {
            save_step(&root, s, &[component("arena", 1)], 2).unwrap();
        }
        assert_eq!(steps(&root).unwrap(), vec![2, 3]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_component() {
        let root = temproot("missing");
        save_step(&root, 1, &[component("arena", 1)], 0).unwrap();
        assert!(load_component(&root, 1, "nope").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
