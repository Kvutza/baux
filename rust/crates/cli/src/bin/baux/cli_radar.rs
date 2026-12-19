pub use tooling::radar::RadarAction;

pub fn run(root: &std::path::Path, action: RadarAction) -> Result<(), String> {
    tooling::radar::run(root, action, crate::performance::run)
}
