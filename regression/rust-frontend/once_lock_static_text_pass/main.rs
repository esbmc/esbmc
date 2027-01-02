use std::sync::OnceLock;

static NAME: OnceLock<&'static str> = OnceLock::new();

fn main() {
    let short = esbmc::any_bool();
    let name = *NAME.get_or_init(|| if short { "a" } else { "long" });
    assert!(name.len() == if short { 1 } else { 4 });
    assert!(NAME.get().is_some());
}
