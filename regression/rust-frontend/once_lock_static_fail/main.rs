use std::sync::OnceLock;

static CONFIG: OnceLock<(u8, u32)> = OnceLock::new();

fn config(seed: u8) -> &'static (u8, u32) {
    CONFIG.get_or_init(|| (seed, u32::from(seed) * 3))
}

fn main() {
    let x = esbmc::any_u8();
    assert!(*config(x) == (x, u32::from(x) * 3));
    assert!(config(1).0 == 1);
}
