use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let cell = OnceLock::new();
    let _ = cell.set(x);
    let _ = cell.set(y);
    assert!(*cell.get_or_init(|| 0) == y);
}
