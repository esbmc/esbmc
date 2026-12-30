use std::sync::OnceLock;

fn main() {
    let cell = OnceLock::new();
    let x = esbmc::any_u8();
    assert!(cell.set(x).is_ok());
    assert!(*cell.wait() == x);
}
