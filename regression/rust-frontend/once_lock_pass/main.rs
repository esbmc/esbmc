use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let cell = OnceLock::new();
    assert!(cell.get().is_none());
    assert!(cell.set(x) == Ok(()));
    assert!(cell.set(y) == Err(y));
    assert!(*cell.get_or_init(|| y) == x);
    assert!(cell.get() == Some(&x));
}
