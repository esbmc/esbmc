use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_u8();
    let mut cell = OnceLock::from(x);
    if let Some(v) = cell.get_mut() {
        *v ^= 1;
    }
    let copy = cell.clone();
    assert!(copy == cell);
    assert!(cell.take() == Some(x ^ 1));
    assert!(cell.get().is_none() && copy != cell);
    assert!(cell.into_inner().is_none());
    assert!(copy.into_inner() == Some(x ^ 1));
}
