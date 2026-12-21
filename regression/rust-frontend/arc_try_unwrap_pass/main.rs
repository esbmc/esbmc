use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    assert!(Arc::try_unwrap(a).unwrap() == x);
    let mut b = Arc::new(x);
    let c = Arc::clone(&b);
    assert!(Arc::get_mut(&mut b).is_none());
    drop(c);
    *Arc::get_mut(&mut b).unwrap() = 9;
    assert!(*b == 9);
}
