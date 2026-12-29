use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let mut a = Arc::new(x);
    *Arc::get_mut(&mut a).unwrap() = x.wrapping_add(1);
    assert!(*a == x.wrapping_add(1));
    let b = Arc::clone(&a);
    assert!(Arc::get_mut(&mut a).is_none());
    drop(b);
    assert!(Arc::get_mut(&mut a).is_none());
    assert!(Arc::into_inner(a) == Some(x.wrapping_add(1)));
}
