use std::sync::RwLock;

fn main() {
    let x = esbmc::any_u8();
    let mut l = RwLock::new(x);
    *l.get_mut().unwrap() = x.wrapping_mul(3);
    assert!(l.into_inner().unwrap() == x.wrapping_mul(3));
}
