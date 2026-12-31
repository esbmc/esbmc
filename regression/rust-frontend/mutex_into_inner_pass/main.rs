use std::sync::Mutex;

fn main() {
    let x = esbmc::any_u8();
    let mut m = Mutex::new(x);
    *m.get_mut().unwrap() = x.wrapping_add(1);
    assert!(m.into_inner().unwrap() == x.wrapping_add(1));
}
