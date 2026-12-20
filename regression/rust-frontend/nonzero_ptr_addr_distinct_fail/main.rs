use std::ptr::NonNull;

fn main() {
    let mut x = esbmc::any_u8();
    let mut y = esbmc::any_u8();
    let p = NonNull::new(&mut x as *mut u8).unwrap();
    let q = NonNull::new(&mut y as *mut u8).unwrap();
    assert!(p.addr() == q.addr());
}
