use core::fmt::Debug;

fn main() {
    let x = esbmc::any_u8();
    let d: &dyn Debug = &x;
    let _ = d;
    assert!(x == x);
}
