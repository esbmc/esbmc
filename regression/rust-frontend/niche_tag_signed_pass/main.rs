use std::cmp::Ordering;

fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x >= -2 && x <= 1);
    let mut o = Some(Ordering::Less);
    unsafe { *(&raw mut o as *mut i8) = x };
    let none = matches!(o, None);
    assert!(none == (x == -2));
}
