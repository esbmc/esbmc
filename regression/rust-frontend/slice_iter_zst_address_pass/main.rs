#[repr(align(8))]
struct Z;

fn main() {
    let a = [Z, Z];
    let mut it = a.iter();
    let p: *const Z = it.next().unwrap();
    let q: *const Z = it.next().unwrap();
    assert!(p as usize % 8 == 0);
    assert!(p as usize == q as usize && p as usize != 0);
}
