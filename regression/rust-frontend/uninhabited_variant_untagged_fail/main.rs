enum Void {}
#[allow(dead_code)]
enum E { A(char, Void), C, D }
fn main() {
    let mut e = E::C;
    unsafe { *(&raw mut e as *mut u32) = 0x61 };
    let is_c = matches!(e, E::C);
    assert!(is_c || !is_c);
    assert!(size_of::<E>() == 4);
    let _ = E::D;
}
