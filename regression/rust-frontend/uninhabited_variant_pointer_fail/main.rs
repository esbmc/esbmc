enum Void {}
#[allow(dead_code)]
enum E<'a> {
    A(&'a u8),
    B(Void),
    C,
}

fn main() {
    let x = esbmc::any_bool();
    let mut e = E::A(&7);
    if let (E::A(r), true) = (&mut e, x) {
        unsafe { *(r as *mut &u8 as *mut *const u8) = std::ptr::null() };
    }
    assert!(!matches!(e, E::C));
    let _ = E::C;
}
