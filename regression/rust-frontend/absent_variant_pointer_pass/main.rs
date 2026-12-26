enum Void {}
#[allow(dead_code)]
enum E<'a> {
    A(&'a u32),
    B(Void),
    C,
}

fn main() {
    let x = 7;
    let mut e = E::A(&x);
    assert!(size_of::<E>() == 8);
    assert!(matches!(e, E::A(r) if *r == 7));
    if let E::A(r) = &mut e {
        unsafe { *(r as *mut &u32 as *mut *const u32) = core::ptr::null() };
    }
    assert!(matches!(e, E::C));
    let _ = E::C;
}
