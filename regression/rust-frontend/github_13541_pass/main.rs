enum Void {}
#[allow(dead_code)]
enum E {
    A(char),
    B(Void),
    C,
}

fn main() {
    let mut e = E::A('a');
    if let E::A(c) = &mut e {
        unsafe { *(c as *mut char as *mut u32) = 0xffff_ffff };
    }
    assert!(matches!(e, E::C));
    assert!(size_of::<E>() == 4);
    let bits = unsafe { *(&raw const e as *const u32) };
    assert!(bits == 0xffff_ffff);
}
