enum Void {}
#[allow(dead_code)]
enum E<'a> {
    A(&'a u8),
    C,
    B(Void),
}

fn main() {
    let x = esbmc::any_bool();
    let mut e = E::A(&7);
    if let (E::A(r), true) = (&mut e, x) {
        unsafe { *(r as *mut &u8 as *mut *const u8) = std::ptr::null() };
    }
    match e {
        E::A(r) => assert!(!x && *r == 7),
        E::B(_) => assert!(false),
        E::C => assert!(x),
    }
    let _ = E::C;
}
