enum Void {}
#[allow(dead_code)]
enum E {
    A(bool),
    B(Void),
    C,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x <= 2);
    let mut e = E::A(false);
    if let E::A(b) = &mut e {
        unsafe { *(b as *mut bool as *mut u8) = x };
    }
    match e {
        E::A(b) => assert!(b as u8 == x),
        E::B(_) => assert!(false),
        E::C => assert!(x == 2),
    }
    let _ = E::C;
}
