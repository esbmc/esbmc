enum Void {}
#[allow(dead_code)]
enum E {
    A(char),
    B(Void),
    C,
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || x == 0xFFFF_FFFF);
    let mut e = E::A('a');
    if let E::A(c) = &mut e {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    match e {
        E::A(c) => assert!(c as u32 == x),
        E::B(_) => assert!(false),
        E::C => assert!(x == 0xFFFF_FFFF),
    }
    let _ = E::C;
}
