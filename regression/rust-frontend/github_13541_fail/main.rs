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
    assert!(!matches!(e, E::C));
    let _ = E::C;
}
