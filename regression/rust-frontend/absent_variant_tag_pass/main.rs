// The tag value the absent variant would have is a value of the payload.
enum Void {}
#[allow(dead_code)]
enum E {
    A(char),
    B(Void),
    C,
    D,
}

fn main() {
    let c = esbmc::any_char();
    let mut e = E::A(c);
    assert!(matches!(e, E::A(d) if d == c));
    if let E::A(c) = &mut e {
        let p = c as *mut char as *mut u32;
        unsafe { *p = 0x11_0001 };
    }
    assert!(!matches!(e, E::A(_)));
    let _ = (E::C, E::D);
}
