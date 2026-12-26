enum Void {}
#[allow(dead_code)]
enum E {
    A(u32, char),
    B(u8, Void),
    C,
}

fn main() {
    let x = esbmc::any_u32();
    let mut e = E::A(x, 'x');
    if let E::A(n, c) = &mut e {
        assert!(*n == x);
        unsafe { *(c as *mut char as *mut u32) = 0x11_0001 };
    }
    assert!(matches!(e, E::C));
    let _ = E::C;
}
