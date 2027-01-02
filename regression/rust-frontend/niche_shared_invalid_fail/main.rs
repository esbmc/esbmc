// 0x110002 is no char and no tag of another variant.
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let mut e = E::A(1, 'x');
    if let E::A(_, c) = &mut e {
        unsafe { *(c as *mut char as *mut u32) = 0x11_0002 };
    }
    assert!(matches!(e, E::A(..)));
    let _ = (E::B(0), E::C);
}
