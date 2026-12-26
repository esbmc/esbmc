// The tag is the char's niche, although another variant also holds data.
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let mut e = E::A(esbmc::any_u32(), 'x');
    if let E::A(_, c) = &mut e {
        // The bits rustc gives the tag of C.
        unsafe { *(c as *mut char as *mut u32) = 0x11_0001 };
    }
    assert!(!matches!(e, E::C));
    let _ = E::B(0);
}
