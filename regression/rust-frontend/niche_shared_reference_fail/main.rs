// A payload holds a reference, so the enum keeps a separate tag, which the
// write to the niche misses.
enum E {
    A(char, u32, &'static u32),
    B(u32),
    C,
}

fn main() {
    let mut e = E::A('x', 1, &1);
    if let E::A(c, _, _) = &mut e {
        // The bits rustc gives the tag of C.
        unsafe { *(c as *mut char as *mut u32) = 0x11_0001 };
    }
    assert!(!matches!(e, E::C));
    let _ = (E::B(0), E::C);
}
