// B's byte lies over the first byte of A's integer.
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let x = esbmc::any_u32();
    let mut e = E::A(x, 'x');
    if let E::A(_, c) = &mut e {
        // The bits rustc gives the tag of B.
        unsafe { *(c as *mut char as *mut u32) = 0x11_0000 };
    }
    match e {
        E::B(b) => assert!(b == (x >> 24) as u8),
        E::A(..) | E::C => unreachable!(),
    }
    let _ = E::C;
}
