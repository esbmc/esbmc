enum E {
    A(u8),
    B(u32),
}

fn main() {
    let mut e = if esbmc::any_bool() { E::A(2) } else { E::B(3) };
    if let E::A(b) = &mut e {
        let p = b as *mut u8;
        unsafe { *p.add(1) = 7 };
        let x = unsafe { *p.add(1) };
        assert!(x == 7);
    } else if let E::B(n) = e {
        assert!(n == 3);
    }
}
