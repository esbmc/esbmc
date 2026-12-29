#[derive(Clone, Copy)]
union U {
    low: u8,
    whole: u32,
}

fn main() {
    let b = esbmc::any_u8();
    let w = esbmc::any_u32();
    let mut u = U { whole: w };
    u.low = b;
    unsafe {
        assert!(u.low == b);
        assert!(u.whole & 0xff == b as u32);
        assert!(u.whole >> 8 == w >> 8);
    }
}
