#[derive(Clone, Copy)]
union U {
    low: u8,
    whole: u32,
}

fn main() {
    let b = esbmc::any_u8();
    let u = U { low: b };
    unsafe {
        assert!(u.low == b);
        assert!(u.whole & 0xff == b as u32);
    }
}
