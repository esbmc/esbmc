// esbmc-oracle: enclosure draws
#[repr(C)]
union Bits {
    double: f64,
    half: [u32; 2],
}

fn main() {
    let x = esbmc::any_f64();
    let b = Bits { double: x };
    unsafe {
        assert!(b.half[1] <= 0xfff0_0000 || x.is_nan());
        assert!(b.half[1] < 0xfff0_0000 || x.is_nan());
    }
}
