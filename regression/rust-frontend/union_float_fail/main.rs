// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x == 0.0);
    let b = Bits { float: x };
    unsafe {
        assert!(b.wide << 1 == 0);
        assert!(b.wide == 0);
    }
}
