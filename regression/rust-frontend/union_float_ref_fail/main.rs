// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let mut b = Bits { wide: 7 };
    let x = esbmc::any_f32();
    esbmc::assume(x > 0.0);
    unsafe {
        let r = &mut b.float;
        *r = x;
        assert!(b.float == x);
        assert!(b.wide == 7);
    }
}
