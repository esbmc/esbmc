union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let b = Bits { wide: esbmc::any_u32() };
    let _ = &b;
}
