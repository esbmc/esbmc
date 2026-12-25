#[repr(C)]
union Bits {
    lanes: [f32; 2],
    double: f64,
}

fn main() {
    let b = Bits { double: esbmc::any_f64() };
    let _ = &b;
}
