use std::mem::transmute;

#[derive(Clone, Copy)]
union Real {
    f: f32,
    w: u32,
}

fn main() {
    let w = esbmc::any_u32();
    // A union keeps the bits of a NaN.
    let u: Real = unsafe { transmute(w) };
    let v = u;
    assert!(unsafe { transmute::<Real, u32>(v) } == w);
    let one: u32 = unsafe { transmute(Real { f: 1.0 }) };
    assert!(one == 0x3f80_0000);
}
