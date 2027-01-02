use std::mem::transmute;

#[derive(Clone, Copy)]
union Real {
    f: f32,
    w: u32,
}

fn main() {
    let w = esbmc::any_u32();
    let u: Real = unsafe { transmute(w) };
    assert!(unsafe { u.f } != 1.5);
}
