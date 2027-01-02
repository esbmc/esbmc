#[derive(Clone, Copy)]
union Real {
    f: f32,
    w: u32,
}

const NAN: Real = Real { f: f32::NAN };

fn main() {
    let w = esbmc::any_u32();
    let nan = unsafe { Real { w }.f }.is_nan();
    assert!(!nan || w == unsafe { NAN.w });
}
