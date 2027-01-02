#[derive(Clone, Copy)]
union Real {
    f: f32,
    w: u32,
}

const NAN: Real = Real { w: 0x7fc0_1234 };
const HALF: Real = Real { f: 0.5 };

fn main() {
    let w = esbmc::any_u8();
    unsafe {
        assert!(NAN.f.is_nan() && NAN.w == 0x7fc0_1234);
        assert!(HALF.w == 0x3f00_0000 && HALF.f < w as f32 + 1.0);
    }
}
