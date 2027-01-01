use std::mem::transmute;

fn main() {
    assert!(unsafe { transmute::<u32, f32>(0x3FC0_0000) } == 1.5);
    assert!(unsafe { transmute::<f64, u64>(-2.0) } == 0xC000_0000_0000_0000);
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    let bits = unsafe { transmute::<f32, u32>(x) };
    assert!(bits == x.to_bits());
    assert!(unsafe { transmute::<u32, f32>(bits) } == x);
}
