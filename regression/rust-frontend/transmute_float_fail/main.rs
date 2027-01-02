use std::mem::transmute;

fn main() {
    let x = esbmc::any_u32();
    let y = unsafe { transmute::<u32, f32>(x) };
    assert!(y == y);
}
