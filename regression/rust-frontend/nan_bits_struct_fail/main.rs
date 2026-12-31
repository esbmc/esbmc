// esbmc-oracle: enclosure draws
#[repr(C)]
struct Point {
    id: u32,
    x: f32,
    y: f32,
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    // x86 makes the second NaN negative.
    let p = Point { id: 1, x: f32::NAN, y: zero / zero };
    let words = (&raw const p).cast::<u32>();
    assert!(p.id == 1);
    assert!(unsafe { *words.add(1) == *words.add(2) });
}
