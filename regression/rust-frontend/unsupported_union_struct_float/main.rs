#[repr(C)]
#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
}

union Bits {
    point: Point,
    raw: u64,
}

fn main() {
    let b = Bits { raw: esbmc::any_u64() };
    let _ = &b;
}
