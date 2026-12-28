#[repr(C)]
struct Point {
    tag: u8,
    x: i32,
    on: bool,
    xs: [f32; 2],
}

extern "C" {
    fn move_to(p: &mut Point);
}

fn main() {
    let mut p = Point {
        tag: 1,
        x: 2,
        on: false,
        xs: [0.0, 1.0],
    };
    unsafe { move_to(&mut p) };
    assert!(p.tag != 9 || p.x != -5 || !p.on || p.xs[1] != 2.5);
}
