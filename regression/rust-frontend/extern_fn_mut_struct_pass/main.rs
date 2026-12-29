#[repr(C)]
struct Point {
    on: bool,
    x: i16,
    seen: [bool; 2],
}

extern "C" {
    fn move_to(p: &mut Point);
}

fn main() {
    let mut pair = (
        Point {
            on: false,
            x: 2,
            seen: [false, true],
        },
        3u8,
    );
    unsafe { move_to(&mut pair.0) };
    let p = &pair.0;
    assert!(p.on as u8 <= 1 && p.seen[1] as u8 <= 1);
    assert!(pair.1 == 3);
}
