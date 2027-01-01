#[repr(C)]
enum Side {
    Left,
}

extern "C" {
    fn turn(x: &mut Side);
}

fn main() {
    let mut x = Side::Left;
    unsafe { turn(&mut x) };
    assert!(matches!(x, Side::Left));
}
