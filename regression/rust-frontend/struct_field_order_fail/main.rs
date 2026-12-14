struct Point {
    x: u8,
    y: u8,
}

fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let p = Point { x: a, y: b };
    assert!(p.y == a);
}
