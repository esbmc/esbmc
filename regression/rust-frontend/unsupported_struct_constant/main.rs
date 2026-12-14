struct Point {
    x: u8,
    y: u8,
}

const ORIGIN: Point = Point { x: 0, y: 0 };

fn main() {
    let p = ORIGIN;
    assert!(p.x == p.y);
}
