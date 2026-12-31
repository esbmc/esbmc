#[derive(Debug, PartialEq)]
struct Point {
    x: u8,
    y: u8,
}

fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 100);
    let p = Point { x: a, y: a + 1 };
    assert!(p.x < p.y, "{:?} is not ordered", p);
    assert_eq!(p.y - p.x, 1, "p = {p:?}, a = {}", a);
    assert_ne!(p.x, 100, "{}", a);
    assert!(p.y <= 100, "literal message");
    if a >= 100 {
        unreachable!("a = {} after assume", a);
    }
    if a == 255 {
        panic!("{a} {a} {}", a * 2);
    }
    if a > 200 {
        panic!("{}", a);
    }
}
