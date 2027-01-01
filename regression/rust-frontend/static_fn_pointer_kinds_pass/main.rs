enum Shape {
    Empty,
    Side(u8),
}
fn second(pair: &[u8; 2]) -> &u8 {
    &pair[1]
}
fn larger<T: PartialOrd>(a: T, b: T) -> T {
    if a > b {
        a
    } else {
        b
    }
}
extern "C" fn low_bit(x: u8) -> bool {
    x & 1 == 1
}
static SECOND: fn(&[u8; 2]) -> &u8 = second;
static LARGER: unsafe fn(u8, u8) -> u8 = larger::<u8>;
static LOW_BIT: extern "C" fn(u8) -> bool = low_bit;
static SIDE: fn(u8) -> Shape = Shape::Side;
fn side(shape: Shape) -> u8 {
    match shape {
        Shape::Empty => 0,
        Shape::Side(x) => x,
    }
}
fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let larger = unsafe { LARGER(x, y) };
    assert!(*SECOND(&[x, y]) == y);
    assert!(larger >= x && larger >= y);
    assert!(LOW_BIT(x) == (x % 2 == 1));
    assert!(side(SIDE(x)) == x && side(Shape::Empty) == 0);
}
