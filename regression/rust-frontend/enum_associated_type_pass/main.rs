trait Shape {
    type Side;
    fn side(&self) -> Self::Side;
}
struct Square(u8);
impl Shape for Square {
    type Side = u32;
    fn side(&self) -> u32 {
        self.0 as u32 * 2
    }
}
enum Part<S: Shape> {
    Whole(S),
    Side(S::Side),
    Sides(S::Side, Option<S::Side>),
}

fn part(n: u8) -> Part<Square> {
    match n {
        0 => Part::Whole(Square(3)),
        1 => Part::Side(Square(n).side()),
        _ => Part::Sides(Square(n).side(), Some(5)),
    }
}

fn main() {
    let n = esbmc::any_u8();
    match part(n) {
        Part::Whole(s) => assert!(s.0 == 3 && n == 0),
        Part::Side(s) => assert!(s == 2 && n == 1),
        Part::Sides(a, b) => assert!(a == 2 * n as u32 && b == Some(5)),
    }
}
