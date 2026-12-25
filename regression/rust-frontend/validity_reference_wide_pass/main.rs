trait Shape {
    fn area(&self) -> u32;
}
struct Square(u32);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

fn main() {
    let square = Square(3);
    let slots: (&str, &dyn Shape, Option<&[u16]>) = ("abc", &square, Some(&[1, 2]));
    let p = &raw const slots;
    let (s, d, o) = unsafe { p.read() };
    assert!(s.len() == 3 && d.area() == 9 && o.unwrap()[1] == 2);
}
