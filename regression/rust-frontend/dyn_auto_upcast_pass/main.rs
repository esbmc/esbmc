// Dropping the principal trait (`dyn Shape + Send` to `dyn Send`) keeps the
// destructor of the concrete type.
trait Shape {
    fn area(&self) -> u8;
}

static mut LAST: u8 = 0;

struct Square(u8);
struct Dot;

impl Shape for Square {
    fn area(&self) -> u8 {
        self.0
    }
}
impl Shape for Dot {
    fn area(&self) -> u8 {
        0
    }
}
impl Drop for Square {
    fn drop(&mut self) {
        unsafe { LAST = self.0 };
    }
}

fn last() -> u8 {
    unsafe { LAST }
}

fn main() {
    let v = esbmc::any_u8();
    let shape: Box<dyn Shape + Send> = if v < 100 { Box::new(Square(v)) } else { Box::new(Dot) };
    let area = shape.area();
    let erased: Box<dyn Send> = shape;
    drop(erased);
    let last = last();
    assert!(last == area && (area == v || v >= 100));
}
