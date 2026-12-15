trait Shape {
    fn sides(&self) -> u8;
}

struct Triangle;

impl Shape for Triangle {
    fn sides(&self) -> u8 {
        3
    }
}

enum Slot {
    Empty,
    Full(Box<dyn Shape>),
}

impl Slot {
    fn take(self) -> Box<dyn Shape> {
        match self {
            Slot::Empty => Box::new(Triangle),
            Slot::Full(shape) => shape,
        }
    }
}

fn main() {
    let slot = if esbmc::any_bool() {
        Slot::Empty
    } else {
        Slot::Full(Box::new(Triangle))
    };
    assert!(slot.take().sides() == 3);
    let hook: Box<dyn Fn(u8) -> u8 + Send + Sync + 'static> = Box::new(|v| v / 3);
    assert!(hook(esbmc::any_u8()) <= 85);
}
