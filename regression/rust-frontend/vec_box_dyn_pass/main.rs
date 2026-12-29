trait Shape {
    fn sides(&self) -> u8;
}

struct Plain(u8);
struct Boxed(Box<u8>);

impl Shape for Plain {
    fn sides(&self) -> u8 {
        self.0
    }
}

impl Shape for Boxed {
    fn sides(&self) -> u8 {
        *self.0
    }
}

fn main() {
    let a = esbmc::any_u8();
    let mut v: Vec<Box<dyn Shape>> = Vec::new();
    v.push(Box::new(Plain(a)));
    v.push(Box::new(Boxed(Box::new(3))));
    assert!(v[0].sides() == a);
    assert!(v[1].sides() == 3);
}
