#[derive(PartialEq, Clone, Copy)]
struct Inner {
    v: u8,
}

#[derive(PartialEq, Clone, Copy)]
struct P {
    x: i32,
    inner: Inner,
}

impl P {
    fn new(x: i32) -> P {
        P { x, inner: Inner { v: 0 } }
    }
    fn bump(&mut self) {
        self.inner.v += 1;
    }
    fn total(self) -> i32 {
        self.x + self.inner.v as i32
    }
    fn twice(&mut self) {
        self.bump();
        self.bump();
    }
}

trait Shape {
    fn area(&self) -> i32;
    fn doubled(&self) -> i32;
}

impl Shape for P {
    fn area(&self) -> i32 {
        self.x * 2
    }
    fn doubled(&self) -> i32 {
        self.area() * 2
    }
}

#[derive(PartialEq)]
enum Dir {
    Up,
    Down,
}

enum Light {
    Red,
    Green(u8),
}

impl Light {
    fn is_red(&self) -> bool {
        matches!(self, Light::Red)
    }
}

fn main() {
    let x = esbmc::any_i32();
    esbmc::assume(x > -1000 && x < 1000);
    let mut p = P::new(x);
    p.twice();
    assert!(p.inner.v == 2);
    let q = p;
    assert!(p == q);
    assert!(q.total() == x + 2);
    assert!(p.area() == 2 * x && p.doubled() == 4 * x);
    let mut r = P::new(x);
    r.bump();
    assert!(!(r == p));
    let g = esbmc::any_u8();
    let green = Light::Green(g);
    let red = Light::Red;
    assert!(!green.is_red() && red.is_red());
    let flip = esbmc::any_bool();
    let d = if flip { Dir::Up } else { Dir::Down };
    let up = Dir::Up;
    assert!((d == up) == flip);
}
