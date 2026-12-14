trait Shape {
    fn area(&self) -> i32;
}

struct A {
    v: i32,
}

struct B {
    v: i32,
}

impl Shape for A {
    fn area(&self) -> i32 {
        self.v * self.v
    }
}

impl Shape for B {
    fn area(&self) -> i32 {
        self.v * self.v + 1
    }
}

fn main() {
    let x = esbmc::any_i32();
    esbmc::assume(x > -100 && x < 100);
    let a = A { v: x };
    let b = B { v: x };
    let pick = esbmc::any_bool();
    let s: &dyn Shape = if pick { &a } else { &b };
    let t: &dyn Shape = if pick { &b } else { &a };
    // Holds if both calls ran the same method.
    assert!(s.area() == t.area());
}
