trait Named {
    fn id(&self) -> u8;
}

trait Shape: Named {
    fn area(&self) -> i32;
    fn scale(&mut self, k: i32);
    fn twice(&self) -> i32 {
        self.area() * 2
    }
}

struct Sq {
    s: i32,
}

struct Re {
    w: i32,
    h: i32,
}

struct Wrap<T> {
    v: T,
}

impl Named for Sq {
    fn id(&self) -> u8 {
        1
    }
}

impl Named for Re {
    fn id(&self) -> u8 {
        2
    }
}

impl<T: Copy + Into<i32>> Named for Wrap<T> {
    fn id(&self) -> u8 {
        3
    }
}

impl Shape for Sq {
    fn area(&self) -> i32 {
        self.s * self.s
    }
    fn scale(&mut self, k: i32) {
        self.s *= k;
    }
}

impl Shape for Re {
    fn area(&self) -> i32 {
        self.w * self.h
    }
    fn scale(&mut self, k: i32) {
        self.w *= k;
    }
    fn twice(&self) -> i32 {
        self.w * self.h + self.area()
    }
}

impl<T: Copy + Into<i32>> Shape for Wrap<T> {
    fn area(&self) -> i32 {
        self.v.into()
    }
    fn scale(&mut self, _k: i32) {}
}

fn total(a: &dyn Shape, b: &dyn Shape) -> i32 {
    a.area() + b.twice()
}

fn grow(s: &mut dyn Shape, k: i32) {
    s.scale(k);
}

fn main() {
    let x = esbmc::any_i32();
    esbmc::assume(x > -100 && x < 100);
    let mut q = Sq { s: x };
    let r = Re { w: 2, h: x };
    grow(&mut q, 3);
    assert!(q.s == 3 * x);
    assert!(total(&q, &r) == 9 * x * x + 4 * x);
    let pick = esbmc::any_bool();
    let s: &dyn Shape = if pick { &q } else { &r };
    assert!(s.id() == if pick { 1 } else { 2 });
    let a = Wrap { v: esbmc::any_u8() };
    let b = Wrap { v: esbmc::any_i16() };
    let w: &dyn Shape = if pick { &a } else { &b };
    assert!(w.id() == 3);
    assert!(w.area() == if pick { a.v as i32 } else { b.v as i32 });
    assert!(w.twice() == 2 * w.area());
}
