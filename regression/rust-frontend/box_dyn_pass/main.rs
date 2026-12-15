trait Named {
    fn id(&self) -> u8;
}

trait Shape: Named {
    fn area(&self) -> u32;
    fn grow(&mut self, k: u32);
    fn twice(&self) -> u32 {
        self.area() * 2
    }
}

struct Sq(u32);

struct Rect {
    w: u32,
    h: u32,
}

struct Point;

struct Wrap<T> {
    v: T,
}

impl Named for Sq {
    fn id(&self) -> u8 {
        1
    }
}

impl Named for Rect {
    fn id(&self) -> u8 {
        2
    }
}

impl Named for Point {
    fn id(&self) -> u8 {
        3
    }
}

impl<T: Copy + Into<u32>> Named for Wrap<T> {
    fn id(&self) -> u8 {
        4
    }
}

impl Shape for Sq {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
    fn grow(&mut self, k: u32) {
        self.0 += k;
    }
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.w * self.h
    }
    fn grow(&mut self, k: u32) {
        self.w += k;
    }
    fn twice(&self) -> u32 {
        self.w * self.h + self.area()
    }
}

impl Shape for Point {
    fn area(&self) -> u32 {
        0
    }
    fn grow(&mut self, _k: u32) {}
}

impl<T: Copy + Into<u32>> Shape for Wrap<T> {
    fn area(&self) -> u32 {
        self.v.into()
    }
    fn grow(&mut self, _k: u32) {}
}

fn make(pick: u8, x: u32) -> Box<dyn Shape> {
    match pick {
        0 => Box::new(Sq(x)),
        1 => Box::new(Rect { w: x, h: 3 }),
        2 => Box::new(Point),
        _ => Box::new(Wrap { v: x as u8 }),
    }
}

fn area_of(s: &Box<dyn Shape>) -> u32 {
    s.area()
}

fn consume(s: Box<dyn Shape>) -> u8 {
    s.id()
}

fn bump(s: &mut Box<dyn Shape>) {
    s.grow(1);
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 100);
    let pick = esbmc::any_u8();
    esbmc::assume(pick < 4);
    let mut b = make(pick, x);
    assert!(b.id() == pick + 1);
    let expected = match pick {
        0 => x * x,
        1 => 3 * x,
        2 => 0,
        _ => x,
    };
    assert!(area_of(&b) == expected);
    bump(&mut b);
    let grown = match pick {
        0 => (x + 1) * (x + 1),
        1 => 3 * (x + 1),
        2 => 0,
        _ => x,
    };
    assert!(b.area() == grown);
    let doubled = if pick == 1 { 2 * grown } else { b.area() * 2 };
    assert!(b.twice() == doubled);
    let r: &dyn Shape = &*b;
    assert!(r.id() == pick + 1);
    assert!(consume(b) == pick + 1);
    let mut k = 0;
    let mut sum = 0;
    while k < 3 {
        let c: Box<dyn Shape> = Box::new(Sq(k));
        sum += c.area();
        k += 1;
    }
    assert!(sum == 5);
}
