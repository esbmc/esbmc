struct Square {
    side: u32,
}

struct Rect {
    w: u32,
    h: u32,
}

trait Area {
    fn area(&self) -> u32;
}

impl Area for Square {
    fn area(&self) -> u32 {
        self.side * self.side
    }
}

impl Area for Rect {
    fn area(&self) -> u32 {
        self.w * self.h
    }
}

fn main() {
    let s = Square { side: 3 };
    let h = esbmc::any_u32();
    esbmc::assume(h < 5);
    let r = Rect { w: 3, h };
    assert!(s.area() != r.area());
}
