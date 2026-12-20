struct S {
    v: u8,
}

struct T {
    v: i32,
}

trait Describe {
    fn value(&self) -> i32;
    fn twice(&self) -> i32 {
        self.value() * 2
    }
    fn is_big(&self) -> bool {
        self.twice() > 100
    }
}

impl Describe for S {
    fn value(&self) -> i32 {
        self.v as i32
    }
}

impl Describe for T {
    fn value(&self) -> i32 {
        self.v
    }
    fn twice(&self) -> i32 {
        self.v + 1
    }
}

struct Wrap<U> {
    inner: U,
}

impl<U: Copy + Into64> Describe for Wrap<U> {
    fn value(&self) -> i32 {
        self.inner.widen() as i32
    }
}

trait Into64 {
    fn widen(self) -> i64;
}

impl Into64 for i8 {
    fn widen(self) -> i64 {
        self as i64
    }
}

fn main() {
    let s = S { v: esbmc::any_u8() };
    assert!(s.twice() == 2 * s.v as i32);
    assert!(s.is_big() == (s.v > 50));
    let x = esbmc::any_i32();
    esbmc::assume(x < 1000);
    let t = T { v: x };
    assert!(t.twice() == x + 1);
    assert!(t.is_big() == (x > 99));
    let w = Wrap { inner: esbmc::any_i8() };
    assert!(w.twice() == 2 * w.inner as i32);
    assert!(w.is_big() == (w.inner > 50));
}
