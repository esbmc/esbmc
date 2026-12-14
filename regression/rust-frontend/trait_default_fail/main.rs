struct S {
    v: u8,
}

trait Describe {
    fn value(&self) -> u8;
    fn twice(&self) -> u8 {
        self.value() * 2
    }
}

impl Describe for S {
    fn value(&self) -> u8 {
        self.v
    }
}

fn main() {
    let s = S { v: esbmc::any_u8() };
    assert!(s.twice() >= s.v);
}
