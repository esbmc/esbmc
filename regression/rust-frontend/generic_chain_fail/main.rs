trait Depth {
    fn depth(&self) -> u8;
    fn sum(&self) -> u8;
}

impl Depth for u8 {
    fn depth(&self) -> u8 {
        0
    }
    fn sum(&self) -> u8 {
        *self
    }
}

struct Wrap<T>(T);

impl<T: Depth> Depth for Wrap<T> {
    fn depth(&self) -> u8 {
        self.0.depth() + 1
    }
    fn sum(&self) -> u8 {
        self.0.sum()
    }
}

fn main() {
    let x = esbmc::any_u8();
    let w = Wrap(Wrap(Wrap(x)));
    assert!(w.depth() == 2);
    assert!(w.sum() == x);
    assert!(Wrap(x).depth() == 1);
}
