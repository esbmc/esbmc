trait Limit {
    const MAX_STEPS: u32;
}

impl Limit for u8 {
    const MAX_STEPS: u32 = 8;
}

impl Limit for i32 {
    const MAX_STEPS: u32 = 2;
}

fn within<T: Halve + Limit + Copy>(x: T) -> bool {
    steps(x) <= T::MAX_STEPS
}

trait Halve {
    fn halve(self) -> Self;
    fn is_zero(&self) -> bool;
}

impl Halve for u8 {
    fn halve(self) -> u8 {
        self / 2
    }
    fn is_zero(&self) -> bool {
        *self == 0
    }
}

impl Halve for i32 {
    fn halve(self) -> i32 {
        self / 4
    }
    fn is_zero(&self) -> bool {
        *self == 0
    }
}

fn steps<T: Halve + Copy>(mut x: T) -> u32 {
    let mut n = 0;
    while !x.is_zero() {
        x = x.halve();
        n += 1;
    }
    n
}

fn main() {
    let x = esbmc::any_u8();
    assert!(steps(x) <= 8);
    assert!((steps(x) == 0) == (x == 0));
    let y = esbmc::any_i32();
    esbmc::assume(y >= 0 && y < 16);
    // 2 steps with i32's own halve, 4 if it resolved to u8's.
    assert!(steps(y) <= 2);
    assert!(within(x) && within(y));
}
