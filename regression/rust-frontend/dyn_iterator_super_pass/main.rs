// A crate-local trait whose supertrait is core's `Iterator`: inherited calls,
// and the upcast to `dyn Iterator`.
trait Counter: Iterator<Item = u8> {
    fn left(&self) -> u8;
}

struct Down(u8);

impl Iterator for Down {
    type Item = u8;
    fn next(&mut self) -> Option<u8> {
        self.0 = self.0.checked_sub(1)?;
        Some(self.0)
    }
}
impl Counter for Down {
    fn left(&self) -> u8 {
        self.0
    }
}

fn main() {
    let n = esbmc::any_u8();
    let mut down = Down(n);
    let counter: &mut dyn Counter = &mut down;
    assert!(counter.left() == n);
    let first = counter.next();
    let it: &mut dyn Iterator<Item = u8> = counter;
    let second = it.next();
    assert!(first.is_some() == (n > 0) && second.is_some() == (n > 1));
}
