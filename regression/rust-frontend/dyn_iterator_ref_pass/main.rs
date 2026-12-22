// `&mut dyn Iterator` over a crate-local iterator and one of core.
struct Countdown(u8);

impl Iterator for Countdown {
    type Item = u8;
    fn next(&mut self) -> Option<u8> {
        self.0 = self.0.checked_sub(1)?;
        Some(self.0)
    }
}

fn total(it: &mut dyn Iterator<Item = u8>) -> u8 {
    let mut sum = 0;
    while let Some(x) = it.next() {
        sum += x;
    }
    sum
}

fn main() {
    let slice = esbmc::any_bool();
    let a = [1u8, 2, 3];
    let mut copied = a.iter().copied();
    let mut down = Countdown(3);
    let sum = total(if slice { &mut copied } else { &mut down });
    assert!(sum == if slice { 6 } else { 3 });
}
