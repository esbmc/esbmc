// A user `Clone` runs: the copy is not a bitwise copy.
struct Counter(u32);
impl Clone for Counter {
    fn clone(&self) -> Self {
        Counter(self.0 + 1)
    }
}
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < u32::MAX);
    let a = Box::new(Counter(x));
    let b = a.clone();
    assert!(a.0 == x && b.0 == x + 1);
}
