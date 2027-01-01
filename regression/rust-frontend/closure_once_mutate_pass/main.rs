// An `FnMut` closure: its destructor sees what its body wrote.
use std::cell::Cell;
struct Count<'a>(&'a Cell<u8>, u8);
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}
fn run<F: FnOnce(u8)>(f: F) {
    f(5)
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 250);
    let last = Cell::new(0);
    let mut count = Count(&last, n);
    let mut text = String::from("a");
    let g = move |x| {
        let count = &mut count;
        count.1 += x;
        text.push('b');
        assert!(text == "ab");
    };
    run(g);
    assert!(last.get() == n + 5);
}
