// The elements' destructor forgets a box: the leaks exist only if dropping the
// vector runs it.
struct Leaky(u8);

impl Drop for Leaky {
    fn drop(&mut self) {
        std::mem::forget(Box::new(self.0));
    }
}

fn main() {
    let v = vec![Leaky(esbmc::any_u8()), Leaky(1), Leaky(2)];
    assert!(v.len() == 3);
}
