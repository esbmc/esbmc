// The elements' destructor forgets a box: the leaks exist only if dropping the
// deque runs it.
use std::collections::VecDeque;

struct Leaky(u8);

impl Drop for Leaky {
    fn drop(&mut self) {
        std::mem::forget(Box::new(self.0));
    }
}

fn main() {
    let mut v = VecDeque::with_capacity(2);
    v.push_back(Leaky(esbmc::any_u8()));
    v.push_front(Leaky(1));
    assert!(v.len() == 2);
}
