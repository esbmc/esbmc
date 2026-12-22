// The drop glue of a node drops the next node's dyn box: the dispatcher calls
// itself once per node.
use std::cell::Cell;

trait T {}

struct Node<'a> {
    count: &'a Cell<u8>,
    _next: Option<Box<dyn T + 'a>>,
}

impl T for Node<'_> {}
impl Drop for Node<'_> {
    fn drop(&mut self) {
        self.count.set(self.count.get() + 1);
    }
}

fn main() {
    let count = Cell::new(esbmc::any_u8());
    esbmc::assume(count.get() < 100);
    let start = count.get();
    {
        let a: Box<dyn T + '_> = Box::new(Node { count: &count, _next: None });
        let b: Box<dyn T + '_> = Box::new(Node { count: &count, _next: Some(a) });
        let _c: Box<dyn T + '_> = Box::new(Node { count: &count, _next: Some(b) });
        assert!(count.get() == start);
    }
    assert!(count.get() == start + 3);
}
