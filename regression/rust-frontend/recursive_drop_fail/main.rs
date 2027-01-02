use std::cell::Cell;

struct Node<'a> {
    id: u8,
    log: &'a Cell<u8>,
    next: Option<Box<Node<'a>>>,
}

impl Drop for Node<'_> {
    fn drop(&mut self) {
        self.log.set(self.log.get() * 10 + self.id);
    }
}

fn main() {
    let log = Cell::new(0);
    {
        let last = Node { id: 2, log: &log, next: None };
        let _first = Node { id: 1, log: &log, next: Some(Box::new(last)) };
    }
    assert!(log.get() == 21);
}
