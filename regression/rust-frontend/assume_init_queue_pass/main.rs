use std::mem::MaybeUninit;

struct Queue<T> {
    slots: [MaybeUninit<T>; 2],
    head: usize,
    len: usize,
}

impl<T> Queue<T> {
    fn new() -> Self {
        Queue {
            slots: [MaybeUninit::uninit(), MaybeUninit::uninit()],
            head: 0,
            len: 0,
        }
    }

    fn push(&mut self, value: T) {
        assert!(self.len < 2);
        self.slots[(self.head + self.len) % 2].write(value);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let value = unsafe { self.slots[self.head].assume_init_read() };
        self.head = (self.head + 1) % 2;
        self.len -= 1;
        Some(value)
    }
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut q = Queue::new();
    q.push(x);
    q.push(y);
    assert!(q.pop() == Some(x));
    q.push(3);
    assert!(q.pop() == Some(y));
    assert!(q.pop() == Some(3));
    assert!(q.pop() == None);
}
