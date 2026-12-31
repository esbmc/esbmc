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
        if self.len > 2 {
            return None;
        }
        let value = unsafe { self.slots[self.head].assume_init_read() };
        self.head = (self.head + 1) % 2;
        self.len -= 1;
        Some(value)
    }
}

fn main() {
    let mut q = Queue::<u8>::new();
    q.push(1);
    assert!(q.pop() == Some(1));
    q.len = 1;
    let x = q.pop();
    let _x = x;
}
