use std::collections::VecDeque;

// `push_front` wraps the buffer, so growing it moves the shorter of the two parts:
// the one at its start in `tail`, the one at its end in `head`.
fn main() {
    let (a, b) = (esbmc::any_u8(), 7);
    let mut tail = VecDeque::with_capacity(3);
    tail.push_back(Box::new(a));
    tail.push_front(Box::new(b));
    tail.push_front(Box::new(1));
    tail.push_back(Box::new(2));
    assert!(*tail[0] == 1 && *tail[1] == b && *tail[2] == a && *tail[3] == 2);

    let mut head = VecDeque::with_capacity(3);
    head.push_back(Box::new(a));
    head.push_back(Box::new(b));
    head.push_front(Box::new(1));
    head.push_back(Box::new(2));
    assert!(head.pop_front() == Some(Box::new(1)));
    assert!(head.pop_back() == Some(Box::new(2)));
    assert!(*head[0] == a && *head[1] == b && head.len() == 2);
}
