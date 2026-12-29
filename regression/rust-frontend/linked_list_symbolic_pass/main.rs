use std::collections::LinkedList;
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 4);
    let mut list = LinkedList::new();
    let mut i = 0;
    while i < n {
        list.push_front(i);
        i += 1;
    }
    assert!(list.len() == n as usize);
    let mut sum = 0;
    for v in &list {
        sum += *v;
    }
    assert!(sum == [0, 0, 1, 3][n as usize]);
}
