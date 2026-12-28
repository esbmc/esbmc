use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list = LinkedList::from([x, 1]);
    *list.front_mut().unwrap() ^= 1;
    *list.back_mut().unwrap() = 4;
    for v in list.iter_mut() {
        *v = v.wrapping_add(1);
    }
    for v in &mut list {
        *v = v.wrapping_add(1);
    }
    assert!(list.pop_front() == Some((x ^ 1).wrapping_add(2)));
    assert!(list.pop_front() == Some(6));
}
