use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list: LinkedList<u8> = [1, x].into_iter().rev().map(|v| v ^ 1).collect();
    assert!(list.len() == 2 && list.back() == Some(&0));
    list.extend([x]);
    list.extend(&[5]);
    assert!(list.pop_front() == Some(x ^ 1));
    assert!(list == LinkedList::from([0, x, 5]));
}
