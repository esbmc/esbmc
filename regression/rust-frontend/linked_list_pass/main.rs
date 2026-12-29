use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let mut list = LinkedList::new();
    assert!(list.pop_front().is_none() && list.pop_back().is_none());
    list.push_back(x);
    list.push_front(y);
    list.push_back(3);
    assert!(list.len() == 3 && list.contains(&3));
    assert!(list.front() == Some(&y) && list.back() == Some(&3));
    assert!(list.pop_back() == Some(3));
    assert!(list.pop_front() == Some(y));
    assert!(list.pop_front() == Some(x));
    assert!(list.is_empty() && list.front().is_none());
}
