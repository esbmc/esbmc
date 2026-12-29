use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut a = LinkedList::from([1, x]);
    let mut b = LinkedList::from([3u8]);
    a.append(&mut b);
    assert!(b.is_empty() && a.len() == 3 && a.back() == Some(&3));
    b.push_back(9);
    let mut tail = a.split_off(1);
    assert!(a.len() == 1 && a.back() == Some(&1));
    assert!(tail.len() == 2 && tail.pop_front() == Some(x));
    assert!(tail.split_off(1).is_empty());
    assert!(b.pop_back() == Some(9));
}
