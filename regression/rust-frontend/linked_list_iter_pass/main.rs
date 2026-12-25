use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let list = LinkedList::from([x, 2, 3]);
    let mut iter = list.iter();
    assert!(iter.next_back() == Some(&3) && iter.len() == 2);
    assert!(iter.next() == Some(&x) && iter.next() == Some(&2));
    assert!(iter.next().is_none() && iter.next_back().is_none());
    let mut n = 0u32;
    for v in &list {
        n = n * 10 + *v as u32;
    }
    assert!(n == x as u32 * 100 + 23);
    let back: Vec<u8> = list.into_iter().rev().collect();
    assert!(back == [3, 2, x]);
}
