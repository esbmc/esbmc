use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list = LinkedList::from([(1u8, x), (2, 0), (3, x)]);
    let odd: Vec<(u8, u8)> = list.extract_if(|v| v.0 % 2 == 1).collect();
    assert!(odd == [(1, x), (3, x)]);
    assert!(list.len() == 1 && list.back() == Some(&(2, 0)));
}
