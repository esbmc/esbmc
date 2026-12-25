use std::collections::LinkedList;
#[derive(PartialEq)]
struct Marker;
fn main() {
    let mut units = LinkedList::from([(), ()]);
    units.push_back(());
    assert!(units.pop_front() == Some(()) && units.len() == 2);
    let mut pairs = LinkedList::new();
    pairs.push_back((esbmc::any_u8(), ()));
    assert!(pairs.pop_back().is_some() && pairs.pop_back().is_none());
    assert!(LinkedList::from([Marker]).front() == Some(&Marker));
}
