use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let a = LinkedList::from([Box::new(x)]);
    let mut b = a.clone();
    **b.front_mut().unwrap() = 1;
    assert!(**a.front().unwrap() == 1);
}
