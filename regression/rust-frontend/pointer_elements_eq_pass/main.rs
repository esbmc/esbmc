use std::collections::LinkedList;
use std::ptr::NonNull;

fn main() {
    let (a, b, c) = (1u8, 1u8, 1u8);
    let (p, q) = (&raw const a, &raw const b);
    assert!(vec![p] != vec![q] && [p, q] == [p, q]);
    assert!(vec![NonNull::from(&a)] != vec![NonNull::from(&b)]);
    assert!(LinkedList::from([p]) != LinkedList::from([q]));
    let pointers = [p, q];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(pointers.contains(&pointers[i]));
    assert!(!pointers.contains(&&raw const c));
}
