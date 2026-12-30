use std::collections::{LinkedList, VecDeque};
use std::mem::{swap, ManuallyDrop};
use std::rc::Rc;

enum List {
    Nil,
    Cons(char, Box<List>),
}

fn main() {
    let p = &raw const *"x";
    let x = unsafe { &*p };

    let (mut a, mut b) = (List::Nil, List::Cons('b', Box::new(List::Nil)));
    swap(&mut a, &mut b);
    assert!(matches!(&a, List::Cons('b', n) if matches!(**n, List::Nil)) && matches!(b, List::Nil));

    let (mut a, mut b) = (vec![String::from(x)], Vec::new());
    swap(&mut a, &mut b);
    assert!(a.is_empty() && b.len() == 1);

    let (mut a, mut b) = (LinkedList::new(), LinkedList::from([true]));
    a.append(&mut b);
    assert!(a.len() == 1 && b.is_empty());

    let (mut a, mut b) = (VecDeque::from([1u8]), VecDeque::new());
    swap(&mut a, &mut b);
    assert!(a.is_empty() && b[0] == 1);

    let (mut s, mut t) = (&[true, false][..], &[][..]);
    swap(&mut s, &mut t);
    assert!(s.is_empty() && t.len() == 2);

    let mut a: (Option<Rc<char>>, Box<dyn Fn() -> bool>) = (None, Box::new(|| true));
    let mut b: (Option<Rc<char>>, Box<dyn Fn() -> bool>) = (Some(Rc::new('c')), Box::new(|| false));
    swap(&mut a, &mut b);
    assert!(a.0.is_some() && !a.1() && b.1());

    let (mut a, mut b) = (ManuallyDrop::new(Box::new(1u8)), ManuallyDrop::new(Box::new(2u8)));
    swap(&mut a, &mut b);
    assert!(*ManuallyDrop::into_inner(a) == 2 && *ManuallyDrop::into_inner(b) == 1);
}
