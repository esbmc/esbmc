struct List {
    value: u32,
    next: Option<Box<List>>,
}

fn main() {
    let x = esbmc::any_u32();
    let tail = Box::new(List {
        value: x,
        next: None,
    });
    let mut list = Box::new(List {
        value: 1,
        next: Some(tail),
    });
    let p = &raw mut list;
    let next = unsafe { (*p).next.take() };
    assert!(next.unwrap().value == x);
    assert!(list.value == 1);
}
