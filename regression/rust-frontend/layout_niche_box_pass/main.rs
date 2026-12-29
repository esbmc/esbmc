struct S {
    tag: u8,
    next: Option<Box<u32>>,
}
fn main() {
    let n = esbmc::any_u32();
    let mut v = vec![S { tag: 1, next: None }, S { tag: 2, next: Some(Box::new(n)) }];
    let taken = v[1].next.take();
    assert!(v[1].next.is_none() && v[1].tag == 2);
    v[0].next = taken;
    if let Some(b) = &mut v[0].next {
        **b = b.wrapping_add(1);
    }
    let old = v[0].next.replace(Box::new(5));
    assert!(*old.unwrap() == n.wrapping_add(1));
    assert!(*v[0].next.as_deref().unwrap() == 5 && v[0].tag == 1);
}
