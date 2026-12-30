struct Pair {
    a: u16,
    b: Option<Box<u8>>,
}

fn main() {
    let b = unsafe { Box::<u64>::new_zeroed().assume_init() };
    assert!(*b == 0);
    let p = unsafe { Box::<Pair>::new_zeroed().assume_init() };
    assert!(p.a == 0 && p.b.is_none());
}
