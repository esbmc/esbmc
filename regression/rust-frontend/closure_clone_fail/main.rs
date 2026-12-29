fn main() {
    let mut count = esbmc::any_u8();
    esbmc::assume(count < 10);
    let step = Box::new(1u8);
    let mut next = move || {
        count += *step;
        count
    };
    let mut copy = next.clone();
    next();
    assert!(copy() == next());
}
