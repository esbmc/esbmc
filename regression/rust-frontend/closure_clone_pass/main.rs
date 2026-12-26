fn dup<F: Clone>(f: &F) -> F {
    f.clone()
}

fn double(x: u8) -> u8 {
    x.wrapping_mul(2)
}

fn main() {
    let x = esbmc::any_u8();
    let boxed = Box::new(x);
    let mut count = 0u8;
    let mut next = move || {
        count += 1;
        boxed.wrapping_add(count)
    };
    assert!(next() == x.wrapping_add(1));
    let mut copy = dup(&next);
    assert!(next() == x.wrapping_add(2) && next() == x.wrapping_add(3));
    assert!(copy() == x.wrapping_add(2));
    let item = dup(&double);
    let pointer: fn(u8) -> u8 = double;
    let pointer = dup(&pointer);
    assert!(item(x) == pointer(x));
}
