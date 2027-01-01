fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}
fn flip(x: u8) -> u8 {
    !x
}

fn main() {
    let (x, k) = (esbmc::any_u8(), esbmc::any_u8());
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    // A fn item, two pointers of one type and a closure behind one vtable type.
    let table: [Box<dyn Fn(u8) -> u8>; 4] = [
        Box::new(inc),
        Box::new(inc as fn(u8) -> u8),
        Box::new(flip as fn(u8) -> u8),
        Box::new(move |v| v ^ k),
    ];
    let expected = match i {
        0 | 1 => x.wrapping_add(1),
        2 => 255 - x,
        _ => x ^ k,
    };
    assert!(table[i](x) == expected);
}
