fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}
fn flip(x: u8) -> u8 {
    !x
}

fn main() {
    let x = esbmc::any_u8();
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let table: [Box<dyn Fn(u8) -> u8>; 3] = [
        Box::new(inc),
        Box::new(inc as fn(u8) -> u8),
        Box::new(flip as fn(u8) -> u8),
    ];
    assert!(table[i](x) == x.wrapping_add(1));
}
