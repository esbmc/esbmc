fn pick<'a>(a: &'a mut u8, b: &'a mut u8, first: bool) -> &'a mut u8 {
    if first { a } else { b }
}

fn main() {
    let mut a = 1u8;
    let mut b = 2u8;
    let first = esbmc::any_bool();
    *pick(&mut a, &mut b, first) = 9;
    assert!(a == 1);
}
