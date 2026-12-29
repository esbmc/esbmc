fn main() {
    let x = esbmc::any_u8();
    let a = (x, Box::new(x));
    let mut b = a.clone();
    *b.1 = 2;
    assert!(*a.1 == 2);
}
