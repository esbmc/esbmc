fn main() {
    let (x, y) = (esbmc::any_i8(), esbmc::any_i8());
    let (a, b) = (Box::new(x), Box::new(y));
    esbmc::assume(a < b);
    assert!((x as u8) < (y as u8));
}
