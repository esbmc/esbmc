// `for x in v` consumes a `vec![..]` and frees every box.
fn main() {
    let a = esbmc::any_u8();
    let v = vec![Box::new(a), Box::new(1), Box::new(2)];
    let mut sum = 0u16;
    for x in v {
        sum += *x as u16;
    }
    assert!(sum == a as u16 + 3);
}
