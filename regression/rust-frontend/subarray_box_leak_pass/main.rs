fn main() {
    let a = [Box::new(esbmc::any_u8()), Box::new(2u8), Box::new(3u8)];
    let [first, rest @ ..] = a;
    assert!(*rest[0] == 2 && *rest[1] == 3);
    let mut sum = *first as u32;
    if let [x, ..] = rest {
        sum += *x as u32;
    }
    assert!(sum >= 2);
}
