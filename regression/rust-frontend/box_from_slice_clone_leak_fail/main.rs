fn main() {
    let x = esbmc::any_u8();
    let a = [Box::new(x), Box::new(2)];
    let b: Box<[Box<u8>]> = Box::from(&a[..]);
    drop(a);
    assert!(*b[0] == x && *b[1] == 2);
    std::mem::forget(b);
}
