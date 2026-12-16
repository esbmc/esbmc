fn main() {
    let a = [Box::new(esbmc::any_u8()), Box::new(2u8), Box::new(3u8)];
    let [_first, rest @ ..] = a;
    assert!(*rest[1] == 3);
    std::mem::forget(rest);
}
