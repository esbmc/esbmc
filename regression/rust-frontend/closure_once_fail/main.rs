fn consume<F: FnOnce(u8) -> u8>(f: F, v: u8) -> u8 {
    f(v)
}

fn main() {
    let k = esbmc::any_u8();
    let add = |v: u8| v + k;
    assert!(add(0) == k);
    // `add` is a Fn closure: FnOnce::call_once runs it through rustc's shim.
    let r = consume(add, 10);
    assert!(r >= 10);
}
