fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 200);
    let mut c = x;
    let get = move || c;
    c += 1;
    // The closure holds its own copy, taken before the increment.
    assert!(get() == c);
}
