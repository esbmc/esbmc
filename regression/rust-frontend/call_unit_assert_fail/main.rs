fn check(a: u8) {
    assert!(a != 7);
}

fn main() {
    let x = esbmc::any_u8();
    check(x);
}
