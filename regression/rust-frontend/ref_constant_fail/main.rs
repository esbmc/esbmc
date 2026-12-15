fn low() -> &'static i8 {
    &-128
}

fn main() {
    let r = low();
    let k = esbmc::any_i8();
    esbmc::assume(k < 0);
    assert!(*r != k);
}
