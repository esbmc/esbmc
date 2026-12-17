fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x == -1);
    assert!(x as i32 == 255);
}
