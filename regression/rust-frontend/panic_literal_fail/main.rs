fn main() {
    let x = esbmc::any_u8();
    assert!(x != 7, "x is not seven");
    if x == 3 {
        panic!("literal only");
    }
}
