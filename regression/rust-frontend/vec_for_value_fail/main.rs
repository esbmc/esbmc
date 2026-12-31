fn main() {
    let a = esbmc::any_u8();
    let mut sum = 0u8;
    for x in vec![a, 1, 1] {
        sum += x;
    }
    assert!(sum >= 2);
}
