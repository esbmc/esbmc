fn main() {
    let (_, overflow) = 200u8.overflowing_add(100);
    assert!(!overflow);
}
