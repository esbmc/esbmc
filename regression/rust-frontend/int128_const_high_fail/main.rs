fn main() {
    let c: u128 = 0x10_0000_0000_0000_0000_0000_0000;
    assert!(c as u64 == 0);
    assert!(c == 0);
}
