fn main() {
    let mut i: u32 = 0;
    while i < 100 {
        i += 1;
        assert!(i <= 100);
    }
}
