fn main() {
    let mut a = [1u8, 2, 3, 4];
    a.copy_within(2..4, 3);
}
