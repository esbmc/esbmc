fn main() {
    let a = {
        fn h() -> u8 {
            1
        }
        h()
    };
    let b = {
        fn h() -> u8 {
            2
        }
        h()
    };
    assert!(a == 1);
    assert!(b == 2);
}
