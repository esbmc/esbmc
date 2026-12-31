fn main() {
    let a: &'static [u8; 2] = {
        static T: [u8; 2] = [1, 2];
        &T
    };
    let b: &'static [u8; 2] = {
        static T: [u8; 2] = [3, 4];
        &T
    };
    assert!(b[0] == 3);
    assert!(a[0] == 1);
}
