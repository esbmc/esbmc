fn clear(mut a: [u8; 2]) -> u8 {
    a[0] = 0;
    a[0]
}

fn main() {
    let a = [9u8, 9];
    let r = clear(a);
    assert!(r == 0);
    // Arrays are passed by value: the callee wrote its own copy.
    assert!(a[0] == 0);
}
