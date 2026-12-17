// Every box is freed when it is dropped, so no object leaks.
fn main() {
    let mut k = 0u8;
    while k < 3 {
        let b = Box::new(k);
        assert!(*b == k);
        k += 1;
    }
    let moved = Box::new(9u16);
    let kept = moved;
    assert!(*kept == 9);
}
