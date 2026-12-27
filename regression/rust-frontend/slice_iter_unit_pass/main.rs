fn main() {
    let a = [(); 3];
    let mut n = 0;
    for _ in a.iter() {
        n += 1;
    }
    assert!(n == 3);
}
