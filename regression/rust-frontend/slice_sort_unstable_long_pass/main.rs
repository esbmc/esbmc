fn main() {
    let mut v = [0u8; 21];
    let mut i = 0;
    while i < 21 {
        v[i] = 20 - i as u8;
        i += 1;
    }
    v.sort_unstable();
    assert!(v[0] == 0 && v[10] == 10 && v[20] == 20);
}
