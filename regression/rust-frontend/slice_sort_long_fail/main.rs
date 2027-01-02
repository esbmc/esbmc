fn main() {
    let mut v = [0i32; 21];
    let mut i = 0;
    while i < 21 {
        v[i] = 20 - i as i32;
        i += 1;
    }
    v.sort();
    assert!(v[0] == 0 && v[10] == 11 && v[20] == 20);
}
