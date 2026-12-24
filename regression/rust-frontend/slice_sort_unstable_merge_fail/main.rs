// The merge puts 10 at index 10, so the assertion fails.
fn main() {
    let mut v = [0u8; 21];
    let mut i = 0;
    while i < 21 {
        v[i] = (i * 8 % 21) as u8;
        i += 1;
    }
    v.sort_unstable();
    assert!(v[10] != 10);
}
