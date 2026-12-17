use std::mem::size_of_val;

fn main() {
    let arr = [1u8, 2, 3];
    let s: &[u8] = &arr[..2];
    assert!(size_of_val(s) == 2);
}
