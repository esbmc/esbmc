extern "C" {
    fn add(count: usize, ...) -> i16;
}

fn main() {
    let own = 9;
    let s = unsafe { add(2, 3i32, own) };
    assert!(own == 9);
    assert!(s as i32 <= 32767);
}
