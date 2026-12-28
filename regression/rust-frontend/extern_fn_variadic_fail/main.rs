extern "C" {
    fn add(count: usize, ...) -> i16;
}

fn main() {
    let s = unsafe { add(2, 3i32, 4i32) };
    assert!(s != 7);
}
