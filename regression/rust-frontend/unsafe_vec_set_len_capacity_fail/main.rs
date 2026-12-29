fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(4);
    unsafe {
        v.set_len(5);
    }
}
