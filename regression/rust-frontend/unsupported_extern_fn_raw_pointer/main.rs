extern "C" {
    fn fill(out: *const u32);
}

fn main() {
    let mut x = 1;
    unsafe { fill(&raw mut x) };
    assert!(x == 1);
}
