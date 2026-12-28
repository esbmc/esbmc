extern "C" {
    fn fill(out: &mut u32);
}

fn main() {
    let mut x = 1;
    unsafe { fill(&mut x) };
    assert!(x == 1);
}
