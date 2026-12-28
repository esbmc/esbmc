extern "C" {
    fn fill(x: &mut u64);
}

fn main() {
    let mut xs = [1, 2, 3];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    unsafe { fill(&mut xs[i]) };
    let j = esbmc::any_usize();
    esbmc::assume(j < 3);
    assert!(j == i || xs[j] == j as u64 + 1);
}
