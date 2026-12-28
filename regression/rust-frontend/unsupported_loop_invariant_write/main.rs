static mut G: u32 = 0;
fn main() {
    let mut i = 0u32;
    esbmc::loop_invariant(|| { unsafe { G = 0; } i <= 3 });
    while i < 3 { i += 1; unsafe { G += 1; } }
    let g = unsafe { G };
    assert!(g == 0);
}
