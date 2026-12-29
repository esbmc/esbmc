extern "C" {
    fn halve(x: &mut u32) -> bool;
}

fn main() {
    let mut x = 8;
    if unsafe { halve(&mut x) } {
        assert!(x != 4);
    }
}
