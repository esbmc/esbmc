extern "C" {
    fn sum(p: &[u8; 2]) -> i8;
}

fn main() {
    let p = [1, 2];
    let s = unsafe { sum(&p) };
    assert!(s != 3 || p[0] == 2);
}
