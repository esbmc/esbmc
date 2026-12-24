extern "C" {
    static SCALE: f64;
}

fn main() {
    let s = unsafe { SCALE };
    assert!(s == s);
}
