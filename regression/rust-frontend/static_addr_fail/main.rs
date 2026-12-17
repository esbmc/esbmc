static S: u16 = 1;

fn main() {
    let p = (&S as *const u16).addr();
    let q = (&S as *const u16).addr();
    assert!(p != q);
}
