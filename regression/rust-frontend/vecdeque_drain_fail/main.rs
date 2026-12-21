use std::collections::VecDeque;

fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut d: VecDeque<u8> = VecDeque::new();
    let mut i = 0;
    while i < 4 {
        d.push_back(a[i]);
        i += 1;
    }
    drop(d.drain(1..3));
    assert!(d.len() == 2);
    assert!(d[0] == a[0] && d[1] == a[2]);
}
