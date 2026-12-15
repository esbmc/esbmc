const PAIR: (&u8, u16) = (&7, 300);

fn main() {
    let p = PAIR;
    assert!(*p.0 != 7);
}
