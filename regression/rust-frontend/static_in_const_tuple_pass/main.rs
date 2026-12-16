static S: u8 = 1;
const PAIR: (&u8, u8) = (&S, 2);

fn main() {
    let p = PAIR;
    assert!(*p.0 == 1 && p.1 == 2);
}
