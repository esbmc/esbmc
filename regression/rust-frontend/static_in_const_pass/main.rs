static S: u8 = 3;
const R: &u8 = &S;

fn main() {
    assert!(*R == 3);
}
