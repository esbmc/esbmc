static A: [u8; 2] = [1, 2];
static R: &u8 = &A[1];

fn main() {
    assert!(*R == 2);
}
