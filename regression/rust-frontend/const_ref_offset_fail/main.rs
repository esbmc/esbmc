const A: [u8; 3] = [7, 8, 9];
const R: &u8 = &A[2];

fn main() {
    let r = R;
    assert!(*r != 9);
}
