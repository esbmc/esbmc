fn add(a: &mut [u32; 3], b: &[u32; 3]) -> bool {
    let mut carry = false;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, carry) = x.carrying_add(*y, carry);
    }
    carry
}

fn main() {
    let mut a = [u32::MAX, esbmc::any_u32(), 1];
    let b = [1, esbmc::any_u32(), 1];
    esbmc::assume(a[1] < 8 || b[1] < 8);
    add(&mut a, &b);
    assert!(a[2] == 2);
}
