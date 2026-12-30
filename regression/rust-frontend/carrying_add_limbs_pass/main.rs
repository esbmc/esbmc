fn add(a: &mut [u32; 3], b: &[u32; 3]) -> bool {
    let mut carry = false;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, carry) = x.carrying_add(*y, carry);
    }
    carry
}

fn sub(a: &mut [u32; 3], b: &[u32; 3]) -> bool {
    let mut borrow = false;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, borrow) = x.borrowing_sub(*y, borrow);
    }
    borrow
}

fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let b = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let mut sum = a;
    let carry = add(&mut sum, &b);
    let mut back = sum;
    assert!(sub(&mut back, &b) == carry);
    assert!(back == a);
}
