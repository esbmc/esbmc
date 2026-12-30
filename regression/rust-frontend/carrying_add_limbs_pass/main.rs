fn add(a: &mut [u32; 2], b: &[u32; 2]) -> bool {
    let mut carry = false;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, carry) = x.carrying_add(*y, carry);
    }
    carry
}

fn sub(a: &mut [u32; 2], b: &[u32; 2]) -> bool {
    let mut borrow = false;
    for (x, y) in a.iter_mut().zip(b) {
        (*x, borrow) = x.borrowing_sub(*y, borrow);
    }
    borrow
}

fn wide(a: [u32; 2]) -> u64 {
    a[0] as u64 | (a[1] as u64) << 32
}

fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32()];
    let b = [esbmc::any_u32(), esbmc::any_u32()];
    let mut sum = a;
    let carry = add(&mut sum, &b);
    assert!((wide(sum), carry) == wide(a).overflowing_add(wide(b)));
    let mut difference = a;
    let borrow = sub(&mut difference, &b);
    assert!((wide(difference), borrow) == wide(a).overflowing_sub(wide(b)));
}
