use std::cmp::Ordering;

fn main() {
    let mut v = [0u8; 21];
    let mut i = 0;
    while i < 21 {
        v[i] = (i * 8 % 21) as u8;
        i += 1;
    }
    let mut n = 0u8;
    v.sort_by(|_, _| {
        n = n.wrapping_mul(5).wrapping_add(3);
        if n & 4 == 0 { Ordering::Less } else { Ordering::Greater }
    });
}
