// `&Vec` and `&mut Vec` through an `IntoIterator` bound.
fn total<'a, I: IntoIterator<Item = &'a u8>>(items: I) -> u32 {
    let mut sum = 0;
    for x in items {
        sum += *x as u32;
    }
    sum
}

fn clear<'a>(items: impl IntoIterator<Item = &'a mut u8>) {
    for x in items {
        *x = 0;
    }
}

fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![a, 5];
    assert!(total(&v) == a as u32 + 5);
    clear(&mut v);
    assert!(total(&v) == 0);
}
