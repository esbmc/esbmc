// The boxes left at the `break` are freed with the iterator. Plain BMC does
// not bound that destructor's loop.
fn main() {
    let a = esbmc::any_u8();
    let mut sum = 0u16;
    for x in vec![Box::new(a), Box::new(1), Box::new(2)] {
        if *x == 2 {
            break;
        }
        sum += *x as u16;
    }
    assert!(sum == if a == 2 { 0 } else { a as u16 + 1 });
}
