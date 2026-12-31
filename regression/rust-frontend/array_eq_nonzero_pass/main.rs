use std::cmp::Ordering;
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u8();
    let n = NonZero::new(x);
    let options = [NonZero::new(1), n];
    assert!((options == [NonZero::new(1), None]) == (x == 0));
    assert!((options == [NonZero::new(1); 2]) == (x == 1));
    assert!(([options; 2] == [[NonZero::new(1); 2]; 2]) == (x == 1));
    if let Some(n) = n {
        assert!(([NonZero::<u8>::MIN, n] == [NonZero::<u8>::MIN; 2]) == (x == 1));
    }
    let orders = [Ordering::Less, x.cmp(&7)];
    assert!((orders == [Ordering::Less, Ordering::Equal]) == (x == 7));
    assert!((orders == [Ordering::Less; 2]) == (x < 7));
}
