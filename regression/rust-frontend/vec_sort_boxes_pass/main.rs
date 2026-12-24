struct Loud(u8, Box<u8>);

fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![Loud(x, Box::new(1)), Loud(7, Box::new(2))];
    v.sort_by_key(|l| l.0);
    assert!(v[0].0 <= v[1].0);
    assert!(*v[0].1 == if x <= 7 { 1 } else { 2 });
}
