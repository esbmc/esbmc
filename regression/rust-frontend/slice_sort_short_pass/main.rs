#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Address(u64);

fn main() {
    let mut empty: Vec<Address> = vec![];
    empty.sort();
    assert!(empty.is_empty());
    let mut one = vec![Address(esbmc::any_u64())];
    let before = one[0];
    one.sort_by_key(|x| *x);
    assert!(one.len() == 1 && one[0] == before);
    let mut units = [(), (), ()];
    units.sort();
    units.sort_unstable();
    assert!(units.len() == 3);
}
