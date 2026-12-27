use std::collections::{HashMap, HashSet};

enum E {
    Map(HashMap<u8, u8>),
    Byte(u8),
}

fn size(e: &E, s: Option<HashSet<u8>>) -> usize {
    let set = s.map_or(0, |s| s.len());
    match e {
        E::Map(m) => m.len() + set,
        E::Byte(n) => usize::from(*n) + set,
    }
}

fn main() {
    let x = esbmc::any_u8();
    let y = unsafe { *(&raw const x) };
    assert!(size(&E::Byte(y), None) == usize::from(x));
    assert!(size(&E::Map(HashMap::new()), Some(HashSet::from([x]))) == 1);
}
