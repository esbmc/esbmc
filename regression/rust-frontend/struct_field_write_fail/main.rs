struct Counter {
    hits: u8,
    misses: u8,
}

fn hit(c: &mut Counter) {
    c.hits += 1;
}

fn main() {
    let mut c = Counter { hits: 0, misses: 0 };
    hit(&mut c);
    assert!(c.hits == 0 || c.misses != 0);
}
