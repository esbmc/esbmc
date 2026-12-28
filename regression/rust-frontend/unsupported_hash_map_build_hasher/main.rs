use std::collections::HashMap;
use std::hash::{BuildHasher, DefaultHasher};

#[derive(Default)]
struct Build;
impl BuildHasher for Build {
    type Hasher = DefaultHasher;
    fn build_hasher(&self) -> DefaultHasher {
        DefaultHasher::new()
    }
}

fn main() {
    let mut m: HashMap<u8, u8, Build> = HashMap::default();
    m.insert(1, 2);
}
