fn id<T>(x: T) -> T {
    x
}

fn main() {
    assert!(id(1u8) == 1);
}
