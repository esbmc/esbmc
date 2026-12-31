use std::any::TypeId;

fn main() {
    assert!(TypeId::of::<u8>() < TypeId::of::<i8>() || TypeId::of::<u8>() > TypeId::of::<i8>());
}
