// The hash depends on the crate's name, so a verdict that reads it would too.
use std::any::TypeId;

struct Entry {
    id: TypeId,
}

fn main() {
    let entry = Entry { id: TypeId::of::<Entry>() };
    let bits = &raw const entry as *const u64;
    assert!(unsafe { *bits } & 1 == 0 && entry.id == TypeId::of::<Entry>());
}
