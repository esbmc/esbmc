// As `unsupported_type_id_dyn_cast`, for a coercion that rustc evaluated.
use std::any::{Any, TypeId};

struct Id(TypeId);

static OBJECT: &(dyn Any + Send + Sync) = &Id(TypeId::of::<u8>());

fn main() {
    let bits = OBJECT as *const (dyn Any + Send + Sync) as *const u64;
    assert!(unsafe { *bits } & 1 == 0);
}
