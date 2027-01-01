// The counts and the allocation stay those of the `Arc<dyn Any + Send + Sync>`.
#![feature(downcast_unchecked)]
use std::any::Any;
use std::sync::Arc;

#[repr(align(16))]
struct Wide(u16);
struct Feet(u16);

fn main() {
    let x = esbmc::any_u16();
    let any: Arc<dyn Any + Send + Sync> = if x < 100 { Arc::new(Wide(x)) } else { Arc::new(Feet(x)) };
    if x >= 100 {
        let feet = unsafe { any.clone().downcast_unchecked::<Feet>() };
        assert!(feet.0 == x && Arc::strong_count(&feet) == 2);
    }
    assert!(Arc::strong_count(&any) == 1);
}
