// The raw pointers lose an auto trait, or become ones to a supertrait.
use std::rc::Rc;

trait Named {
    fn name(&self) -> u8;
}
trait Value: Named {
    fn get(&self) -> u64;
}
impl Named for u8 {
    fn name(&self) -> u8 {
        8
    }
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Named for u64 {
    fn name(&self) -> u8 {
        64
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    let x = esbmc::any_u64();
    let wide = esbmc::any_bool();
    let a: Box<dyn Value + Send> = if wide { Box::new(x) } else { Box::new(x as u8) };
    let p: *mut dyn Value = Box::into_raw(a);
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() == if wide { x } else { x % 256 });
    let b: Rc<dyn Value> = if wide { Rc::new(x) } else { Rc::new(x as u8) };
    let p: *const dyn Named = Rc::into_raw(b);
    let b = unsafe { Rc::from_raw(p) };
    assert!(wide == (b.name() == 64));
}
