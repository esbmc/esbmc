// The box that a failed `downcast` gives back calls the methods and the
// destructor of the error it holds.
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::{error::Error, fmt};

static DROPPED: AtomicU8 = AtomicU8::new(0);

#[derive(Debug)]
struct Inner;
#[derive(Debug)]
struct Outer(u8, Inner);
#[derive(Debug)]
struct Plain(u8);

impl fmt::Display for Inner {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}
impl fmt::Display for Outer {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}
impl fmt::Display for Plain {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}
impl Error for Inner {}
impl Error for Plain {}
impl Error for Outer {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.1)
    }
}
impl Drop for Outer {
    fn drop(&mut self) {
        DROPPED.fetch_add(self.0, Relaxed);
    }
}
impl Drop for Plain {
    fn drop(&mut self) {
        DROPPED.fetch_add(self.0 + 1, Relaxed);
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    let outer = esbmc::any_bool();
    let e: Box<dyn Error + Send + Sync> =
        if outer { Box::new(Outer(x, Inner)) } else { Box::new(Plain(x)) };
    let e = e.downcast::<Inner>().unwrap_err();
    assert!(DROPPED.load(Relaxed) == 0);
    assert!(e.source().is_some() == outer);
    drop(e);
    assert!(DROPPED.load(Relaxed) == x + u8::from(!outer));
}
