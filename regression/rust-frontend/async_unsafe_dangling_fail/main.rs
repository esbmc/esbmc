use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

// Pending once, then ready.
struct Yield(bool);
impl Future for Yield {
    type Output = u8;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        if self.0 {
            return Poll::Ready(3);
        }
        self.0 = true;
        Poll::Pending
    }
}

async fn f(out: &Cell<*const u8>) {
    let x = 5;
    out.set(&x);
    Yield(false).await;
    assert!(x == 5);
}

fn main() {
    let p = Cell::new(std::ptr::null());
    let mut f = Box::pin(f(&p));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(f.as_mut().poll(&mut cx).is_pending());
    assert!(unsafe { *p.get() } == 5);
    drop(f);
    assert!(unsafe { *p.get() } == 5);
}
