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

struct Count<'a>(&'a Cell<u8>, u8);
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}
async fn f(log: &Cell<u8>) {
    let _a = Count(log, 1);
    {
        let _b = Count(log, 2);
        Yield(false).await;
    }
    Yield(false).await;
    let _c = Count(log, 3);
}

fn main() {
    let log = Cell::new(0);
    let polls = esbmc::any_u8();
    esbmc::assume(polls <= 3);
    let mut f = Box::pin(f(&log));
    let mut cx = Context::from_waker(Waker::noop());
    if polls > 0 {
        let _ = f.as_mut().poll(&mut cx);
    }
    if polls > 1 {
        let _ = f.as_mut().poll(&mut cx);
    }
    if polls > 2 {
        assert!(f.as_mut().poll(&mut cx).is_ready());
    }
    drop(f);
    // Only the locals that are live where the future is suspended are dropped.
    let expected = [0, 21, 21, 231][polls as usize];
    assert!(log.get() == expected);
}
