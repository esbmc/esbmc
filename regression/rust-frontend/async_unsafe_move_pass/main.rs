use std::future::{self, Future};
use std::pin::{pin, Pin};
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

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = f.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

async fn f(x: &u8, b: bool) -> u8 {
    let (r, c) = (x, b);
    let y = Yield(false).await;
    if c {
        *r
    } else {
        y
    }
}

fn main() {
    let x = esbmc::any_u8();
    let b = esbmc::any_bool();
    let first = f(&x, b);
    let _ = &raw const first;
    // The locals of a future that was never polled hold no value yet.
    let mut slot = Some(first);
    let p = &raw mut slot;
    let moved = unsafe { (*p).take() };
    assert!(slot.is_none());
    let _ = future::pending::<()>;
    assert!(block_on(moved.unwrap()) == if b { x } else { 3 });
}
