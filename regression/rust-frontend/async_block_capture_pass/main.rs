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

fn main() {
    let mut x = esbmc::any_u8() / 2;
    let start = x;
    {
        let mut f = Box::pin(async {
            x += 1;
            x += Yield(false).await;
        });
        let mut cx = Context::from_waker(Waker::noop());
        assert!(f.as_mut().poll(&mut cx).is_pending());
        if esbmc::any_bool() {
            assert!(f.as_mut().poll(&mut cx).is_ready());
        }
    }
    assert!(x == start + 1 || x == start + 4);
}
