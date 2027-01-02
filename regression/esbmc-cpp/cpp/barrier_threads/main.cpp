// The bound cuts the runs with more spurious wake-ups, as in github_7797_latch;
// barrier_threads_fail shows that the code after the wait is still reached.
#include <barrier>
#include <cassert>
#include <pthread.h>

int a = 0;
std::barrier both(2);

void *work(void *)
{
  a = 1;
  both.arrive_and_wait();
  return nullptr;
}

int main()
{
  pthread_t t;
  pthread_create(&t, nullptr, work, nullptr);
  both.arrive_and_wait();
  assert(a == 1);
}
