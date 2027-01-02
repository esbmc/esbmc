// arrive() does not wait for the other thread.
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
  both.arrive();
  assert(a == 1);
}
