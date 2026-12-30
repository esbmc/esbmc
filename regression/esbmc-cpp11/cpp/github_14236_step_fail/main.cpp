// The step of a try_lock that throws ends, so the other thread can run between
// the two writes.
#include <cassert>
#include <mutex>
#include <pthread.h>

struct Lock
{
  void lock()
  {
  }
  bool try_lock()
  {
    throw 1;
  }
  void unlock()
  {
  }
};

int x;

void *reader(void *)
{
  assert(x != 1);
  return nullptr;
}

int main()
{
  pthread_t thread;
  pthread_create(&thread, nullptr, reader, nullptr);
  Lock a, b;
  try
  {
    std::try_lock(a, b);
  }
  catch (int)
  {
  }
  x = 1;
  x = 2;
  pthread_join(thread, nullptr);
}
