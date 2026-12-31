#include <cassert>
#include <thread>

int copies = 0, moves = 0, live = 0;

struct counted
{
  counted()
  {
    ++live;
  }
  counted(const counted &)
  {
    ++copies;
    ++live;
  }
  counted(counted &&)
  {
    ++moves;
    ++live;
  }
  ~counted()
  {
    --live;
  }

  void operator()(const counted &)
  {
  }
};

// [thread.thread.constr]: one decay-copy of the callable and of each argument,
// destroyed when the thread ends.
int main()
{
  counted callable;
  std::thread(callable, counted()).join();
  assert(copies != 1 || moves != 1 || live != 1);
}
