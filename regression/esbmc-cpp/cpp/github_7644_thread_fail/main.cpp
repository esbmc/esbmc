/* Counterpart of github_7644: a genuine std::thread makes the constructor
 * reachable. It names the function that the thread starts in, so the program is
 * not declined and the write of the thread is seen. */
#include <cassert>
#include <thread>

static int x = 0;

static void worker()
{
  x = 1;
}

int main()
{
  std::thread t(worker);
  t.join();
  try
  {
    throw 1;
  }
  catch (int)
  {
    assert(x == 0);
  }
}
