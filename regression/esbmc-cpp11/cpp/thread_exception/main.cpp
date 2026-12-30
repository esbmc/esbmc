#include <cassert>
#include <thread>

int caught = 0;

void run(int k)
{
  try
  {
    throw k;
  }
  catch (int e)
  {
    caught = e;
  }
}

int main()
{
  std::thread t(run, 5);
  t.join();
  assert(caught == 5);
}
