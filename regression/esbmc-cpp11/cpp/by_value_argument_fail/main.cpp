#include <cassert>

int last = 0;

struct Logged
{
  int value;
  ~Logged()
  {
    last = value;
  }
};

void change(Logged l)
{
  l.value = 5;
}

int main()
{
  change(Logged{1});
  // The destructor sees what the function wrote.
  assert(last != 5);
}
