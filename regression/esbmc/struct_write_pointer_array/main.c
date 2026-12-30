// Pointers written into an array through a struct of pointers of another type
// are stored whole, not as bytes that the solver has to put together.
#include <assert.h>
struct target
{
  void *data;
  int *number;
};
int main()
{
  char c = 5;
  int i = 3;
  void *slots[2] = {&c, &c};
  struct target t = {&i, &i};
  *(struct target *)slots = t;
  assert(slots[1] == &i);
}
