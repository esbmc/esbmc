#include <assert.h>

int x;
void set(void) { x = 42; }
void call(void (*f)(void)) { f(); }

int main(void)
{
  call(set);
  assert(x != 42);
  return 0;
}
