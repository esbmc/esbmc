// #13724: a cleanup function runs when its variable goes out of scope.
#include <assert.h>

void release(int *lock)
{
  assert(0);
}

int main(void)
{
  __attribute__((cleanup(release))) int lock = 1;
}
