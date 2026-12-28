// #13724: a constructor function runs before main.
#include <assert.h>

__attribute__((constructor)) void before_main(void)
{
  assert(0);
}

int main(void)
{
}
