// #13724: a destructor function runs after main returns.
#include <assert.h>

__attribute__((destructor)) void after_main(void)
{
  assert(0);
}

int main(void)
{
}
