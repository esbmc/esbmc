#include <assert.h>

extern int *stdin;

int main(void)
{
  assert(stdin);
  return *stdin;
}
