#include <assert.h>
int s[2] = {3, 4};

int main(void)
{
  unsigned j = nondet_uint() % 2;
  if (nondet_bool())
  {
    s[j] = nondet_int();
    s[0] = 3;
    s[1] = 4;
  }
  int i = 0;
  while (i < s[1])
    i++;
  assert(i == 4 && s[0] == 3);
}
