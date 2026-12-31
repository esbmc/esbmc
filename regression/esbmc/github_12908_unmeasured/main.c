/* GitHub #12908: a VLA or a struct member keeps an upper bound or none. */
#include <assert.h>
#include <stdio.h>

struct S
{
  int id;
  char name[4];
};

int main(void)
{
  struct S s = {1, "abc"};
  assert(printf("%.2s", s.name) <= 2);

  int size = s.id + 3;
  char src[size];
  src[0] = 'a';
  src[1] = '\0';
  assert(printf("%.2s", src) <= 2);
  return 0;
}
