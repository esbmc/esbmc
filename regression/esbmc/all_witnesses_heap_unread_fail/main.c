/* Only p[2].y is an input: the other members are written first, or never
   read, or read on the branch that is not taken. */
#include <stdlib.h>
int nondet_int();
struct s
{
  char x;
  int y;
  int z;
};
int main(void)
{
  int i = nondet_int(), c = nondet_int(), r = 0;
  __ESBMC_assume(i == 2 && c >= 0 && c <= 1);
  struct s *p = malloc(3 * sizeof(struct s));
  p[0].y = 1;
  p[1] = p[i];
  p[1].x = 3;
  if (c)
    r = p[0].z;
  __ESBMC_assert(c || r || p[1].x != 3 || p[1].y < 5 || p[1].y > 6, "member");
  return 0;
}
