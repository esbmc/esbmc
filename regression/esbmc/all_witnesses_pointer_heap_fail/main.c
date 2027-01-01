/* What malloc returns is uninitialised, so the pointer in it is an input. */
#include <stdlib.h>
struct n
{
  int k;
  struct n *next;
};
int main(void)
{
  struct n b, c;
  struct n *a = malloc(sizeof *a);
  __ESBMC_assert(a->next != &b && a->next != &c, "pointer");
  return 0;
}
