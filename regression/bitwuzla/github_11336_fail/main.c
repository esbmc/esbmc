/* Issue #11336: a quantified struct variable crashed Bitwuzla. */
struct P
{
  int x;
  int y;
};

int main(void)
{
  struct P b;
  struct P c;
  __ESBMC_assert(__ESBMC_forall(&c, c.x == b.x && c.y == b.y), "all equal b");
  return 0;
}
