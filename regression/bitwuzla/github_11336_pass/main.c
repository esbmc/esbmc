/* Issue #11336: a quantified struct variable crashed Bitwuzla. */
struct P
{
  int x;
  int y;
};

int main(void)
{
  struct P c;
  __ESBMC_assert(
    __ESBMC_forall(&c, c.x == c.x && c.y == c.y), "reflexive");
  return 0;
}
