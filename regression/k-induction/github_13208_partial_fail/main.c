/* The base case at the last k stops at the first violation, before it checks
   y, so the inductive step proves nothing about y. */
int nondet_int(void);

int main(void)
{
  int x = 0, y = nondet_int();
  __ESBMC_assume(y > 0);
  while (nondet_int())
  {
    __ESBMC_assert(x != 4, "x is not 4");
    __ESBMC_assert(y > 0, "y stays positive");
    x++;
  }
  return 0;
}
