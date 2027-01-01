/* A candidate with odd x is unreachable. No synthetic property should
   appear in the verdict table (esbmc/esbmc#7900). */
int main()
{
  unsigned x = 0;
  while (x < 10)
  {
    x += 2;
    __ESBMC_assert(x != 11, "inloop");
  }
  __ESBMC_assert(x == 10, "after");
  return 0;
}
